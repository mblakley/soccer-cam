"""Stoppages and restarts from the ball's ground position and the players' speed.

First version. A stoppage is the ball leaving the field, or lying still while the players
slow down. The restart type comes from where the ball rests and how play resumes; the
kickoff idea (ball resting on the centre spot, then moving off) is the one in
``video_grouper.inference.phase_detector``, here in field metres.

The ball comes from our per-segment ball tracks (``--stats``, every 4th frame,
interpolated here). A rest counts only where the track measured the ball, not where it
filled the position in. Without ``--stats`` the ``autocam_gui`` box is read instead; that
box is a smoothed camera target that often sits on empty grass, so there a rest counts
only where its raw per-frame detections see a ball in the box. Kickoffs are also searched for without the box: both teams standing in their own halves,
or a ball detected on the centre spot while they nearly are.

All positions are field metres: x along the near touchline, y away from the camera.

    python -m training.player_tracks.restarts --stats stats/ --camera camera.json \
        --game game.json --tracks tracks/ --videos source/ --play 3385:38398 \
        --output restarts.json
"""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from training.player_tracks.ball_sources import (
    TIGHT_BOX_PX,
    from_segment_tracks,
    read_ballboxes,
    segment_track_paths,
)
from training.player_tracks.camera import FieldCamera

SCHEMA = "restarts/1"
# Width of the box drawn around a measured ball-track position, for the review strips.
BALL_BOX_PX = 90.0
TYPES = ("kickoff", "penalty", "corner", "goal_kick", "throw_in", "free_kick")


@dataclass(frozen=True)
class Rules:
    """Distances in metres, times in seconds."""

    field_length: float = 85.0
    field_width: float = 61.9  # the camera's own proportion at that length
    still_window: float = 1.0
    still_radius: float = 0.5  # a ball inside this over the window is at rest
    still_radius_px: float = 6.0  # far away a pixel is long: allow this much jitter
    still_radius_max: float = 1.5
    min_rest: float = 1.0
    rest_without_players: float = 2.0  # no player tracks: a longer rest is needed
    slow_speed: float = 1.0  # median player speed that counts as slowed down
    slow_within: float = 2.0
    out_margin: float = 1.0  # beyond the outline by this much is out
    min_out: float = 1.0
    airborne_out: float = 2.0  # a shorter, fast exit is taken for a ball in the air
    airborne_speed: float = 8.0
    play_between: float = 3.0  # this much live ball separates two stoppages
    longest_merge: float = 30.0
    centre_radius: float = 4.0
    penalty_distance: float = 11.0
    penalty_radius: float = 2.5
    corner_radius: float = 6.0
    goal_area_depth: float = 8.0
    goal_area_half_width: float = 11.0
    touchline_band: float = 2.5
    free_kick_distance: float = 6.5
    goal_mouth_half_width: float = 7.0
    after_goal: float = 90.0  # stoppages this long before a kickoff belong to the goal
    sample_stride: int = 4  # the detections' frame step
    seen_radius_px: float = 80.0
    seen_confidence: float = 0.2
    seen_gap: float = 2.0  # a resting ball may be hidden this long
    seen_share: float = 0.4
    centre_confidence: float = 0.25
    centre_radius_px: float = 100.0
    formation: float = 0.85  # share of each team in its own half
    formation_seconds: float = 4.0
    formation_with_ball: float = 0.7
    formation_players: int = 5  # of each team, or the frame is not judged
    same_kickoff: float = 15.0
    centre_rest: float = 2.0
    stale_box: float = 1.5  # a box leaving this long after the last sighting is late


def runs(mask, gap=0):
    """``[(first, last)]`` of the true stretches, joined over ``gap`` false frames."""
    index = np.flatnonzero(mask)
    if not len(index):
        return []
    breaks = np.flatnonzero(np.diff(index) > gap + 1)
    starts = np.r_[index[0], index[breaks + 1]]
    ends = np.r_[index[breaks], index[-1]]
    return [(int(a), int(b)) for a, b in zip(starts, ends, strict=True)]


def smooth_ball(xy, half=2):
    """Median of the seen positions in a short window; lost frames stay lost."""
    padded = np.pad(xy, ((half, half), (0, 0)), constant_values=np.nan)
    stack = np.stack([padded[i : i + len(xy)] for i in range(2 * half + 1)])
    out = np.full(xy.shape, np.nan)
    seen = np.isfinite(xy[:, 0])
    out[seen] = np.nanmedian(stack[:, seen], axis=0)
    return out


def still_frames(xy, radius, fps, rules):
    """True where the ball stays within ``radius`` of its mean over the window."""
    half = max(1, int(round(rules.still_window * fps / 2)))
    still = np.zeros(len(xy), bool)
    seen = np.isfinite(xy[:, 0])
    for f in np.flatnonzero(seen):
        part = xy[max(0, f - half) : f + half + 1]
        part = part[np.isfinite(part[:, 0])]
        if len(part) < 1.2 * half:
            continue
        away = np.hypot(*(part - np.median(part, axis=0)).T)
        still[f] = np.percentile(away, 90) <= radius[f]
    return still


def outside_distance(xy, polygon):
    """Metres beyond the field outline (negative inside); NaN where unseen."""
    contour = np.asarray(polygon, np.float32).reshape(-1, 1, 2)
    out = np.full(len(xy), np.nan)
    for f in np.flatnonzero(np.isfinite(xy[:, 0])):
        point = (float(xy[f, 0]), float(xy[f, 1]))
        out[f] = -cv2.pointPolygonTest(contour, point, True)
    return out


class Players:
    """Player ground positions on the frames the tracks were sampled at.

    ``rows`` maps a frame to ``[(x, y, team, track id)]``.
    """

    def __init__(self, rows, fps, window=1.0):
        self.rows = rows
        self.frames = np.array(sorted(rows), int)
        where = {}
        for frame in self.frames:
            for x, y, _, track in rows[int(frame)]:
                where.setdefault(track, {})[int(frame)] = (x, y)
        half = int(round(window * fps / 8)) * 4
        speeds = {}
        for path in where.values():
            for frame in path:
                a, b = path.get(frame - half), path.get(frame + half)
                if a and b:
                    speed = np.hypot(b[0] - a[0], b[1] - a[1]) * fps / (2 * half)
                    speeds.setdefault(frame, []).append(speed)
        self.speed = {f: float(np.median(v)) for f, v in speeds.items() if len(v) >= 8}

    def formation(self, first, last, rules=Rules()):
        """Median share of each team in its own half, or None without enough players.

        The better of the two ways round, as the teams change ends at half time.
        """
        shares = []
        low, high = np.searchsorted(self.frames, [first, last + 1])
        for frame in self.frames[low:high]:
            sides = {}
            for x, _, team, _ in self.rows[int(frame)]:
                if team:
                    sides.setdefault(team, []).append(x < rules.field_length / 2)
            if len(sides) != 2 or min(map(len, sides.values())) < (
                rules.formation_players
            ):
                continue
            a, b = (np.mean(v) for v in sides.values())
            shares.append(max(min(a, 1 - b), min(1 - a, b)))
        return float(np.median(shares)) if shares else None

    def slowest(self, first, last):
        """Lowest median player speed in the frames, or None without tracks."""
        found = [self.speed[f] for f in range(first, last + 1) if f in self.speed]
        return min(found) if found else None

    def at(self, frame, reach=8):
        """Rows of the sampled frame nearest to ``frame``."""
        if not len(self.frames):
            return []
        nearest = int(self.frames[np.argmin(np.abs(self.frames - frame))])
        return self.rows[nearest] if abs(nearest - frame) <= reach else []


def _departure(xy, start, position, radius, limit):
    """First frame after a rest at which the ball has left ``position`` for good."""
    gone = max(1.0, 2 * radius)
    part = xy[start : limit + 1]
    seen = np.flatnonzero(np.isfinite(part[:, 0]))
    away = np.hypot(*(part[seen] - position).T) > gone
    for i in np.flatnonzero(away):
        if away[i : i + 4].all() and len(away[i : i + 4]) == 4:
            return int(start + seen[i])
    return None


def sighted_stretches(frames, fps, shortest, rules=Rules()):
    """``[(first, last)]`` where the sampled ``frames`` with a ball in them are dense."""
    frames = np.asarray(frames, int)
    if not len(frames):
        return []
    cuts = np.flatnonzero(np.diff(frames) > rules.seen_gap * fps) + 1
    out = []
    for part in np.split(frames, cuts):
        span = int(part[-1] - part[0]) + rules.sample_stride
        if span >= shortest * fps and len(part) * rules.sample_stride >= (
            rules.seen_share * span
        ):
            out.append((int(part[0]), int(part[-1])))
    return out


def find_halts(
    xy, radius, players, polygon, fps, rules=Rules(), seen=None, centre_seen=()
):
    """Single stretches of rest or out of the field, in frame order.

    ``seen`` marks the sampled frames where a detection confirms the ball box (None:
    trust every box). ``centre_seen`` lists frames with a ball on the centre spot.
    """
    beyond = outside_distance(xy, polygon)
    centre = np.array([rules.field_length / 2, rules.field_width / 2])
    halts = []
    second = int(round(fps))
    stills = runs(still_frames(xy, radius, fps, rules), gap=5)
    if seen is not None:
        stills = [
            stretch
            for a, b in stills
            for stretch in sighted_stretches(
                a + np.flatnonzero(seen[a : b + 1]), fps, rules.min_rest, rules
            )
        ]
    for first, last in stills:
        length = (last - first + 1) / fps
        if length < rules.min_rest:
            continue
        position = np.nanmedian(xy[first : last + 1], axis=0)
        slow = players.slowest(first, max(last, first + int(rules.slow_within * fps)))
        on_centre = np.hypot(*(position - centre)) <= rules.centre_radius
        if slow is None:
            if length < rules.rest_without_players:
                continue
        elif slow >= rules.slow_speed and not (
            on_centre and length >= rules.rest_without_players
        ):
            continue
        halts.append(
            {
                "kind": "rest",
                "first": first,
                "last": last,
                "position": position,
                "seconds": length,
                "slow": slow,
                "radius": float(radius[first]),
                "beyond": float(np.nanmedian(beyond[first : last + 1])),
            }
        )
    for first, last in sighted_stretches(centre_seen, fps, rules.centre_rest, rules):
        slow = players.slowest(first, last)
        if slow is not None and slow >= rules.slow_speed:
            continue
        halts.append(
            {
                "kind": "rest",
                "first": first,
                "last": last,
                "position": centre.copy(),
                "seconds": (last - first + 1) / fps,
                "slow": slow,
                "radius": rules.still_radius_max,
                "beyond": -1.0,
            }
        )
    for first, last in runs(beyond > rules.out_margin, gap=second):
        length = (last - first + 1) / fps
        if length < rules.min_out:
            continue
        lead = xy[max(0, first - second // 2) : first + 1]
        lead = lead[np.isfinite(lead[:, 0])]
        speed = 0.0
        if len(lead) > 1:
            speed = float(np.hypot(*(lead[-1] - lead[0])) / (second / 2))
        airborne = speed > rules.airborne_speed
        if airborne and length < rules.airborne_out:
            continue
        halts.append(
            {
                "kind": "out",
                "first": first,
                "last": last,
                "position": xy[first].copy(),
                "seconds": length,
                "airborne": airborne,
            }
        )
    return sorted(halts, key=lambda h: (h["first"], h["last"]))


def merge_halts(halts, xy, polygon, fps, rules=Rules()):
    """Group halts not separated by a live ball inside the field."""
    beyond = outside_distance(xy, polygon)
    groups = []
    for halt in halts:
        if groups:
            end = max(h["last"] for h in groups[-1])
            gap = xy[end + 1 : halt["first"]]
            live = 0
            if len(gap) > 1:
                moved = np.r_[False, np.hypot(*np.diff(gap, axis=0).T) * fps > 1.0]
                inside = beyond[end + 1 : halt["first"]] <= rules.out_margin
                live = int((moved & inside).sum())
            if (
                live < rules.play_between * fps
                and (halt["first"] - end) / fps <= rules.longest_merge
            ):
                groups[-1].append(halt)
                continue
        groups.append([halt])
    return groups


def _side(position, length, width):
    """The boundary line a position is nearest to, or beyond."""
    x, y = position
    gaps = {"left": x, "right": length - x, "near": y, "far": width - y}
    return min(gaps, key=gaps.get)


def rest_type(position, beyond, length, width, rules=Rules()):
    """The restart a ball lying at ``position`` belongs to, or None for open play."""
    x, y = position
    to_end = min(x, length - x)
    across = abs(y - width / 2)
    if np.hypot(x - length / 2, across) <= rules.centre_radius:
        return "kickoff"
    if np.hypot(to_end - rules.penalty_distance, across) <= rules.penalty_radius:
        return "penalty"
    if np.hypot(to_end, min(y, width - y)) <= rules.corner_radius:
        return "corner"
    if to_end <= rules.goal_area_depth and across <= rules.goal_area_half_width:
        return "goal_kick"
    if min(y, width - y) <= rules.touchline_band or (
        beyond > 0 and _side(position, length, width) in ("near", "far")
    ):
        return "throw_in"
    return None


def _taking(players, restart, position, fps):
    """``(team taking, nearest opponent metres, players seen)`` just before ``restart``."""
    before = players.at(restart - int(fps / 2))
    near = sorted(
        (float(np.hypot(x - position[0], y - position[1])), team)
        for x, y, team, _ in before
        if team
    )
    taking = near[0][1] if near and near[0][0] <= 4.0 else None
    others = [d for d, team in near if taking and team != taking]
    return taking, min(others) if others else None, bool(before)


def classify(group, xy, radius, players, polygon, fps, rules=Rules()):
    """One restart from a group of halts, or ``(None, reason)``."""
    length, width = rules.field_length, rules.field_width
    stop = min(h["first"] for h in group)
    last = max(group, key=lambda h: h["last"])
    rests = [h for h in group if h["kind"] == "rest"]
    outs = [h for h in group if h["kind"] == "out"]
    rest = max(rests, key=lambda h: h["last"]) if rests else None
    limit = min(len(xy) - 1, last["last"] + int(20 * fps))

    kind, restart, position, confidence = None, None, None, 0.0
    # A rest still counts if nothing but the throw or kick itself follows it.
    if rest is not None and last["last"] - rest["last"] <= 2 * fps:
        position = rest["position"]
        restart = _departure(xy, rest["last"], position, rest["radius"], limit)
        kind = rest_type(position, rest["beyond"], length, width, rules)
        confidence = 0.4 + 0.1 * min(rest["seconds"], 3.0)
        if restart is None:
            restart, confidence = rest["last"], confidence - 0.2
        elif restart - rest["last"] > rules.stale_box * fps:
            restart = rest["last"] + rules.sample_stride
    if restart is None and outs:
        out = max(outs, key=lambda h: h["last"])
        after = np.flatnonzero(np.isfinite(xy[out["last"] + 1 : limit + 1, 0]))
        if not len(after):
            return None, "restart_not_seen"
        restart = int(out["last"] + 1 + after[0])
        position = out["position"]
        side = _side(position, length, width)
        if side in ("near", "far"):
            kind, confidence = "throw_in", 0.5
        else:
            back = xy[restart]
            corner = np.hypot(
                min(back[0], length - back[0]), min(back[1], width - back[1])
            )
            kind = "corner" if corner <= rules.corner_radius else "goal_kick"
            confidence = 0.3
        if out.get("airborne"):
            confidence -= 0.15
    if restart is None:
        return None, "restart_not_seen"

    taking, nearest, tracked = _taking(players, restart, position, fps)
    if kind is None:
        if rest is None:
            return None, "unclassified"
        if nearest is None:
            kind, confidence = "free_kick", 0.2
        elif nearest >= rules.free_kick_distance:
            kind = "free_kick"
        else:
            return None, "opponents_close"

    slow = players.slowest(stop, restart)
    if slow is not None and slow < rules.slow_speed:
        confidence += 0.1
    evidence = {
        "rest_seconds": round(rest["seconds"], 1) if rest else None,
        "out_seconds": round(sum(h["seconds"] for h in outs), 1) if outs else None,
        "exit_side": _side(outs[0]["position"], length, width) if outs else None,
        "maybe_airborne": any(h.get("airborne") for h in outs),
        "slowest_median_player_speed": None if slow is None else round(slow, 2),
        "nearest_opponent_m": None if nearest is None else round(nearest, 1),
        "player_tracks": tracked,
    }
    return {
        "frame_stop": int(stop),
        "frame_restart": int(restart),
        "type": kind,
        "x_m": round(float(position[0]), 1),
        "y_m": round(float(position[1]), 1),
        "team_taking": taking,
        "confidence": round(float(np.clip(confidence, 0.05, 0.95)), 2),
        "evidence": evidence,
    }, None


def find_kickoffs(xy, players, fps, centre_seen, rules=Rules()):
    """Kickoffs from where the players stand, with or without the ball box."""
    centre = np.array([rules.field_length / 2, rules.field_width / 2])
    spans = []
    lined_up = np.zeros(len(xy), bool)
    for frame in players.frames:
        share = players.formation(int(frame), int(frame), rules)
        if frame < len(xy) and share is not None and share >= rules.formation:
            lined_up[frame] = True
    for first, last in runs(lined_up, gap=int(2 * fps)):
        if (last - first) / fps >= rules.formation_seconds:
            spans.append((first, last, "formation"))
    hits = np.zeros(len(xy), bool)
    hits[np.asarray(centre_seen, int)] = True
    for first, last in runs(hits, gap=int(fps)):
        share = players.formation(last - int(fps), last + int(fps), rules)
        samples = hits[first : last + 1].sum()
        if samples >= 3 and share is not None and share >= rules.formation_with_ball:
            spans.append((first, last, "centre_ball"))

    merged = []
    for first, last, source in sorted(spans):
        if merged and first - merged[-1][1] <= rules.same_kickoff * fps:
            merged[-1][1] = max(merged[-1][1], last)
            merged[-1][2].add(source)
        else:
            merged.append([first, last, {source}])

    found = []
    for first, last, sources in merged:
        end = min(len(xy), last + int(2 * fps))
        on_spot = np.flatnonzero(np.hypot(*(xy[first:end] - centre).T) <= 3.0)
        balls = [f for f in centre_seen if first <= f < end]
        if len(on_spot):
            restart = first + int(on_spot[-1])
        elif balls:
            restart = balls[-1] + rules.sample_stride
        else:
            restart = max(first, last - int(fps))
        taking, nearest, tracked = _taking(players, restart, centre, fps)
        share = players.formation(first, last, rules)
        found.append(
            {
                "frame_stop": int(first),
                "frame_restart": int(restart),
                "type": "kickoff",
                "x_m": round(float(centre[0]), 1),
                "y_m": round(float(centre[1]), 1),
                "team_taking": taking,
                "confidence": 0.9 if len(sources) == 2 else 0.7,
                "evidence": {
                    "kickoff_from": sorted(sources),
                    "teams_in_own_half": None if share is None else round(share, 2),
                    "ball_on_centre_spot": bool(len(on_spot) or balls),
                    "nearest_opponent_m": None
                    if nearest is None
                    else round(nearest, 1),
                    "player_tracks": tracked,
                },
            }
        )
    return found


def add_kickoffs(restarts, kickoffs, players, fps, rules=Rules()):
    """Join the two searches: one restart per kickoff, none on a centre rest alone."""
    kept, dropped = [], 0
    for r in restarts:
        if r["type"] == "kickoff":
            share = players.formation(
                r["frame_restart"] - int(2 * fps), r["frame_restart"], rules
            )
            if share is not None and share < rules.formation_with_ball:
                dropped += 1
                continue
            r["evidence"]["kickoff_from"] = ["box_rest"]
            if share is None:
                r["confidence"] = min(r["confidence"], 0.3)
        kept.append(r)
    pad = int(5 * fps)
    for kickoff in kickoffs:
        first, last = kickoff["frame_stop"] - pad, kickoff["frame_restart"] + pad
        same = [r for r in kept if first <= r["frame_restart"] <= last]
        for r in same:
            kickoff["frame_stop"] = min(kickoff["frame_stop"], r["frame_stop"])
            if r["type"] == "kickoff":
                # The box leaving the spot times the kick better than the players.
                kickoff["frame_restart"] = r["frame_restart"]
                kickoff["confidence"] = 0.9
        kept = [r for r in kept if r not in same] + [kickoff]
    return sorted(kept, key=lambda r: r["frame_restart"]), dropped


def absorb_goals(restarts, halts, fps, rules=Rules()):
    """Drop what lies between a ball over a goal line in the mouth and the kickoff."""
    width = rules.field_width
    goals = [
        h["first"]
        for h in halts
        if h["kind"] == "out"
        and _side(h["position"], rules.field_length, width) in ("left", "right")
        and abs(h["position"][1] - width / 2) <= rules.goal_mouth_half_width
    ]
    dropped = set()
    for i, kickoff in enumerate(restarts):
        if kickoff["type"] != "kickoff":
            continue
        start = kickoff["frame_restart"] - rules.after_goal * fps
        before = [g for g in goals if start <= g < kickoff["frame_restart"]]
        if not before:
            continue
        goal = min(before)
        for j in range(i):
            if restarts[j]["frame_restart"] >= goal:
                dropped.add(j)
                kickoff["frame_stop"] = min(kickoff["frame_stop"], goal)
        kickoff["evidence"]["after_ball_over_goal_line"] = goal
    return [r for i, r in enumerate(restarts) if i not in dropped]


def detect(xy, radius, players, polygon, fps, rules=Rules(), seen=None, centre_seen=()):
    """``(restarts, dropped reasons)`` for ball positions indexed by global frame."""
    halts = find_halts(xy, radius, players, polygon, fps, rules, seen, centre_seen)
    found, dropped = [], {}
    for group in merge_halts(halts, xy, polygon, fps, rules):
        restart, reason = classify(group, xy, radius, players, polygon, fps, rules)
        if restart:
            found.append(restart)
        else:
            dropped[reason] = dropped.get(reason, 0) + 1
    found, off_formation = add_kickoffs(
        found,
        find_kickoffs(xy, players, fps, centre_seen, rules),
        players,
        fps,
        rules,
    )
    if off_formation:
        dropped["centre_without_formation"] = off_formation
    return absorb_goals(found, halts, fps, rules), dropped


def ball_ground(boxes, camera, rules=Rules()):
    """``(xy metres, still radius)`` per frame; NaN where the box says the ball is lost.

    Parked boxes are kept: a ball at rest gives the same box frame after frame.
    """
    scale = rules.field_length / camera.length_m
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2
    seen = (boxes[:, 2] - boxes[:, 0]) <= TIGHT_BOX_PX
    xy = np.full((len(boxes), 2), np.nan)
    xy[seen] = camera.image_to_world(centre[seen]) * scale
    return smooth_ball(xy), _still_radius(centre, camera, rules)


def _still_radius(centre, camera, rules):
    """Metres a resting ball may jitter at each image position."""
    scale = rules.field_length / camera.length_m
    step = np.full(len(centre), np.nan)
    for offset in ((1, 0), (0, 1)):
        moved = camera.image_to_world(centre + offset) * scale
        here = camera.image_to_world(centre) * scale
        step = np.fmax(step, np.hypot(*(moved - here).T))
    return np.clip(
        rules.still_radius_px * np.nan_to_num(step),
        rules.still_radius,
        rules.still_radius_max,
    )


def ball_track_ground(track, total, camera, rules=Rules()):
    """``(xy, still radius, boxes, seen, centre_seen)`` from a stride-4 ball track.

    ``track`` is ``{global frame: entry}`` as ``ball_sources`` returns it. Positions are
    interpolated between samples one stride apart and stay NaN across longer holes.
    ``seen`` and ``centre_seen`` mark measured samples only. ``boxes`` stands in for the
    ball box of the review strips and is NaN away from a measured sample.
    """
    pixels = np.full((total, 2), np.nan)
    seen = np.zeros(total, bool)
    frames = sorted(f for f in track if 0 <= f < total)
    for f in frames:
        pixels[f] = track[f]["x"], track[f]["y"]
        seen[f] = track[f]["measured"]
    for a, b in zip(frames, frames[1:], strict=False):
        if b - a <= rules.sample_stride:
            share = np.arange(1, b - a)[:, None] / (b - a)
            pixels[a + 1 : b] = pixels[a] + share * (pixels[b] - pixels[a])
    ground = camera.image_to_world(pixels) * rules.field_length / camera.length_m
    centre = np.array([rules.field_length / 2, rules.field_width / 2])
    on_spot = np.hypot(*(ground - centre).T) <= rules.centre_radius
    boxes = np.full((total, 4), np.nan)
    half = BALL_BOX_PX / 2
    boxes[seen] = np.c_[pixels[seen] - half, pixels[seen] + half]
    return (
        smooth_ball(ground),
        _still_radius(pixels, camera, rules),
        boxes,
        seen,
        np.flatnonzero(seen & on_spot).tolist(),
    )


def segment_kits(stats, index):
    """``{"A": "black" or "white", ...}`` recorded beside a segment's ball track."""
    path = Path(stats) / f"seg{index:02d}" / "done.json" if stats else None
    if not path or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))["kit"]


def read_detections(path, game):
    """``{global frame: [(x, y, confidence)]}`` from the per-segment detection rows."""
    offsets = {s["seg"]: s["global_offset"] for s in game["segments"]}
    found = {}
    with open(path, encoding="utf-8-sig") as file:
        for line in file:
            row = json.loads(line)
            found.setdefault(offsets[row["seg"]] + row["f"], []).append(
                (row["x"], row["y"], row["conf"])
            )
    return found


def sightings(detections, boxes, spot_px, rules=Rules()):
    """``(seen, centre_seen)``: the box holds a ball; a ball lies on the centre spot."""
    seen = np.zeros(len(boxes), bool)
    centre_seen = []
    for frame, found in sorted(detections.items()):
        if frame >= len(boxes):
            continue
        box = (boxes[frame, :2] + boxes[frame, 2:]) / 2
        for x, y, confidence in found:
            near = np.hypot(x - box[0], y - box[1]) <= rules.seen_radius_px
            if near and confidence >= rules.seen_confidence:
                seen[frame] = True
        if any(
            c >= rules.centre_confidence
            and np.hypot(x - spot_px[0], y - spot_px[1]) <= rules.centre_radius_px
            for x, y, c in found
        ):
            centre_seen.append(frame)
    return seen, centre_seen


def field_outline(image_polygon, camera, rules=Rules(), per_side=24):
    """The image-space field polygon on the ground, in metres."""
    corners = np.asarray(image_polygon, float)
    share = np.arange(per_side)[:, None] / per_side
    points = np.vstack(
        [
            a + (b - a) * share
            for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True)
        ]
    )
    world = camera.image_to_world(points) * rules.field_length / camera.length_m
    return world[np.isfinite(world).all(axis=1)]


def camera_outline(camera, rules=Rules()):
    """The field rectangle of the calibrated camera, in metres."""
    width = camera.width_m * rules.field_length / camera.length_m
    length = rules.field_length
    return np.array([[0, 0], [length, 0], [length, width], [0, width]], float)


def player_rows(tracks, camera, names, rules=Rules()):
    """``{frame: [(x, y, team, id)]}`` of one ``player_tracks/1`` document.

    ``names`` turns the document's own kit letters into names shared across clips.
    """
    scale = rules.field_length / camera.length_m
    width = camera.width_m * scale
    rows = {}
    for track in tracks["tracks"]:
        boxes = np.asarray(track["boxes"], float)
        feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
        ground = camera.image_to_world(feet) * scale
        team = names.get(track["team"])
        for frame, (x, y) in zip(track["frames"], ground, strict=True):
            if -1 <= x <= rules.field_length + 1 and -1 <= y <= width + 1:
                rows.setdefault(int(frame), []).append(
                    (float(x), float(y), team, f"{tracks['clip']}:{track['id']}")
                )
    return rows


def main(argv=None):
    from training.player_tracks import restart_strips

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stats", type=Path, help="folder of segNN/ball-track.json")
    parser.add_argument("--ballboxes", type=Path, help="without --stats")
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--detections", type=Path, help="without --stats")
    parser.add_argument("--game", type=Path, required=True)
    parser.add_argument("--field-game", type=Path, help="game.json with field_polygon")
    parser.add_argument("--tracks", type=Path, help="folder of segNN-tracks.json")
    parser.add_argument("--videos", type=Path, help="folder of <seg>.mp4, for kits")
    parser.add_argument("--play", nargs="+", required=True, help="first:last per half")
    parser.add_argument("--goals", nargs="*", type=int, default=[], help="for scoring")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-report", type=Path)
    parser.add_argument("--strips", type=Path, help="write blind review strips here")
    parser.add_argument("--key", type=Path, help="answers, kept away from reviewers")
    parser.add_argument("--seed", type=int, default=20260531)
    args = parser.parse_args(argv)
    if not args.stats and not (args.ballboxes and args.detections):
        parser.error("give --stats, or both --ballboxes and --detections")
    camera = FieldCamera.load(args.camera)
    rules = Rules()
    rules = replace(
        rules, field_width=camera.width_m * rules.field_length / camera.length_m
    )
    game = json.loads(args.game.read_text(encoding="utf-8"))
    fps = float(np.median([s["fps"] for s in game["segments"]]))
    if args.stats:
        paths = segment_track_paths(game, args.stats)
        if not paths:
            parser.error(f"no segNN/ball-track.json under {args.stats}")
        xy, radius, boxes, seen, centre_seen = ball_track_ground(
            from_segment_tracks(paths.values()), game["total_frames"], camera, rules
        )
        ball_inputs = list(paths.values())
        with_ball = [i for i, s in enumerate(game["segments"]) if s["seg"] in paths]
    else:
        boxes = read_ballboxes(args.ballboxes)
        xy, radius = ball_ground(boxes, camera, rules)
        spot = camera.world_to_image([[camera.length_m / 2, camera.width_m / 2]])[0]
        seen, centre_seen = sightings(
            read_detections(args.detections, game), boxes, spot, rules
        )
        ball_inputs = [args.ballboxes, args.detections]
        with_ball = list(range(len(game["segments"])))
    polygon = camera_outline(camera, rules)
    if args.field_game:
        field_game = json.loads(args.field_game.read_text(encoding="utf-8"))
        polygon = field_outline(field_game["field_polygon"], camera, rules)

    inputs = [*ball_inputs, args.camera, args.game]
    inputs += [args.field_game] if args.field_game else []
    rows, tracked = {}, []
    for index, segment in enumerate(game["segments"]):
        path = args.tracks / f"seg{index:02d}-tracks.json" if args.tracks else None
        if not path or not path.exists():
            continue
        document = json.loads(path.read_text(encoding="utf-8"))
        names = segment_kits(args.stats, index)
        if names:
            inputs.append(args.stats / f"seg{index:02d}" / "done.json")
        elif args.videos:
            names = restart_strips.kit_names(
                args.videos / f"{segment['seg']}.mp4",
                segment["global_offset"],
                document,
            )
        rows.update(player_rows(document, camera, names, rules))
        inputs.append(path)
        tracked.append(index)
    players = Players(rows, fps)

    everything, dropped = detect(
        xy, radius, players, polygon, fps, rules, seen, centre_seen
    )
    windows = [tuple(int(v) for v in w.split(":")) for w in args.play]
    pad = int(10 * fps)
    restarts = []
    for r in everything:
        for half, (first, last) in enumerate(windows, 1):
            if first - pad <= r["frame_restart"] <= last:
                r["evidence"]["half"] = half
                restarts.append(r)
    provenance = restart_strips.provenance(inputs, {**asdict(rules), "fps": fps})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"schema": SCHEMA, "provenance": provenance, "restarts": restarts}, indent=1
        ),
        encoding="utf-8",
    )
    report = restart_strips.run_report(restarts, windows, args.goals, fps)
    report.update(
        dropped_stoppages=dropped,
        ball_source="segment_track" if args.stats else "autocam_gui",
        segments_with_ball=with_ball,
        segments_with_tracks=tracked,
        segments=len(game["segments"]),
        provenance=provenance,
    )
    if args.run_report:
        args.run_report.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "provenance"}))
    if args.strips:
        counts = restart_strips.write_strips(
            args.strips,
            args.key,
            restarts,
            windows,
            game,
            args.videos,
            boxes,
            camera,
            args.seed,
        )
        print(json.dumps(counts))


if __name__ == "__main__":
    main()
