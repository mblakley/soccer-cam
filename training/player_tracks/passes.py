"""Passes per player, from a clear touch by one player to the next clear touch by another.

``events.estimate_events`` needs steady control before and after a pass, which the 5 Hz ball
rarely shows. Here one clear touch on each side is enough, if the ball is seen between.

Definitions
-----------
Touch: a sample with a measured ball in reach of one player (``events.contact_options``), no
other player nearly as close, and a sign that the player played it: the ball's velocity
changes there, or the ball moves with the player. A ball running past a player has neither.

Spell: touches by one player with no clear touch by anyone else between.

Attempt: the ball leaves a spell and travels ``travel_m`` or more, and ``travel_heights`` times
the passer's height in the picture. Far from the camera a few pixels of jitter are metres.
  completed   the next spell is a teammate's
  incomplete  the next spell is an opponent's
  unknown     nobody's clear touch follows within ``flight_s``, the ball is mostly unseen on the
              way, players of both teams were on the ball between, or a team is not known

A ball that would have to travel faster than ``fastest_ms`` is a jump of the ball track and no
attempt. Nor is anything between a goal and its restart (``--goals``): players carry and roll the
ball back to the centre then.

Shooter (``--shots`` and ``--goals``, written to ``shooters.csv``): whoever had the last touch
in the ``shooter_s`` before the shot began, if they play for the attacking team. Otherwise
unknown: a defender's touch last may be a block, a deflection or the wrong moment.

Clearances and shots are attempts too: intent is not judged. Completion is completed over
completed plus incomplete, and is only to be read beside that count.

Nearest in reach (``owners`` subcommand, written to ``owners.csv``): who is closest to a human
ball mark, by the touch rule's reach and margin only. This is not a touch: a ball rolling past a
player's feet counts too. Only marks on a frame with tracked players are used, since players move
about 0.3 body heights in two frames, twice the margin. A mark is ``stable`` when moving it by the
click error in eight directions keeps the answer. The full touch verdict is given only where a
measured mark lies within ``near_s`` on each side. Obscured marks get an owner, reported apart,
and never count as a measured ball. Each ball track given with ``--ball-track`` is judged the
same way on the same frames; claiming a ball where the mark says there is none is an error.
"""

import argparse
import csv
import json
import sys
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from training.player_tracks.analyze import (
    load_ball,
    read_json,
    tracked_players,
    validate_rows,
)
from training.player_tracks.camera import FieldCamera
from training.player_tracks.events import contact_options
from training.player_tracks.goals import write_rows

PASS_FIELDS = (
    "frame",
    "seconds",
    "track",
    "number",
    "team",
    "outcome",
    "receiver",
    "receiver_number",
    "receiver_team",
    "end_frame",
    "travel_m",
    "flight_s",
    "ball_seen",
    "reason",
)
STAT_FIELDS = (
    "track",
    "number",
    "team",
    "observed_seconds",
    "touch_spells",
    "attempts",
    "completed",
    "incomplete",
    "unknown",
    "judged",
    "completion_pct",
    "received",
)

SHOOTER_FIELDS = ("event", "frame", "half", "team", "track", "number", "reason")


@dataclass(frozen=True)
class PassRules:
    reach: float = 0.60  # body heights from foot to ball
    clear: float = 0.15  # how much closer than anybody else
    change: float = 1.0  # change of ball velocity, body heights per second
    with_player: float = (
        1.2  # ball speed relative to the player, body heights per second
    )
    near_s: float = 0.45  # ball samples this close in time give its velocity
    travel_m: float = 4.0
    travel_heights: float = 2.0
    flight_s: float = 4.0
    fastest_ms: float = 30.0
    seen: float = 0.5  # share of samples on the way with a measured ball
    shooter_s: float = 2.0
    unseen_s: float = 0.65  # a flight this short needs no sighting on the way


@dataclass(frozen=True)
class Spell:
    track: int
    first: int  # sample indices
    last: int


def velocity(frames, i, step, rules):
    """Ball velocity in pixels per second towards the next measured sample."""
    for j in (i + step, i + 2 * step):
        if not 0 <= j < len(frames):
            return None
        gap = abs(frames[j]["time"] - frames[i]["time"])
        if gap > rules.near_s:
            return None
        if frames[j]["ball"] is not None:
            return step * (frames[j]["ball"] - frames[i]["ball"]) / gap
    return None


def own_velocity(frames, i, track, rules):
    """Velocity of a player's foot around a sample."""
    ends = []
    for j in (i - 1, i + 1):
        if 0 <= j < len(frames):
            for player in frames[j]["players"]:
                if player.track == track:
                    ends.append((frames[j]["time"], player.foot))
    if len(ends) < 2 or ends[1][0] - ends[0][0] > 2 * rules.near_s:
        return None
    return (ends[1][1] - ends[0][1]) / (ends[1][0] - ends[0][0])


def touch_at(frames, i, rules=PassRules()):
    """``(track or None, tracks in reach, reason)`` for one sample."""
    frame = frames[i]
    if frame["ball"] is None:
        return None, (), "ball_unmeasured"
    options = [o for o in contact_options(frame) if o[0] <= rules.reach]
    if not options:
        return None, (), "nobody_in_reach"
    near = tuple(o[1] for o in options)
    if len(options) > 1 and options[1][0] - options[0][0] < rules.clear:
        return None, near, "two_players_equally_close"
    player = options[0][2]
    before = velocity(frames, i, -1, rules)
    after = velocity(frames, i, 1, rules)
    if before is None and after is None:
        return None, near, "ball_seen_once"
    if before is not None and after is not None:
        if np.linalg.norm(after - before) / player.height >= rules.change:
            return player.track, near, "velocity_change"
    own = own_velocity(frames, i, player.track, rules)
    if own is not None:
        relative = [v - own for v in (before, after) if v is not None]
        if max(np.linalg.norm(v) for v in relative) / player.height <= (
            rules.with_player
        ):
            return player.track, near, "moves_with_player"
    return None, near, "ball_running_past"


def touch_spells(frames, rules=PassRules()):
    """``(spells, per-sample touches)``; see the module text."""
    touches = [touch_at(frames, i, rules) for i in range(len(frames))]
    spells = []
    for i, (track, _, _) in enumerate(touches):
        if track is None:
            continue
        if spells and spells[-1].track == track:
            spells[-1] = replace(spells[-1], last=i)
        else:
            spells.append(Spell(track, i, i))
    return spells, touches


def find_passes(frames, teams, dimensions, rules=PassRules()):
    """Attempts in time order; ``dimensions`` turns ``pitch`` into metres."""
    spells, touches = touch_spells(frames, rules)
    size = np.asarray(dimensions, float)
    passes = []

    def metres(i, j):
        return float(np.linalg.norm((frames[j]["pitch"] - frames[i]["pitch"]) * size))

    for k, spell in enumerate(spells):
        start = spell.last
        begun = frames[start]["time"]
        following = spells[k + 1] if k + 1 < len(spells) else None
        if following and frames[following.first]["time"] - begun > rules.flight_s:
            following = None
        if following:
            end = following.first
        else:
            seen = [
                j
                for j in range(start + 1, len(frames))
                if frames[j]["time"] - begun <= rules.flight_s
                and frames[j]["ball"] is not None
            ]
            if not seen:
                continue
            end = seen[-1]
        travel = metres(start, end)
        flight = frames[end]["time"] - begun
        if not rules.travel_m <= travel <= rules.fastest_ms * flight:
            continue
        height = next(
            p.height for p in frames[start]["players"] if p.track == spell.track
        )
        moved = np.linalg.norm(frames[end]["ball"] - frames[start]["ball"])
        if moved < rules.travel_heights * height:
            continue
        between = range(start + 1, end)
        share = (
            np.mean([frames[j]["ball"] is not None for j in between])
            if between
            else 1.0
        )
        team = teams.get(spell.track)
        receiver = following.track if following else None
        other = teams.get(receiver)
        crowd = {
            teams.get(track)
            for j in between
            if touches[j][2] == "two_players_equally_close"
            for track in touches[j][1][:2]
        } - {None}
        if receiver is None:
            outcome, reason = "unknown", "no_clear_touch_after"
        elif share < rules.seen and flight > rules.unseen_s:
            outcome, reason = "unknown", "ball_unseen_on_the_way"
        elif len(crowd) > 1:
            outcome, reason = "unknown", "contest_on_the_way"
        elif not team or not other:
            outcome, reason = "unknown", "team_unknown"
        elif team == other:
            outcome, reason = "completed", "teammate_touch"
        else:
            outcome, reason = "incomplete", "opponent_touch"
        passes.append(
            {
                "frame": frames[start]["g"],
                "seconds": round(begun, 2),
                "track": spell.track,
                "team": team,
                "outcome": outcome,
                "receiver": receiver,
                "receiver_team": other,
                "end_frame": frames[end]["g"],
                "travel_m": round(travel, 1),
                "flight_s": round(flight, 2),
                "ball_seen": round(float(share), 2),
                "reason": reason,
            }
        )
    return passes, spells, touches


def pass_stats(frames, teams, passes, spells, numbers=None):
    """One row per track with any touch, pass or reception."""
    numbers = numbers or {}
    step = float(np.median(np.diff([frame["time"] for frame in frames])))
    observed = Counter(p.track for frame in frames for p in frame["players"])
    touched = Counter(spell.track for spell in spells)
    made, received = defaultdict(Counter), Counter()
    for item in passes:
        made[item["track"]][item["outcome"]] += 1
        if item["outcome"] == "completed":
            received[item["receiver"]] += 1
    rows = []
    for track in sorted(set(touched) | set(made) | set(received)):
        count = made[track]
        judged = count["completed"] + count["incomplete"]
        rows.append(
            {
                "track": track,
                "number": numbers.get(track, ""),
                "team": teams.get(track) or "",
                "observed_seconds": round(observed[track] * step, 1),
                "touch_spells": touched[track],
                "attempts": count.total(),
                "completed": count["completed"],
                "incomplete": count["incomplete"],
                "unknown": count["unknown"],
                "judged": judged,
                "completion_pct": round(100 * count["completed"] / judged, 1)
                if judged
                else "",
                "received": received[track],
            }
        )
    return rows


def last_player(frames, spells, teams, frame, team, rules=PassRules()):
    """``(track or None, reason)`` for a shot starting at a global frame."""
    by = [i for i, item in enumerate(frames) if item["g"] <= frame]
    if not by:
        return None, "before_this_clip"
    moment = by[-1]
    before = [spell for spell in spells if spell.first <= moment]
    if not before:
        return None, "no_touch_seen"
    spell = before[-1]
    gap = frames[moment]["time"] - frames[min(spell.last, moment)]["time"]
    if gap > rules.shooter_s:
        return None, "no_touch_seen"
    if not team or teams.get(spell.track) != team:
        return None, "last_touch_not_by_attacking_team"
    return spell.track, "last_touch"


def shooters(frames, spells, teams, numbers, events):
    """One row per goal or shot inside the clip; ``events`` is ``(name, rows, key)``."""
    rows = []
    for name, items, key in events:
        for item in items:
            if not item[key] or not (
                frames[0]["g"] <= int(item[key]) <= frames[-1]["g"]
            ):
                continue
            track, reason = last_player(
                frames, spells, teams, int(item[key]), item["team"]
            )
            rows.append(
                {
                    "event": name,
                    "frame": int(item[key]),
                    "half": item["half"],
                    "team": item["team"],
                    "track": "unknown" if track is None else track,
                    "number": numbers.get(track, ""),
                    "reason": reason,
                }
            )
    return rows


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def dead_times(path):
    """``[(goal frame, restart frame)]`` from a ``goals.csv``."""
    return [
        (int(row["goal_frame"]), int(row["restart_frame"]))
        for row in read_rows(path)
        if row["goal_frame"]
    ]


def without_dead_ball(frames, stops):
    """Frames with the ball removed between each goal and its restart."""
    return [
        frame | {"ball": None, "pitch": None}
        if any(low < frame["g"] < high for low, high in stops)
        else frame
        for frame in frames
    ]


def load_frames(args):
    """``(frames, teams, numbers, dimensions)`` for the requested range."""
    from training.world_model.geometry import game_field_size

    rows = read_json(args.rows)
    game = read_json(args.game_json) if args.game_json else None
    validate_rows(rows, game, args)
    camera = FieldCamera.load(args.camera)
    size = np.array([camera.length_m, camera.width_m])
    field_size = game_field_size(rows.get("game", ""), game)
    ball = load_ball(args, rows, field_size)
    players, teams = tracked_players(args, camera, size)
    frames = []
    for g in rows["frames"]:
        if not args.start <= g < args.end:
            continue
        point, certainty = ball.get(g, (None, 0))
        seen = point is not None and certainty >= 0.999
        point = np.asarray(point, float) if seen else None
        frames.append(
            {
                "g": g,
                "time": (g - args.start) / args.fps,
                "players": players.get(g, []),
                "ball": point,
                "pitch": camera.image_to_world(point)[0] / size if seen else None,
            }
        )
    tracks = read_json(args.tracks)["tracks"]
    numbers = {t["id"]: t["number"] for t in tracks if t.get("number")}
    return frames, teams, numbers, size


OWNER_FIELDS = (
    "frame",
    "mark",
    "x",
    "y",
    "owner",
    "owner_team",
    "reason",
    "nearest_bh",
    "margin_bh",
    "error_px",
    "stable",
    "touch",
    "touch_reason",
)
EIGHT = [(np.cos(a), np.sin(a)) for a in np.arange(8) * np.pi / 4]


def nearest_in_reach(ball, players, rules=PassRules()):
    """``(track or None, reason, distance, margin, height)``; reach and margin only."""
    options = contact_options({"ball": np.asarray(ball, float), "players": players})
    if not options:
        return None, "nobody_near", None, None, None
    height = options[0][2].height
    margin = options[1][0] - options[0][0] if len(options) > 1 else None
    if options[0][0] > rules.reach:
        return None, "nobody_in_reach", options[0][0], margin, height
    if margin is not None and margin < rules.clear:
        return None, "two_players_equally_close", options[0][0], margin, height
    return options[0][1], "in_reach", options[0][0], margin, height


def stable_owner(ball, players, rules, click_px, click_bh):
    """``(answer, error_px, stable)``: does a click error change the answer?"""
    answer = nearest_in_reach(ball, players, rules)
    if answer[4] is None:
        return answer, 0.0, True
    error = max(click_px, click_bh * answer[4])
    ball = np.asarray(ball, float)
    stable = all(
        nearest_in_reach(ball + error * np.array(d), players, rules)[:2] == answer[:2]
        for d in EIGHT
    )
    return answer, error, stable


def mark_owners(
    marks,
    players,
    teams,
    fps,
    tracks=None,
    rules=PassRules(),
    click_px=3.0,
    click_bh=0.05,
    fill_s=0.0,
    fill="line",
):
    """``(rows, skipped)`` for human marks ``{frame: (action, point)}``; see the module text.

    ``players``: ``{frame: [Player]}`` on tracked frames. ``tracks``: ``{name: ball_track/1
    frames}``, judged on the same frames.
    """
    tracks = tracks or {}
    sure = {
        name: sorted(int(g) for g, e in frames.items() if e.get("measured"))
        for name, frames in tracks.items()
    }
    measured = sorted(g for g, (a, p) in marks.items() if a == "ball" and p)
    seq = [
        {
            "g": g,
            "time": g / fps,
            "players": players.get(g, []),
            "ball": np.asarray(marks[g][1], float),
        }
        for g in measured
    ]
    where = {g: i for i, g in enumerate(measured)}
    rows, skipped = [], Counter()
    for g in sorted(marks):
        action, point = marks[g]
        if g not in players:
            skipped[action, "not_a_tracked_frame"] += 1
            continue
        row = {"frame": g, "mark": action}
        if action in ("ball", "obscured") and point:
            (owner, reason, distance, margin, _), error, stable = stable_owner(
                point, players[g], rules, click_px, click_bh
            )
            row.update(
                x=round(point[0], 1),
                y=round(point[1], 1),
                owner=owner,
                owner_team=teams.get(owner),
                reason=reason,
                nearest_bh=None if distance is None else round(distance, 3),
                margin_bh=None if margin is None else round(margin, 3),
                error_px=round(error, 1),
                stable=stable,
            )
        if action == "ball" and point:
            i = where[g]
            close = [
                j
                for j in (i - 1, i + 1)
                if 0 <= j < len(seq)
                and abs(seq[j]["time"] - seq[i]["time"]) <= rules.near_s
            ]
            if len(close) == 2:
                row["touch"], _, row["touch_reason"] = touch_at(seq, i, rules)
            else:
                row["touch_reason"] = "marks_too_far_apart"
        for name, frames in tracks.items():
            entry = frames.get(str(g))
            claims = bool(entry and entry.get("measured"))
            point_xy = (entry["x"], entry["y"]) if claims else None
            kept = None
            if not claims and fill_s > 0 and fill == "line":
                point_xy = filled_position(frames, sure[name], g, fill_s * fps)
                claims = point_xy is not None
                row[f"{name}_filled"] = claims
            elif not claims and fill_s > 0 and fill == "keep":
                kept, row[f"{name}_kept_why"] = kept_owner(
                    frames, sure[name], g, fill_s * fps, players, rules
                )
                row[f"{name}_kept"] = kept is not None
            row[f"{name}_claims"] = claims
            if claims:
                answer = nearest_in_reach(point_xy, players[g], rules)
                row[f"{name}_owner"], row[f"{name}_reason"] = answer[:2]
            elif kept is not None:
                row[f"{name}_owner"], row[f"{name}_reason"] = kept, "keeps_it"
            if action in ("ball", "obscured") and point:
                row[f"{name}_agrees"] = (
                    (
                        kept is not None
                        and row["reason"] == "in_reach"
                        and kept == row["owner"]
                    )
                    or claims
                    and (
                        row[f"{name}_owner"],
                        row[f"{name}_reason"],
                    )
                    == (row["owner"], row["reason"])
                )
            else:
                row[f"{name}_agrees"] = not claims
        rows.append(row)
    return rows, skipped


def filled_position(frames, sure, g, longest):
    """Straight-line position at ``g`` between the measured frames around it, or None.

    Only for gaps of at most ``longest`` frames from one measured position to the next. A filled
    position may say who is near the ball, never that the ball was played.
    """
    i = bisect_left(sure, g)
    if i == 0 or i == len(sure):
        return None
    a, b = sure[i - 1], sure[i]
    if b - a > longest:
        return None
    ea, eb = frames[str(a)], frames[str(b)]
    w = (g - a) / (b - a)
    return (ea["x"] + w * (eb["x"] - ea["x"]), ea["y"] + w * (eb["y"] - ea["y"]))


def kept_owner(frames, sure, g, longest, players, rules):
    """``(track or None, why)``: the player in reach at both measured ends of a short gap.

    No ball position is claimed: the gap says only that this player kept the ball.
    """
    i = bisect_left(sure, g)
    if i == 0 or i == len(sure):
        return None, "no_measured_end"
    a, b = sure[i - 1], sure[i]
    if b - a > longest:
        return None, "gap_too_long"
    if a not in players or b not in players:
        return None, "end_not_tracked"
    ends = [
        nearest_in_reach((frames[str(f)]["x"], frames[str(f)]["y"]), players[f], rules)
        for f in (a, b)
    ]
    if any(e[1] == "two_players_equally_close" for e in ends):
        return None, "two_close_at_an_end"
    if any(e[1] != "in_reach" for e in ends):
        return None, "nobody_in_reach_at_an_end"
    if ends[0][0] != ends[1][0]:
        return None, "different_players_at_the_ends"
    return ends[0][0], "kept"


def owner_summary(rows, names):
    """Counts per mark kind, owner reasons and agreement of each ball track."""
    out = {}
    for kind in sorted({r["mark"] for r in rows}):
        mine = [r for r in rows if r["mark"] == kind]
        part = {"marks": len(mine)}
        if kind in ("ball", "obscured"):
            stable = [r for r in mine if r.get("stable")]
            part["reasons"] = Counter(r.get("reason") for r in mine)
            part["stable"] = len(stable)
            if kind == "ball":
                part["touch"] = Counter(
                    "touch" if r.get("touch") else r.get("touch_reason") for r in mine
                )
            for name in names:
                part[name] = {
                    "claims": sum(r[f"{name}_claims"] for r in mine),
                    "same_answer_on_stable_marks": sum(
                        r[f"{name}_agrees"] for r in stable
                    ),
                    "stable_marks": len(stable),
                    "same_owner_where_mark_has_one": sum(
                        r[f"{name}_agrees"] for r in stable if r.get("owner")
                    ),
                    "stable_marks_with_owner": sum(
                        bool(r.get("owner")) for r in stable
                    ),
                }
        else:
            for name in names:
                part[name] = {
                    "claims_ball_error": sum(r[f"{name}_claims"] for r in mine)
                }
        out[kind] = part
    return out


def track_frames(data):
    """``{str(frame): {x, y, measured}}`` from ``ball_track/1`` or a ``load_ball`` path file."""
    if isinstance(data["frames"], dict):
        return data["frames"]
    out = {}
    for g, point, certainty in zip(
        data["frames"], data["ball_xy"], data["confidence"], strict=True
    ):
        if point is not None:
            out[str(g)] = {"x": point[0], "y": point[1], "measured": certainty >= 0.999}
    return out


def owners_main(argv):
    from training.player_tracks.ball_sources import read_labels

    parser = argparse.ArgumentParser(description="Nearest in reach per human ball mark")
    parser.add_argument("--tracks", type=Path, required=True, help="player_tracks/1")
    parser.add_argument(
        "--track-teams", nargs=2, required=True, metavar=("A=KIT", "B=KIT")
    )
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--game-json", type=Path, required=True, help="segment offsets")
    parser.add_argument("--labels", type=Path, required=True, help="ball_labels.jsonl")
    parser.add_argument(
        "--ball-track",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="ball_track/1 to judge on the same frames; repeatable",
    )
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--click-px", type=float, default=3.0)
    parser.add_argument("--click-bh", type=float, default=0.05)
    parser.add_argument(
        "--fill-s",
        type=float,
        default=0.0,
        help="fill tracker gaps up to this long from both sides, marked filled",
    )
    parser.add_argument(
        "--fill",
        choices=("line", "keep"),
        default="line",
        help="line: a straight-line position; keep: only the player in reach at both ends",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    camera = FieldCamera.load(args.camera)
    size = np.array([camera.length_m, camera.width_m])
    players, teams = tracked_players(args, camera, size)
    marks = read_labels(args.labels, read_json(args.game_json))
    tracks = {}
    for item in args.ball_track:
        name, path = item.split("=", 1)
        tracks.setdefault(name, {}).update(track_frames(read_json(Path(path))))
    rows, skipped = mark_owners(
        marks,
        players,
        teams,
        args.fps,
        tracks,
        click_px=args.click_px,
        click_bh=args.click_bh,
        fill_s=args.fill_s,
        fill=args.fill,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    fields = list(OWNER_FIELDS) + [
        f"{name}_{part}"
        for name in tracks
        for part in (
            "claims",
            "filled",
            "kept",
            "kept_why",
            "owner",
            "reason",
            "agrees",
        )
    ]
    write_rows(args.output / "owners.csv", rows, fields)
    summary = {
        "rule": "nearest in reach (reach and margin of the touch rule); not a touch",
        "rules": vars(PassRules()),
        "click_error": {"px": args.click_px, "body_heights": args.click_bh},
        "fill_s": args.fill_s,
        "fill": args.fill,
        "skipped": {f"{a}:{why}": n for (a, why), n in skipped.items()},
        "by_mark": owner_summary(rows, list(tracks)),
    }
    (args.output / "owners-summary.json").write_text(
        json.dumps(summary, indent=1, default=str)
    )
    print(json.dumps(summary, indent=1, default=str))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=Path, required=True, help="b_person_rows/1 JSON")
    parser.add_argument("--tracks", type=Path, required=True, help="player_tracks/1")
    parser.add_argument(
        "--track-teams", nargs=2, required=True, metavar=("A=KIT", "B=KIT")
    )
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--game-json", type=Path)
    parser.add_argument(
        "--ball-track", type=Path, help="rebuilt from --rows if omitted"
    )
    parser.add_argument("--goals", type=Path, help="goals.csv, to skip dead time")
    parser.add_argument("--shots", type=Path, help="shots.csv, to name shooters")
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.set_defaults(near=None, framer_config=None)
    args = parser.parse_args()
    frames, teams, numbers, size = load_frames(args)
    if args.goals:
        frames = without_dead_ball(frames, dead_times(args.goals))
    passes, spells, touches = find_passes(frames, teams, size)
    for item in passes:
        item["number"] = numbers.get(item["track"], "")
        item["receiver_number"] = numbers.get(item["receiver"], "")
    args.output.mkdir(parents=True, exist_ok=True)
    write_rows(args.output / "passes.csv", passes, PASS_FIELDS)
    write_rows(
        args.output / "pass_stats.csv",
        pass_stats(frames, teams, passes, spells, numbers),
        STAT_FIELDS,
    )
    events = [
        (name, read_rows(path), key)
        for name, path, key in (
            ("goal", args.goals, "goal_frame"),
            ("shot", args.shots, "frame"),
        )
        if path
    ]
    write_rows(
        args.output / "shooters.csv",
        shooters(frames, spells, teams, numbers, events),
        SHOOTER_FIELDS,
    )
    print(
        json.dumps(
            {
                "samples": len(frames),
                "touch_evidence": Counter(reason for _, _, reason in touches),
                "spells": len(spells),
                "outcomes": Counter(p["outcome"] for p in passes),
                "reasons": Counter(p["reason"] for p in passes),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["owners"]:
        owners_main(sys.argv[2:])
    else:
        main()
