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
"""

import argparse
import csv
import json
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
    main()
