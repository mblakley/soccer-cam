"""Shots: a fast flight of the ball toward a goal mouth while play is at that end.

Definitions
-----------
Shot candidate: a flight (``flights.py``) moving toward one goal at ``slowest_ms`` or more
across the picture, started within ``range_m`` of it, whose path carried straight on meets
the goal's columns within ``reach_s``, with ``players`` or more players near that goal.
Crosses, clearances and through balls that point at the goal look the same from one
camera, so a candidate is evidence of a shot, not proof.

Clear and weak: a clear candidate has ``clear_sightings`` sightings averaging
``clear_score``. Weak ones are mostly corners, crosses and chance alignments (by eye, on
one game), so they are left out unless asked for (``--weak``).

Speeds and distances are sideways, across the camera's view at the goal's distance. They
do not use the ball's ground position, which is badly wrong for a ball in the air, and
they are lower limits on the true ones.

Outcome
-------
goal: the flight that led to a goal found from its restart (``goals.py``).
off_target: the path passes clearly over the bar.
unknown: everything else. Whether a ball level with the mouth was saved, blocked or passed
in front of or behind the goal cannot be told from these positions.
"""

import argparse
import json
from dataclasses import dataclass

import numpy as np

from training.player_tracks.camera import FieldCamera
from training.player_tracks.flights import all_flights
from training.player_tracks.goals import (
    add_inputs,
    clock,
    find_goals,
    team_attacking,
    write_rows,
)
from training.player_tracks.observations import (
    SIDES,
    Observations,
    goal_mouths,
    halves,
)

FIELDS = (
    "half",
    "frame",
    "end_frame",
    "time",
    "goal_side",
    "team",
    "shooter",
    "outcome",
    "confidence",
    "speed_ms",
    "range_m",
    "height_at_goal",
    "sightings",
    "ball_score",
    "players_near_goal",
)


@dataclass(frozen=True)
class ShotRules:
    slowest_ms: float = 6.0
    fastest_ms: float = 25.0
    range_m: float = 32.0
    reach_s: float = 0.8
    evidence: float = 0.8  # sum of detector scores along the flight
    clear_sightings: int = 4
    clear_score: float = 0.3
    weak: bool = False  # keep candidates that are not clear
    players: int = 5
    players_m: float = 25.0
    low: float = -0.6  # height at the goal, in goal heights
    high: float = 2.0
    over_bar: float = 1.35
    same_s: float = 3.0  # candidates closer than this are one shot


def mouth_distance(camera, mouth):
    """Metres from the camera to the goal, for turning pixels into metres."""
    middle = camera.image_to_world(mouth.feet.mean(axis=0))[0]
    return float(np.hypot(*(middle - np.asarray(camera.position[:2]))))


def players_near(obs, camera, mouth, frame, rules=ShotRules()):
    boxes = obs.people_at(int(np.searchsorted(obs.frames, frame)))
    feet = camera.image_to_world(np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
    goal = camera.image_to_world(mouth.feet.mean(axis=0))[0]
    inside = (feet >= 1).all(axis=1) & (feet <= [camera.length_m, camera.width_m]).all(
        axis=1
    )
    near = np.linalg.norm(feet - goal, axis=1) < rules.players_m
    return int((inside & near).sum())


def toward_goal(flight, mouth, metres_per_pixel, fps, rules=ShotRules()):
    """How a flight meets a goal mouth, or None when it does not."""
    sign = -1 if mouth.side == "left" else 1
    middle = mouth.feet[:, 0].mean()
    if (flight.points[0, 0] - middle) * sign >= 0:
        return None
    tail = slice(-4, None)
    frames, points = flight.frames[tail], flight.points[tail]
    step = (points[-1] - points[0]) / (frames[-1] - frames[0])
    speed = float(np.hypot(*step)) * fps * metres_per_pixel
    if step[0] * sign <= 0 or not rules.slowest_ms <= speed <= rules.fastest_ms:
        return None
    away = float(np.linalg.norm(flight.points[0] - [middle, mouth.centre[1]]))
    if away * metres_per_pixel > rules.range_m:
        return None
    left = (middle - points[-1, 0]) / step[0] / fps
    if left > rules.reach_s:
        return None
    if left > 0:
        meets = points[-1] + step * left * fps
    else:
        order = np.argsort(flight.points[:, 0])
        row = np.interp(middle, flight.points[order, 0], flight.points[order, 1])
        meets = np.array([middle, row])
    height = float(mouth.coordinates(meets)[0, 1])
    if not rules.low <= height <= rules.high:
        return None
    return {"speed": speed, "range": away * metres_per_pixel, "height": height}


def find_shots(
    obs,
    camera,
    mouths,
    periods,
    flights,
    rules=ShotRules(),
    goals=(),
    defends_left=None,
):
    """Shot rows in time order; a goal's own flight is added when none was found."""
    scale = {s: mouth_distance(camera, mouths[s]) / camera.focal for s in SIDES}
    shots = []
    for name, start, end in periods:
        found = []
        for flight in flights:
            if not start <= flight.frames[0] < end:
                continue
            if flight.scores.sum() < rules.evidence:
                continue
            clear = (
                len(flight.frames) >= rules.clear_sightings
                and flight.scores.mean() >= rules.clear_score
            )
            if not clear and not rules.weak:
                continue
            for side in SIDES:
                meets = toward_goal(flight, mouths[side], scale[side], obs.fps, rules)
                if not meets:
                    continue
                near = players_near(obs, camera, mouths[side], flight.frames[0], rules)
                if near < rules.players:
                    continue
                found.append(
                    {
                        "half": name,
                        "frame": int(flight.frames[0]),
                        "end_frame": int(flight.frames[-1]),
                        "time": clock(flight.frames[0], start, obs.fps),
                        "goal_side": side,
                        "team": team_attacking(side, name, defends_left),
                        "shooter": "unknown",
                        "outcome": "off_target"
                        if meets["height"] > rules.over_bar
                        else "unknown",
                        "confidence": "medium" if clear else "low",
                        "speed_ms": round(meets["speed"], 1),
                        "range_m": round(meets["range"], 1),
                        "height_at_goal": round(meets["height"], 2),
                        "sightings": len(flight.frames),
                        "ball_score": round(float(flight.scores.mean()), 2),
                        "players_near_goal": near,
                    }
                )
        kept = []
        for shot in sorted(found, key=lambda s: -s["ball_score"] * s["sightings"]):
            if all(
                shot["goal_side"] != other["goal_side"]
                or abs(shot["frame"] - other["frame"]) > rules.same_s * obs.fps
                for other in kept
            ):
                kept.append(shot)
        shots += sorted(kept, key=lambda s: s["frame"])
    for goal in goals:
        mark_goal(shots, goal, obs.fps, periods, rules)
    return sorted(shots, key=lambda s: s["frame"])


def mark_goal(shots, goal, fps, periods, rules):
    """Call the shot at the goal's moment a goal, or add the goal as a shot."""
    if goal["goal_frame"] == "":
        return
    for shot in shots:
        if (
            shot["goal_side"] == goal["goal_side"]
            and abs(shot["end_frame"] - goal["goal_frame"]) <= rules.same_s * fps
        ):
            shot.update(outcome="goal", confidence=goal["confidence"])
            return
    start = next(start for name, start, _ in periods if name == goal["half"])
    shots.append(
        dict.fromkeys(FIELDS, "")
        | {key: goal[key] for key in ("half", "goal_side", "team", "confidence")}
        | {
            "frame": goal["goal_frame"],
            "end_frame": goal["goal_frame"],
            "time": clock(goal["goal_frame"], start, fps),
            "shooter": "unknown",
            "outcome": "goal",
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_inputs(parser)
    parser.add_argument(
        "--weak", action="store_true", help="also list weak candidates (low precision)"
    )
    args = parser.parse_args()
    obs = Observations.load(args.detections)
    camera = FieldCamera.load(args.camera)
    with open(args.game_json, encoding="utf-8") as file:
        periods = halves(json.load(file))
    mouths = goal_mouths(camera, args.goal_mouths)
    flights = all_flights(obs, camera, mouths, periods)
    goals, _, _ = find_goals(
        obs, camera, mouths, periods, flights, defends_left=args.defends_left
    )
    shots = find_shots(
        obs,
        camera,
        mouths,
        periods,
        flights,
        ShotRules(weak=args.weak),
        goals=goals,
        defends_left=args.defends_left,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    write_rows(args.output / "shots.csv", shots, FIELDS)
    print(f"{len(flights)} flights, {len(shots)} shot candidates")
    for shot in shots:
        print(*(f"{key}={shot[key]}" for key in FIELDS if shot[key] != ""))


if __name__ == "__main__":
    main()
