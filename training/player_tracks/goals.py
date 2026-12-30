"""Goals from the restart that follows them, then from the ball at the goal mouth.

Definitions
-----------
Centre spot: where the ball lay waiting for the kick-offs that open the halves. It is
measured from those sightings, because the camera model can be a metre out.

Restart: the ball seen on the centre spot several times with no long gap, more than
``opening_s`` into a half, with the centre circle nearly empty of players when it is last
seen there. A ball crossing the spot in play is seen there once.

Goal: a restart. Every goal is followed by one (unless the half ends first), and little else
puts a still ball on that spot. The ball near a goal mouth alone is never called a goal:
saves, misses and balls behind the net look the same from here.

Which goal: two signals. (1) The team that conceded kicks off and nearly always plays the
ball back into its own half, so the first clear movement off the spot points to the goal
that was scored in. (2) The mouth into which the ball last moved (``flights.py``) before the
restart, leaving time for the walk back. A ball lying in a mouth is no evidence: posts and
net corners are called balls all game. The two must not disagree: otherwise the side is
unknown. The end of that flight is the goal moment, an estimate good to a few seconds.

Which team: the scoring team attacks the goal scored in. That needs to be told who defends
the left goal in the first half (``--defends-left``); ends swap at half time.
"""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from training.player_tracks.camera import FieldCamera
from training.player_tracks.flights import all_flights
from training.player_tracks.observations import (
    SIDES,
    Observations,
    goal_mouths,
    halves,
)

FIELDS = (
    "half",
    "goal_frame",
    "goal_time",
    "restart_frame",
    "restart_time",
    "goal_side",
    "team",
    "scorer",
    "confidence",
    "spot_sightings",
    "spot_seconds",
    "players_in_circle",
    "kickoff_direction",
    "mouth_side",
    "mouth_sightings",
)


@dataclass(frozen=True)
class GoalRules:
    spot_x_m: float = 0.35  # how far from the spot a sighting may be, along the field
    spot_y_m: float = 1.2  # and across it, where a pixel covers far more ground
    sightings: int = 3
    dwell_s: float = 0.5
    sighting_gap_s: float = 5.0  # players hide the waiting ball
    opening_s: float = 30.0  # the kick-off that opens the half is not a goal
    circle_m: float = 8.0
    circle_players: int = 4
    kick_s: float = 4.0  # watch the ball this long after it leaves the spot
    kick_m: float = 3.0
    walk_s: float = 8.0  # the least time from a goal to its restart
    search_s: float = 120.0
    mouth_margin: float = 0.15
    flight_evidence: float = 0.8  # sum of detector scores along the flight
    ball_score: float = 0.15


def centre_spot(obs, camera, periods, rules=GoalRules()):
    """``(pixel, source)`` of the centre spot, measured at the opening kick-offs."""
    middle = np.array([camera.length_m / 2, camera.width_m / 2])
    guess = camera.world_to_image(middle)[0]
    ball_frames = obs.ball_frames
    near = np.linalg.norm(camera.image_to_world(obs.balls[:, :2]) - middle, axis=1) < 4
    found = []
    for _, start, _ in periods:
        waiting = (ball_frames >= start - 20 * obs.fps) & (
            ball_frames <= start + obs.fps
        )
        points = obs.balls[near & waiting, :2]
        if len(points) < 5:
            continue
        # The ball lies still, so its sightings pile up; anything else is spread out.
        close = np.linalg.norm(points[:, None] - points[None], axis=2) < 10
        pile = points[close[close.sum(axis=1).argmax()]]
        if len(pile) >= 5:
            found.append(np.median(pile, axis=0))
    if not found:
        return guess, "camera"
    return np.mean(found, axis=0), f"{len(found)} opening kick-offs"


def pixels_per_metre(camera, pixel):
    """Columns per metre along the field and rows per metre across it, at a pixel."""
    here = camera.image_to_world(pixel)[0]
    along = camera.world_to_image([here - [0.5, 0], here + [0.5, 0]])
    across = camera.world_to_image([here - [0, 0.5], here + [0, 0.5]])
    return abs(along[1, 0] - along[0, 0]), abs(across[1, 1] - across[0, 1])


def groups(values, gap):
    """Index runs of sorted ``values`` whose neighbours are at most ``gap`` apart."""
    if not len(values):
        return []
    return np.split(np.arange(len(values)), np.flatnonzero(np.diff(values) > gap) + 1)


def find_restarts(obs, camera, periods, spot, rules=GoalRules()):
    per_x, per_y = pixels_per_metre(camera, spot)
    offset = np.abs(obs.balls[:, :2] - spot)
    on_spot = (offset[:, 0] <= rules.spot_x_m * per_x) & (
        offset[:, 1] <= rules.spot_y_m * per_y
    )
    seen = np.unique(obs.ball_frames[on_spot])
    middle = camera.image_to_world(spot)[0]
    restarts = []
    for name, start, end in periods:
        inside = seen[(seen >= start + rules.opening_s * obs.fps) & (seen < end)]
        for run in groups(inside, rules.sighting_gap_s * obs.fps):
            frames = inside[run]
            dwell = (frames[-1] - frames[0]) / obs.fps
            if len(frames) < rules.sightings or dwell < rules.dwell_s:
                continue
            boxes = obs.people_at(int(np.searchsorted(obs.frames, frames[-1])))
            feet = camera.image_to_world(
                np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
            )
            crowd = int((np.linalg.norm(feet - middle, axis=1) < rules.circle_m).sum())
            if crowd > rules.circle_players:
                continue
            restarts.append(
                {
                    "half": name,
                    "half_start": start,
                    "first": int(frames[0]),
                    "frame": int(frames[-1]),
                    "sightings": len(frames),
                    "seconds": dwell,
                    "players_in_circle": crowd,
                }
            )
    return restarts


def kickoff_direction(obs, camera, restart, spot, rules=GoalRules()):
    """Side the ball is first played to, from sightings that move steadily away."""
    middle = camera.image_to_world(spot)[0]
    frames = obs.ball_frames
    after = (
        (frames > restart["frame"])
        & (frames <= restart["frame"] + rules.kick_s * obs.fps)
        & (obs.balls[:, 2] >= rules.ball_score)
    )
    times = (frames[after] - restart["frame"]) / obs.fps
    away = camera.image_to_world(obs.balls[after, :2]) - middle
    reach = np.linalg.norm(away, axis=1)
    # A played ball covers 1-25 m/s from the spot; other balls nearby do not fit that.
    fits = (reach >= rules.kick_m) & (reach <= 25 * times) & (reach >= 1.0 * times)
    if not fits.any():
        return None
    first = np.sort(np.unique(times[fits]))[:3]
    sides = away[fits & np.isin(times, first), 0]
    if (sides < -1).sum() > (sides > 1).sum():
        return "left"
    if (sides > 1).sum() > (sides < -1).sum():
        return "right"
    return None


def last_mouth_flight(obs, mouths, flights, restart, rules=GoalRules(), earliest=0):
    """The last clear flight into a goal mouth before the walk back to the centre."""
    low = max(
        earliest, restart["half_start"], restart["first"] - rules.search_s * obs.fps
    )
    high = restart["first"] - rules.walk_s * obs.fps
    found = []
    for flight in flights:
        if not low <= flight.frames[-1] <= high:
            continue
        for side in SIDES:
            sign = -1 if side == "left" else 1
            if flight.step[0] * sign <= 0:
                continue
            if mouths[side].contains(flight.points[-1:], rules.mouth_margin)[0]:
                found.append((float(flight.scores.sum()), side, flight))
    found = [item for item in found if item[0] >= rules.flight_evidence]
    if not found:
        return None
    score, side, flight = max(found, key=lambda item: item[2].frames[-1])
    return {
        "side": side,
        "last": int(flight.frames[-1]),
        "sightings": len(flight.frames),
        "score": score,
    }


def team_attacking(side, half, defends_left):
    """``defends_left`` is (first half, second half); ends swap at half time."""
    if not defends_left or side not in SIDES:
        return "unknown"
    return defends_left[(side == "left") == (half == "first_half")]


def clock(frame, start, fps):
    seconds = max(0, round((frame - start) / fps))
    return f"{seconds // 60}:{seconds % 60:02d}"


def find_goals(
    obs, camera, mouths, periods, flights, rules=GoalRules(), defends_left=None
):
    """``(goals, spot, source)``."""
    spot, source = centre_spot(obs, camera, periods, rules)
    goals, previous = [], 0
    for restart in find_restarts(obs, camera, periods, spot, rules):
        kick = kickoff_direction(obs, camera, restart, spot, rules)
        visit = last_mouth_flight(obs, mouths, flights, restart, rules, previous)
        previous = restart["frame"]
        votes = {kick, visit and visit["side"]} - {None}
        side = votes.pop() if len(votes) == 1 else None
        agreed = side is not None and kick is not None and visit is not None
        goals.append(
            {
                "half": restart["half"],
                "goal_frame": visit["last"] if visit and side else "",
                "goal_time": clock(visit["last"], restart["half_start"], obs.fps)
                if visit and side
                else "",
                "restart_frame": restart["frame"],
                "restart_time": clock(restart["frame"], restart["half_start"], obs.fps),
                "goal_side": side or "unknown",
                "team": team_attacking(side, restart["half"], defends_left),
                "scorer": "unknown",
                "confidence": "high" if agreed else "medium" if side else "low",
                "spot_sightings": restart["sightings"],
                "spot_seconds": round(float(restart["seconds"]), 1),
                "players_in_circle": restart["players_in_circle"],
                "kickoff_direction": kick or "unknown",
                "mouth_side": visit["side"] if visit else "none",
                "mouth_sightings": visit["sightings"] if visit else 0,
            }
        )
    return goals, spot, source


def write_rows(path, rows, fields):
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def add_inputs(parser):
    parser.add_argument("--detections", required=True, help="candidates/2 JSON")
    parser.add_argument("--game-json", required=True, help="for the half times")
    parser.add_argument("--camera", required=True, help="field_camera/1 JSON")
    parser.add_argument("--goal-mouths", help="JSON with measured post feet")
    parser.add_argument(
        "--defends-left",
        nargs=2,
        metavar=("FIRST_HALF", "SECOND_HALF"),
        help="team defending the left goal in each half, e.g. white black",
    )
    parser.add_argument("--output", type=Path, required=True, help="result directory")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_inputs(parser)
    args = parser.parse_args()
    obs = Observations.load(args.detections)
    camera = FieldCamera.load(args.camera)
    with open(args.game_json, encoding="utf-8") as file:
        periods = halves(json.load(file))
    mouths = goal_mouths(camera, args.goal_mouths)
    flights = all_flights(obs, camera, mouths, periods)
    goals, spot, source = find_goals(
        obs, camera, mouths, periods, flights, defends_left=args.defends_left
    )
    args.output.mkdir(parents=True, exist_ok=True)
    write_rows(args.output / "goals.csv", goals, FIELDS)
    print(f"centre spot {spot.round(1).tolist()} from {source}; {len(goals)} goals")
    for goal in goals:
        print({key: goal[key] for key in FIELDS if goal[key] != ""})


if __name__ == "__main__":
    main()
