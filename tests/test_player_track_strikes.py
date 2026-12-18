"""Tracing the ball back from a goal, on the made-up game of the goals tests."""

import numpy as np
import pytest

from tests.test_player_track_goals import FPS, MOUTHS
from training.player_tracks.observations import Observations
from training.player_tracks.strikes import (
    body_gap,
    contacts,
    ending,
    fill_teams,
    hidden_striker,
    overlap,
    shirt_shade,
    striker,
    trace,
    trail,
)

GOAL = 400
MOUTH = MOUTHS["left"]
STRIKE = MOUTH.centre + [500, 60]


def ball(frame):
    """Rolls slowly to the strike at frame 380, then flies into the left goal."""
    if frame <= 380:
        return STRIKE + [4 * (380 - frame), 0]
    return STRIKE + (MOUTH.centre - STRIKE) * (frame - 380) / (GOAL - 380)


def scene(extra=lambda frame: [], hidden=(), stride=4):
    frames = np.arange(300, 409, stride)
    balls = [
        ([[*ball(min(f, GOAL)), 0.5]] if f not in hidden else []) + extra(f)
        for f in frames
    ]
    obs = Observations.build(frames, balls, [[] for _ in frames], FPS)
    x, y = STRIKE
    people = {int(f): [[x - 15, y - 80, x + 15, y + 5, 0.9]] for f in frames}
    return trace(obs, people, MOUTH, GOAL, np.ones(len(obs.balls), bool))


def follows_ball(path):
    return all(np.allclose(p[1:3], ball(min(p[0], GOAL))) for p in path)


@pytest.mark.parametrize("stride", [1, 4])
def test_the_path_runs_from_the_roll_through_the_strike_to_the_goal(stride):
    path = scene(stride=stride)
    assert follows_ball(path)
    assert path[0][0] <= 320 and path[-1][0] >= GOAL


def test_a_stronger_parked_ball_is_not_followed():
    parked = [*(MOUTH.centre + [900, 300]), 0.9]
    assert follows_ball(scene(lambda frame: [parked]))


@pytest.mark.parametrize("stride", [1, 4])
def test_missed_sightings_are_bridged(stride):
    path = scene(hidden=range(369, 380), stride=stride)
    assert follows_ball(path)
    assert path[0][0] < 372 and path[-1][0] >= GOAL


def test_no_path_without_a_ball_at_the_goal():
    assert scene(hidden=range(380, 409)) == []


def test_distances():
    box = [[100, 100, 140, 200]]
    assert body_gap(box, (120, 150))[0] == 0
    assert body_gap(box, (190, 150))[0] == 0.5
    assert ending(MOUTH, [MOUTH.centre])[0] == 1
    assert ending(MOUTH, [MOUTH.centre + [900, 0]])[0] == 0


def strike_scene(stride, others=(), tracked=True, gap=0, hidden=(), at=(0, 0)):
    """The strike by player 1 of team A; ``others`` are ``(track, team, offset)``."""
    frames = np.arange(300, 409, stride)
    balls = [[] if f in hidden else [[*ball(min(f, GOAL)), 0.5]] for f in frames]
    obs = Observations.build(frames, balls, [[] for _ in frames], FPS)
    x, y = STRIKE
    cast = [(1 if tracked else None, "A", at), *others]
    boxes = [
        [x + dx - 15, y + dy - 80, x + dx + 15, y + dy + 5, 0.9]
        for _, _, (dx, dy) in cast
    ]
    people = {int(f): np.array(boxes) for f in frames}
    path = trace(obs, people, MOUTH, GOAL, np.ones(len(obs.balls), bool))

    def owner(frame, box):
        i = int(np.argmax(overlap(box, boxes)))
        if i == 0 and abs(frame - 380) < gap:
            return None
        return cast[i][0]

    teams = {track: team for track, team, _ in cast if track is not None}
    return striker(path, people, owner, teams, MOUTH, "A")


@pytest.mark.parametrize("stride", [1, 4])
def test_the_strike_is_given_to_the_player_at_the_bend(stride):
    found = strike_scene(stride)
    assert found["track"] == 1 and found["reason"] == "clear"
    assert abs(found["frame"] - 380) <= 4


@pytest.mark.parametrize("stride", [1, 4])
def test_a_striker_tracked_only_later_is_still_named(stride):
    assert strike_scene(stride, gap=12)["track"] == 1


def test_an_untracked_striker_is_not_replaced_by_someone_else():
    found = strike_scene(1, tracked=False)
    assert found["track"] is None and found["reason"] == "striker_not_tracked"


def test_a_defender_beside_the_striker_is_not_named():
    assert strike_scene(1, others=[(2, "B", (25, 0))])["track"] == 1


def test_a_teammate_nearer_the_camera_covering_the_ball_is_not_named():
    found = strike_scene(1, others=[(2, "A", (5, 45))])
    assert found["track"] == 1 and found["reason"] == "clear"


def test_a_teammate_just_as_close_makes_it_unclear():
    found = strike_scene(1, others=[(2, "A", (25, 0))])
    assert found["reason"] == "another_player_as_close"


def test_no_path_gives_no_striker():
    found = striker([], {}, lambda f, b: None, {}, MOUTH, "A")
    assert found["track"] is None and found["reason"] == "no_touch_found"


def test_a_ball_hidden_after_the_touch_is_not_clear():
    found = strike_scene(1, hidden=range(382, 394))
    assert found["reason"] == "ball_hidden_after_this_touch"


def test_an_opponent_nearer_the_ball_is_not_clear():
    found = strike_scene(1, others=[(2, "B", (0, 0))], at=(45, 0))
    assert found["track"] == 1 and found["reason"] == "opponent_closer"


def test_a_striker_hidden_behind_an_opponent_is_not_replaced_by_an_earlier_touch():
    """Only a defender is seen where the ball speeds up: nobody is named."""
    found = strike_scene(1, others=[(2, "B", (0, 0))], at=(160, 0))
    assert found["track"] is None
    assert found["reason"] == "striker_hidden"


def test_a_kick_that_spreads_over_two_frames_is_followed():
    """Sampled every frame, the ball is still speeding up once it has left the foot."""
    flight = MOUTH.centre - STRIKE
    moved = {380: 0.0, 381: 0.035}

    def at(frame):
        if frame < 380:
            return STRIKE
        return STRIKE + flight * moved.get(frame, min(0.035 + (frame - 381) / 13, 1))

    frames = np.arange(340, 409)
    obs = Observations.build(
        frames, [[[*at(f), 0.5]] for f in frames], [[] for _ in frames], FPS
    )
    x, y = STRIKE
    people = {int(f): np.array([[x - 8, y - 40, x + 8, y + 3, 0.9]]) for f in frames}
    path = trace(obs, people, MOUTH, GOAL, np.ones(len(obs.balls), bool))
    assert path[0][0] <= 345 and path[-1][0] >= 393
    assert all(np.allclose(p[1:3], at(p[0])) for p in path)


def test_the_net_stopping_the_ball_is_not_a_touch():
    """A player beside the goal is not credited when the ball slows down inside it."""
    x, y = MOUTH.centre
    path = [(f, x + 30 * max(390 - f, 0), y, 0.5) for f in range(380, 400)]
    people = {f: np.array([[x - 10, y - 60, x + 10, y, 0.9]]) for f in range(380, 400)}
    assert contacts(path, people, MOUTH) == []


def runner(name, frames, start=(1000, 500), speed=(-6, 2), since=0):
    """A 60 px player running straight, with boxes only in the given frames."""
    foot = [np.add(start, np.multiply(speed, f - since)) for f in frames]
    boxes = [[x - 12, y - 60, x + 12, y, 0.9] for x, y in foot]
    return {"id": name, "frames": list(frames), "boxes": boxes}


SEEN = [*range(0, 20), *range(40, 60)]  # covered from frame 20 to 39


def test_a_striker_covered_at_the_kick_is_found_by_his_running():
    tracks = [runner(1, SEEN), runner(2, range(60), start=(1000, 300))]
    path = [(30, 825.0, 558.0, 0.5)]
    assert hidden_striker(path, 30, tracks, {1: "A", 2: "A"}, "A", FPS) == 1
    assert hidden_striker(path, 30, tracks, {1: "B", 2: "A"}, "A", FPS) is None


def test_two_covered_teammates_who_both_fit_are_not_named():
    tracks = [runner(1, SEEN), runner(2, SEEN, start=(1010, 504))]
    path = [(30, 825.0, 562.0, 0.5)]
    assert hidden_striker(path, 30, tracks, {1: "A", 2: "A"}, "A", FPS) is None


def test_a_player_is_followed_back_through_his_earlier_tracks():
    tracks = [
        runner(1, range(0, 20)),
        runner(2, range(30, 50)),
        runner(3, range(60, 80)),
        runner(4, range(0, 50), start=(1000, 900)),
    ]
    teams = {1: "A", 2: "A", 3: "A", 4: "A"}
    assert trail(3, tracks, teams, FPS) == [3, 2, 1]
    assert trail(3, tracks, {**teams, 2: "B"}, FPS) == [3]
    assert trail(3, tracks, {**teams, 2: None}, FPS) == [3]


def test_an_unknown_marker_stops_the_trail_only_where_he_fits_better():
    late = runner(3, range(30, 50))
    close, far = runner(1, range(0, 20)), runner(2, range(0, 20), start=(1012, 500))
    assert trail(3, [close, far, late], {1: "A", 2: None, 3: "A"}, FPS) == [3, 1]
    assert trail(3, [close, far, late], {1: None, 2: "A", 3: "A"}, FPS) == [3]


def test_following_back_stops_where_two_players_fit():
    tracks = [
        runner(1, range(0, 20)),
        runner(2, range(0, 20), start=(1006, 504)),
        runner(3, range(30, 50)),
    ]
    assert trail(3, tracks, {1: "A", 2: "A", 3: "A"}, FPS) == [3]


def test_an_unknown_team_is_filled_only_from_a_clear_shirt():
    shades = {1: 40, 2: 50, 3: 200, 4: 210, 5: 190, 6: 120, 7: 20}
    teams = {1: "A", 2: "A", 3: "B", 4: "B", 5: None, 6: None, 7: None}
    filled = fill_teams(teams, shades)
    assert (filled[5], filled[6], filled[7]) == ("B", None, "A")
    assert fill_teams({1: "A", 5: None}, shades)[5] is None


def test_a_shirt_is_measured_where_nobody_covers_it():
    crop = np.full((192, 96, 3), 220, np.uint8)
    crop[:, 40:] = 10  # a dark shirt in front of the right side
    box = [100, 100, 148, 196]
    assert shirt_shade(crop, box, [[120, 100, 170, 196]]) == 220
    assert shirt_shade(crop, box, []) == 10
    assert shirt_shade(crop, box, [box]) is None
