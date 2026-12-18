"""Tracing the ball back from a goal, on the made-up game of the goals tests."""

import numpy as np

from tests.test_player_track_goals import FPS, MOUTHS
from training.player_tracks.observations import Observations
from training.player_tracks.strikes import body_gap, ending, trace

GOAL = 400
MOUTH = MOUTHS["left"]
STRIKE = MOUTH.centre + [500, 60]


def ball(frame):
    """Rolls slowly to the strike at frame 380, then flies into the left goal."""
    if frame <= 380:
        return STRIKE + [4 * (380 - frame), 0]
    return STRIKE + (MOUTH.centre - STRIKE) * (frame - 380) / (GOAL - 380)


def scene(extra=lambda frame: [], hidden=()):
    frames = np.arange(300, 409, 4)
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


def test_the_path_runs_from_the_roll_through_the_strike_to_the_goal():
    path = scene()
    assert follows_ball(path)
    assert path[0][0] <= 320 and path[-1][0] >= GOAL


def test_a_stronger_parked_ball_is_not_followed():
    parked = [*(MOUTH.centre + [900, 300]), 0.9]
    assert follows_ball(scene(lambda frame: [parked]))


def test_missed_sightings_are_bridged():
    path = scene(hidden=(372, 376, 388))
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
