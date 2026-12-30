"""Shots from straight, fast ball flights, on the made-up game of the goals tests."""

from dataclasses import replace

import numpy as np
import pytest

from tests.test_player_track_goals import (
    CAMERA,
    MOUTHS,
    PERIODS,
    game,
    into,
    openings,
    scored,
)
from training.player_tracks.flights import all_flights, find_flights, fixed_spots
from training.player_tracks.goals import find_goals
from training.player_tracks.shots import ShotRules, find_shots

ATTACK = [
    [4 + 2 * i, 24 + i] for i in range(6)
]  # six players in front of the left goal


def shots_in(obs):
    flights = all_flights(obs, CAMERA, MOUTHS, PERIODS)
    teams = ("white", "black")
    goals, _, _ = find_goals(obs, CAMERA, MOUTHS, PERIODS, flights, defends_left=teams)
    return find_shots(
        obs,
        CAMERA,
        MOUTHS,
        PERIODS,
        flights,
        goals=goals,
        defends_left=teams,
    )


def test_a_fast_ball_into_the_mouth_is_a_shot_with_unknown_outcome():
    (shot,) = shots_in(game(*openings(), into("left", 3000), crowd=ATTACK))
    assert (shot["goal_side"], shot["team"]) == ("left", "black")
    assert shot["outcome"] == "unknown"
    assert shot["frame"] == 2980


def test_play_must_be_at_that_end():
    assert shots_in(game(*openings(), into("left", 3000))) == []


def test_a_ball_coming_out_of_the_mouth_is_not_a_shot():
    start, end, path, pixel = into("left", 3000)

    def back(g):
        return path(start + end - g)

    obs = game(*openings(), (start, end, back, pixel), crowd=ATTACK)
    assert shots_in(obs) == []


def test_path_well_over_the_bar_is_off_target():
    start, end, path, pixel = into("left", 3000)

    def high(g):
        return path(g) - [0, MOUTHS["left"].height * 1.1]

    (shot,) = shots_in(game(*openings(), (start, end, high, pixel), crowd=ATTACK))
    assert shot["outcome"] == "off_target"


def test_the_flight_before_a_restart_is_the_goal():
    shots = shots_in(game(*openings(), *scored("left", 4000, "left")))
    assert [(s["outcome"], s["frame"]) for s in shots] == [("goal", 3440)]


def test_something_seen_on_one_spot_all_game_is_fixed():
    post = MOUTHS["left"].feet[0]
    obs = game((500, 7000, post, True), (3000, 3020, post + [300, 0], True))
    fixed = fixed_spots(obs, 400, 8000)
    moving = np.abs(obs.balls[:, 0] - post[0] - 300) < 1
    assert fixed[~moving].all()
    assert not fixed[moving].any()


@pytest.mark.parametrize("step, found", [(30, 1), (3, 0), (900, 0)])
def test_flights_have_the_speed_of_a_played_ball(step, found):
    path = (1000, 1020, lambda g: np.array([2000 + step * (g - 1000) / 4, 500]), True)
    assert len(find_flights(game(path), 400, 8000)) == found


def test_a_flight_survives_one_missing_sample():
    def path(g):
        return np.array([2000 + 10 * (g - 1000), 500])

    obs = game((1000, 1012, path, True), (1016, 1032, path, True))
    (flight,) = find_flights(obs, 400, 8000)
    assert len(flight.frames) == 7


def test_a_flight_seen_three_times_is_weak_and_left_out_by_default():
    obs = game(*openings(), into("left", 3000), crowd=ATTACK)
    (flight,) = find_flights(obs, 2900, 3100)
    short = replace(
        flight,
        frames=flight.frames[-3:],
        points=flight.points[-3:],
        scores=flight.scores[-3:],
    )
    assert find_shots(obs, CAMERA, MOUTHS, PERIODS, [short]) == []
    weak = find_shots(obs, CAMERA, MOUTHS, PERIODS, [short], ShotRules(weak=True))
    assert [s["confidence"] for s in weak] == ["low"]
