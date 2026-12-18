"""Passes from clear touches on either side of a ball seen travelling."""

from types import SimpleNamespace

import numpy as np
import pytest

from training.player_tracks.passes import (
    dead_times,
    find_passes,
    last_player,
    pass_stats,
    without_dead_ball,
)

STEP = 0.2
SIZE = [80.0, 50.0]
TEAMS = {1: "white", 2: "white", 3: "black", 4: None}


def player(track, x):
    return SimpleNamespace(track=track, foot=np.array([x, 500.0]), height=100.0)


def clip(path, players):
    """``path``: ball column per sample or None; ``players``: ``{track: column}``."""
    frames = []
    for i, x in enumerate(path):
        ball = None if x is None else np.array([x, 495.0])
        frames.append(
            {
                "g": 4 * i,
                "time": i * STEP,
                "players": [player(track, at) for track, at in players.items()],
                "ball": ball,
                "pitch": None if ball is None else ball / [2000.0, 1000.0],
            }
        )
    return frames


def outcomes(path, players):
    passes, _, _ = find_passes(clip(path, players), TEAMS, SIZE)
    return [(p["track"], p["outcome"], p["receiver"]) for p in passes]


FLIGHT = [300, 300, 300, 450, 600, 750, 900, 900, 900]


def test_teammate_touch_completes_a_pass():
    assert outcomes(FLIGHT, {1: 300, 2: 900}) == [(1, "completed", 2)]


def test_opponent_touch_makes_it_incomplete():
    assert outcomes(FLIGHT, {1: 300, 3: 900}) == [(1, "incomplete", 3)]


def test_unknown_team_is_not_guessed():
    assert outcomes(FLIGHT, {1: 300, 4: 900}) == [(1, "unknown", 4)]


def test_nobody_after_is_unknown():
    assert outcomes(FLIGHT, {1: 300}) == [(1, "unknown", None)]


def test_ball_running_past_a_player_is_not_their_touch():
    assert outcomes(FLIGHT, {1: 300, 3: 600, 2: 900}) == [(1, "completed", 2)]


def test_ball_unseen_on_the_way_is_unknown():
    path = [300, 300, 300, None, None, None, None, None, 900, 900, 900]
    assert outcomes(path, {1: 300, 2: 900}) == [(1, "unknown", 2)]


def test_a_dribble_is_not_a_pass():
    frames = clip(range(300, 1200, 60), {})
    for frame in frames:
        frame["players"] = [player(1, frame["ball"][0] - 10)]
    assert find_passes(frames, TEAMS, SIZE)[0] == []


def test_completion_leaves_out_unknown_attempts():
    frames = clip(FLIGHT + [750, 600, 450, 300, 300, 300], {1: 300, 2: 900})
    passes, spells, _ = find_passes(frames, TEAMS, SIZE)
    passes.append({"track": 1, "outcome": "unknown", "receiver": None})
    rows = {r["track"]: r for r in pass_stats(frames, TEAMS, passes, spells, {1: "9"})}
    assert rows[1]["completion_pct"] == pytest.approx(100)
    assert (rows[1]["attempts"], rows[1]["judged"]) == (2, 1)
    assert (rows[1]["number"], rows[1]["received"], rows[2]["received"]) == ("9", 1, 1)


def test_a_jump_of_the_ball_track_is_not_a_pass():
    path = [300, 300, 300, 1700, 1700, 1700]
    assert outcomes(path, {1: 300, 2: 1700}) == []


def test_nothing_counts_between_a_goal_and_its_restart(tmp_path):
    goals = tmp_path / "goals.csv"
    goals.write_text("goal_frame,restart_frame\n0,400\n,900\n", encoding="utf-8")
    assert dead_times(goals) == [(0, 400)]
    frames = without_dead_ball(clip(FLIGHT, {1: 300, 2: 900}), dead_times(goals))
    assert find_passes(frames, TEAMS, SIZE)[0] == []


def test_ball_between_two_players_side_by_side_is_not_a_pass():
    path = [300, 300, 300, 480, 480, 480]
    assert outcomes(path, {1: 300, 2: 480}) == []


@pytest.mark.parametrize(
    "team, frame, expected",
    [("white", 16, 1), ("black", 16, None), ("white", 60, None)],
)
def test_shooter_is_the_attacker_who_touched_it_last(team, frame, expected):
    path = [300, 300, 300, 450, 600, 750] + [None] * 12
    frames = clip(path, {1: 300})
    _, spells, _ = find_passes(frames, TEAMS, SIZE)
    assert last_player(frames, spells, TEAMS, frame, team)[0] == expected
