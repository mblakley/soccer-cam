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


def owners(marks, at, tracks=None):
    from training.player_tracks.passes import mark_owners

    on = {g: [player(t, x) for t, x in at.items()] for g in marks}
    return mark_owners(marks, on, TEAMS, fps=20.0, tracks=tracks)


def test_nearest_in_reach_names_the_closer_player():
    rows, _ = owners({0: ("ball", [310.0, 495.0])}, {1: 300, 3: 400})
    assert (rows[0]["owner"], rows[0]["reason"], rows[0]["stable"]) == (
        1,
        "in_reach",
        True,
    )


def test_two_players_equally_close_name_nobody():
    rows, _ = owners({0: ("ball", [350.0, 495.0])}, {1: 300, 3: 400})
    assert (rows[0]["owner"], rows[0]["reason"]) == (None, "two_players_equally_close")


def test_a_mark_near_the_margin_is_not_stable():
    # 1 is 0.40 body heights away and 3 is 0.56: margin 0.16, just over 0.15.
    rows, _ = owners({0: ("ball", [340.0, 495.0])}, {1: 300, 3: 396})
    assert rows[0]["owner"] == 1 and rows[0]["stable"] is False


def test_marks_off_tracked_frames_are_skipped():
    from training.player_tracks.passes import mark_owners

    _, skipped = mark_owners({2: ("ball", [300.0, 495.0])}, {0: []}, TEAMS, fps=20.0)
    assert skipped == {("ball", "not_a_tracked_frame"): 1}


def test_touch_verdict_needs_a_close_mark_on_each_side():
    far = {0: ("ball", [300.0, 495.0]), 40: ("ball", [300.0, 495.0])}
    rows, _ = owners(far, {1: 300})
    assert rows[0]["touch_reason"] == "marks_too_far_apart"
    close = {
        0: ("ball", [200.0, 495.0]),
        4: ("ball", [300.0, 495.0]),
        8: ("ball", [300.0, 395.0]),
    }
    rows, _ = owners(close, {1: 300})
    assert (rows[1]["touch"], rows[1]["touch_reason"]) == (1, "velocity_change")


def test_obscured_marks_get_an_owner_but_no_touch():
    rows, _ = owners({0: ("obscured", [305.0, 495.0])}, {1: 300})
    assert rows[0]["owner"] == 1 and "touch_reason" not in rows[0]


def test_a_tracker_claiming_a_ball_the_mark_says_is_missing_is_wrong():
    track = {
        "0": {"x": 300.0, "y": 495.0, "measured": True},
        "4": {"x": 1.0, "y": 1.0, "measured": False},
    }
    marks = {0: ("not_visible", None), 4: ("ball", [305.0, 495.0])}
    rows, _ = owners(marks, {1: 300}, {"ours": track})
    assert rows[0]["ours_agrees"] is False
    assert rows[1]["ours_claims"] is False and rows[1]["ours_agrees"] is False


def test_both_ball_track_formats_read_the_same():
    from training.player_tracks.passes import track_frames

    old = {"frames": [0, 4], "ball_xy": [[1.0, 2.0], None], "confidence": [1.0, 0.0]}
    assert track_frames(old) == {"0": {"x": 1.0, "y": 2.0, "measured": True}}
    new = {"frames": {"0": {"x": 1.0, "y": 2.0, "measured": True}}}
    assert track_frames(new) == new["frames"]


def test_short_gaps_are_filled_and_marked_filled():
    from training.player_tracks.passes import mark_owners

    track = {
        "0": {"x": 200.0, "y": 495.0, "measured": True},
        "8": {"x": 400.0, "y": 495.0, "measured": True},
        "40": {"x": 400.0, "y": 495.0, "measured": True},
    }
    marks = {4: ("ball", [300.0, 495.0]), 24: ("ball", [300.0, 495.0])}
    on = {g: [player(1, 300)] for g in marks}
    rows, _ = mark_owners(marks, on, TEAMS, fps=20.0, tracks={"t": track}, fill_s=1.0)
    first, second = rows
    assert first["t_filled"] and first["t_owner"] == 1 and first["t_agrees"]
    # 32 frames between measured positions is 1.6 s: too long to fill.
    assert second["t_filled"] is False and second["t_claims"] is False


def test_keep_names_the_player_in_reach_at_both_ends_without_a_ball():
    from training.player_tracks.passes import mark_owners

    track = {
        "0": {"x": 300.0, "y": 495.0, "measured": True},
        "8": {"x": 310.0, "y": 495.0, "measured": True},
    }
    marks = {4: ("ball", [305.0, 495.0]), 6: ("not_visible", None)}
    on = {g: [player(1, 300), player(3, 600)] for g in (0, 4, 6, 8)}
    rows, _ = mark_owners(
        marks, on, TEAMS, fps=20.0, tracks={"t": track}, fill_s=1.0, fill="keep"
    )
    ball, hidden = rows
    assert ball["t_kept"] and ball["t_claims"] is False and ball["t_agrees"]
    # A kept player is no ball position, so a not-visible mark is no error.
    assert hidden["t_kept"] and hidden["t_agrees"] is True


def test_keep_needs_the_same_player_at_both_ends():
    from training.player_tracks.passes import mark_owners

    track = {
        "0": {"x": 300.0, "y": 495.0, "measured": True},
        "8": {"x": 600.0, "y": 495.0, "measured": True},
    }
    on = {g: [player(1, 300), player(3, 600)] for g in (0, 4, 8)}
    rows, _ = mark_owners(
        {4: ("ball", [305.0, 495.0])},
        on,
        TEAMS,
        fps=20.0,
        tracks={"t": track},
        fill_s=1.0,
        fill="keep",
    )
    assert rows[0]["t_kept"] is False and rows[0]["t_agrees"] is False
