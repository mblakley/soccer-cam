"""Telling spectators at the edge from players, with made-up movement."""

import numpy as np

from training.player_tracks.bystanders import bystanding

FPS, LENGTH, WIDTH = 20.0, 80.0, 58.0


def check(places):
    frames = np.arange(len(places)) * 4  # five samples a second
    return bystanding(frames, np.array(places, float), FPS, LENGTH, WIDTH)


def stand(x, y, seconds):
    sway = np.sin(np.arange(int(seconds * 5)))
    return [(x + 0.5 * s, y) for s in sway]


def run(start, end, seconds):
    return list(np.linspace(start, end, int(seconds * 5)))


def test_a_spectator_just_inside_the_far_line_is_dropped():
    assert check(stand(76, 54, 60)).all()


def test_a_spectator_behind_the_far_corner_is_dropped():
    assert check(stand(79.5, 51, 30)).all()


def test_a_corner_flag_outside_the_field_is_dropped():
    assert check(stand(-9, 71, 30)).all()


def test_someone_walking_about_behind_the_goal_is_dropped():
    assert check(run((83, 5), (83, 30), 20)).all()


def test_a_winger_running_along_the_line_is_kept():
    assert not check(run((10, 56), (70, 56), 15)).any()


def test_a_defender_standing_in_the_middle_is_kept():
    assert not check(stand(30, 29, 60)).any()


def test_a_player_waiting_briefly_at_the_corner_is_kept():
    track = run((50, 40), (78, 56), 8) + stand(78, 56, 5) + run((78, 56), (60, 30), 8)
    assert not check(track).any()


def test_only_the_spectator_part_of_a_mixed_track_is_dropped():
    playing = run((10, 20), (70, 20), 20) + run((70, 20), (76, 54), 8)
    mask = check(playing + stand(76, 54, 20))
    assert not mask[: 20 * 5].any() and mask[-15 * 5 :].all()


def test_a_player_waiting_on_the_near_touchline_is_kept():
    assert not check(stand(50, 1, 30)).any()


def test_a_defender_standing_on_the_goal_line_is_kept():
    assert not check(stand(78, 24, 20)).any()
