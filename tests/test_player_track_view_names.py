"""Naming pieces from chosen views: which views, which reads count, who is not a player."""

import numpy as np

from training.player_tracks.view_names import (
    choose_views,
    mostly_off_field,
    name_from_reads,
    standing_at_line,
)

FPS = 20.0
CAMERA = (50.0, -10.0)  # behind the near touchline


def walk(start, velocity, n, step=4):
    frames = np.arange(n) * step
    t = frames / FPS
    world = np.c_[start[0] + velocity[0] * t, start[1] + velocity[1] * t]
    return frames, world


def test_three_agreeing_confident_reads_name_a_piece():
    reads = [("9", 0.95), ("9", 0.92), ("9", 0.97), ("11", 0.5)]
    assert name_from_reads(reads) == "9"


def test_two_agreeing_reads_are_not_enough():
    assert name_from_reads([("9", 0.95), ("9", 0.92)]) is None


def test_unsure_reads_do_not_count():
    assert name_from_reads([("9", 0.95), ("9", 0.92), ("9", 0.85)]) is None


def test_a_strong_rival_blocks_the_name():
    reads = [("9", 0.95)] * 3 + [("7", 0.95)] * 2
    assert name_from_reads(reads) is None
    assert name_from_reads(reads + [("9", 0.95)]) == "9"


def test_a_part_of_the_number_supports_it():
    reads = [("24", 0.95)] * 3 + [("2", 0.95)] * 3
    assert name_from_reads(reads) == "24"


def test_numbers_off_a_known_roster_never_count():
    reads = [("95", 0.99)] * 4 + [("9", 0.95)] * 3
    assert name_from_reads(reads) == "95"
    assert name_from_reads(reads, roster=frozenset({"9", "10"})) == "9"


def test_odd_texts_are_ignored():
    assert (
        name_from_reads([("07", 0.99)] * 3 + [("123", 0.99)] * 3 + [("A", 0.99)] * 3)
        is None
    )


def test_running_away_gives_a_view_every_second():
    frames, world = walk((50, 20), (0, 3), 100)  # 20 s straight away from the camera
    views = choose_views(frames, np.full(100, 120.0), world, CAMERA, FPS)
    # one a second while running away; the every-2-s views fall on the same frames
    assert len(views) == 20 and np.diff(frames[views]).min() >= FPS


def test_other_views_come_every_two_seconds():
    frames, world = walk((50, 50), (0, -2), 100)  # 20 s towards the camera
    views = choose_views(frames, np.full(100, 120.0), world, CAMERA, FPS)
    assert len(views) == 10 and np.diff(frames[views]).min() >= 2 * FPS


def test_small_or_unplaced_players_are_skipped():
    frames, world = walk((50, 20), (0, 3), 100)
    heights = np.full(100, 120.0)
    heights[:50] = 80
    world[60:, :] = np.nan
    views = choose_views(frames, heights, world, CAMERA, FPS)
    assert all(50 <= i < 60 for i in views)


def test_an_adult_standing_at_the_far_touchline_is_not_a_player():
    rng = np.random.default_rng(0)
    world = np.c_[35 + rng.normal(0, 0.8, 400), 59.5 + rng.normal(0, 0.5, 400)]
    assert standing_at_line(world, 120, width=60)
    assert not standing_at_line(world, 40, width=60)  # too short to tell


def test_a_keeper_standing_in_goal_is_a_player():
    rng = np.random.default_rng(0)
    world = np.c_[2 + rng.normal(0, 1, 400), 30 + rng.normal(0, 1, 400)]
    assert not standing_at_line(world, 300, width=60)


def test_a_player_who_moves_about_is_a_player():
    _, world = walk((10, 58), (2, 0), 400)
    assert not standing_at_line(world, 80, width=60)


def test_people_mostly_off_the_field_are_left_out():
    _, outside = walk((50, 64), (0.5, 0), 100)
    _, inside = walk((50, 30), (0.5, 0), 100)
    assert mostly_off_field(outside, 100, 60)
    assert not mostly_off_field(inside, 100, 60)
