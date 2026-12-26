"""The crops at marks outside the outline: which marks are drawn from, and which part of the outline each is beyond."""

import numpy as np

from training.experiments.hare.outside_sheet import chosen, draw, outside_by, part

POLYGON = np.asarray([(100, 100), (900, 100), (900, 500), (100, 500)], np.float32)


def _mark(frame, x, y, in_play="1"):
    return {"frame": str(frame), "ball_x": str(x), "ball_y": str(y), "in_play": in_play}


def test_distance_is_positive_outside_only():
    assert outside_by(POLYGON, (500, 60)) == 40
    assert outside_by(POLYGON, (500, 300)) < 0


def test_part_names_the_nearest_edge():
    assert part(POLYGON, np.float32((500, 60))) == "far line"
    assert part(POLYGON, np.float32((500, 540))) == "near line"
    assert part(POLYGON, np.float32((940, 300))) == "end"


def test_only_marks_in_play_well_outside_are_drawn_and_the_seed_fixes_them():
    rows = [_mark(i, 100 + i, 60) for i in range(50)]
    rows += [_mark(900, 500, 80), _mark(901, 500, 300), _mark(902, 500, 60, "0")]
    got, pool = chosen(rows, POLYGON, 25, 20, 7)
    assert pool == 50 and len(got) == 20
    assert got == chosen(rows, POLYGON, 25, 20, 7)[0]
    assert [int(r["frame"]) for r in got] == sorted(int(r["frame"]) for r in got)


def test_a_crop_has_the_asked_size_and_shows_the_mark_in_the_middle():
    crop = draw(np.zeros((600, 1000, 3), np.uint8), POLYGON, (500, 40), 512)
    assert crop.shape == (512, 512, 3)
    assert crop[256, 256 + 18].tolist() == [0, 0, 255]
