"""Pictures of the marks where the finder had nothing."""

import numpy as np

from training.experiments.hare import mark_sheet as ms


def row(**more):
    return {"game": "a", "where": "briefly outside", "rank": "", "b_state": "none"} | more  # fmt: skip


def test_only_marks_without_a_find_that_the_path_missed():
    rows = [row(), row(game="b"), row(where="on the field"), row(rank="3"), row(b_state="right")]  # fmt: skip
    assert ms.wanted(rows, "a", "b") == [rows[0]]


def test_the_marked_place_is_in_the_middle_even_at_the_edge():
    image = np.zeros((400, 600, 3), np.uint8)
    image[0:3, 9:12] = 255
    view = ms.cut(image, (10, 1), 160, 480)
    assert view.shape == (480, 480, 3) and view[240, 240].min() > 200
    assert view[100, 100].max() == 0
    got = ms.sheet([image] * 5, (10, 1))
    assert got.shape == (960, 1440, 3)
