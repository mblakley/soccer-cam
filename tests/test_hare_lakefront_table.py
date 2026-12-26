"""The paired interval of two ways (training/experiments/hare/lakefront_table.py), on made-up marks."""

import numpy as np
import pytest

from training.experiments.hare.lakefront_table import pair


def rows(states):
    return [{"a_state": a, "b_state": b} for a, b in states]


def test_every_draw_is_divided_by_its_own_marks():
    # a passage of 98 marks without a difference and one of 2 marks, both won
    marks = rows([("right", "right")] * 98 + [("wrong", "right")] * 2)
    got = pair(marks, "a", "b", np.array([0] * 98 + [1] * 2))
    assert got["net"] == 2 and got["marks"] == 100
    # drawn twice the short passage is all marks won, not 4 of 100
    assert got["interval"] == (0.0, 100.0)


def test_passages_of_one_size_give_the_plain_net_count():
    marks = rows([("wrong", "right")] * 5 + [("right", "wrong")] * 5)
    got = pair(marks, "a", "b", np.arange(10) // 5)
    assert got["net"] == 0 and got["interval"] == pytest.approx((-10.0, 10.0))
