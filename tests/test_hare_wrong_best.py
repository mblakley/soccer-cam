"""What is a wrong best find on?"""

import numpy as np

from training.experiments.hare import wrong_best as wb

FIELD = np.array([[100, 400], [7300, 400], [7400, 1500], [50, 1500]], np.float32)
PLAYER = [2000, 800, 2060, 920]


def test_a_find_is_named_by_what_it_lies_on():
    ball = (3000.0, 900.0)
    places = {
        "close by": (3040, 900),
        "head": (2030, 805),
        "body": (2030, 860),
        "feet": (2030, 915),
        "on the outline": (4000, 410),
        "beside the field": (4000, 300),
        "open field": (5000, 900),
    }
    for kind, at in places.items():
        assert wb.lies_on([*at, 0.8], ball, [PLAYER], FIELD) == kind
    assert wb.lies_on([5000, 900, 0.8], ball, None, FIELD) == "no players"


def test_marks_out_of_play_stay_out_and_finds_close_together_are_one():
    finds = [[2030, 805, 0.8], [2035, 810, 0.7], [3000, 900, 0.6], [3050, 980, 0.2]]
    rows = [{"t": t, "xy": [3000, 900], "hare": finds} for t in (10, 20, 31)]
    got = wb.judge(rows, {10: True, 20: False, 31: True}, {8: [PLAYER], 20: []}, FIELD, 1000.0, {8: [[2032, 806, 0.3]]}, lambda at: 20.0)  # fmt: skip
    assert [r["best"] for r in got] == ["head", "no players"]
    assert [r["real"] for r in got] == [True, False] and got[0]["many real"] == {"head": 1}  # fmt: skip
    assert got[0]["best in one window"] == "the ball" and got[0]["many"] == {"head": 1}
    far = wb.table(got)["far"]
    assert far["marks in play"] == 2 and far["median score of a wrong best find"] == 0.8
    assert far["finds of 0.3 or more off the ball, for each mark"]["head"] == 0.5
