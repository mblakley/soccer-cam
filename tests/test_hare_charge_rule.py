"""The rule for dropping the charge far from the players: every point can fail it, and one-sided passages count."""

import copy

import numpy as np
import pytest

from training.experiments.hare import charge_rule as cr

FPS = 20.0
FIELD = [[0, 1100], [7680, 1100], [7680, 300], [0, 300]]


def path(*parts):
    """A path of ``(seconds, y)`` parts, looked at every 4 frames; ``None`` is no position."""
    y = np.concatenate(
        [np.full(round(s * FPS), np.nan if v is None else v) for s, v in parts]
    )
    x = np.where(np.isnan(y), np.nan, 3000.0)
    return {
        "fps": FPS,
        "polygon": FIELD,
        "frames": list(range(0, len(y), 4)),
        "path": np.column_stack([x, y]),
    }


def test_only_a_passage_beside_the_field_alone_counts():
    on, off = path((60, 700)), path((10, 700), (20, 200), (30, 700))
    assert cr.beside_alone(on, off) == []
    (only,) = cr.beside_alone(off, on)
    assert only["at_s"] == 10 and 19 < only["seconds"] <= 20
    # both beside it: nobody is alone
    assert cr.beside_alone(off, path((60, 200))) == []
    # 8 s alone, then together, then 8 s alone: neither is long enough
    split = path((18, 700), (4, 200), (38, 700))
    assert cr.beside_alone(off, split) == []
    # where the other has no position the passage goes on
    hole = path((18, 700), (4, None), (38, 700))
    assert len(cr.beside_alone(off, hole)) == 1


def column(right=80, near=30, far=50, seen=90, wrong=0.05, long=1, elsewhere=2):
    part = {
        "marks": {"rough": right, "in_picture": seen},
        "near": {"rough": near, "marks": 40},
        "far": {"rough": far, "marks": 100},
        "time": {"wrong": wrong},
        "losses": {"longer_than": {"5": long}},
    }
    held = [{"elsewhere": True}] * elsewhere + [{"elsewhere": False}]
    return {
        "play_only": part,
        "marks": {"rough": right + 5},
        "beside_the_field": {"passages": held},
    }


GAIN = {"play_only": {"interval": [-2.0, 6.0], "marks": 140}}
NONE: tuple = ([], [])


def failed(base, way, gain=GAIN, alone=NONE, tie=False):
    points = cr.judge(base, way, gain, alone, tie)
    return [k for k, p in points.items() if not p["holds"]]


def test_better_everywhere_wins_and_a_tie_only_on_a_proof_game():
    better = column(right=84, near=34)
    assert failed(column(), better) == []
    assert failed(column(), column()) == ["right in play"]
    assert failed(column(), column(), tie=True) == []
    low = copy.deepcopy(GAIN)
    low["play_only"]["interval"][0] = -3.0
    assert failed(column(), column(), low, tie=True) == ["lower end of the interval"]


@pytest.mark.parametrize(
    ("change", "point"),
    [
        ({"near": 29}, "near, in play"),
        ({"far": 48}, "far, in play"),
        ({"seen": 89}, "in the picture, in play"),
        ({"wrong": 0.051}, "time on a wrong object, in play"),
        ({"long": 2}, "lost for over 5 s, in play"),
        ({"elsewhere": 3}, "beside the field, the ball elsewhere"),
    ],
)
def test_each_point_can_fail_it(change, point):
    assert failed(column(), column(right=84, **change)) == [point]


def test_far_may_lose_one_in_a_hundred():
    assert failed(column(), column(right=84, far=49)) == []


def test_four_more_passages_or_over_sixty_seconds_more_fail_it():
    better = column(right=84)
    name = "alone beside the field, passages and seconds"
    one, long = {"at_s": 0, "seconds": 14.0}, {"at_s": 0, "seconds": 61.0}
    assert failed(column(), better, alone=([], [one] * 3)) == []
    assert failed(column(), better, alone=([], [long])) == [name]
    assert failed(column(), better, alone=([], [one] * 4)) == [name]
    assert failed(column(), better, alone=([one], [one] * 4)) == []


def test_the_charge_is_in_force_only_with_twelve_players():
    feet = [[300 * i, 500, 300 * i + 40, 600] for i in range(1, 15)]
    people = {t: feet if t < 80 else feet[:5] for t in range(100)}
    got = cr.in_force(people, FIELD, (7680, 2160), (70, 90))
    assert got == {"all": pytest.approx(0.8), "stretch": pytest.approx(0.5)}


def test_nothing_but_the_charge_may_differ():
    old = {"every": 4, "players_every": None, "framing": "wide45", "crowd": "degrees"}
    base = {"source": "a", "settings": old}
    new = {"source": "a", "settings": old | {"players_every": 1, "crowd": "off"}}
    assert cr.only_the_charge_differs(base, new)
    for change in ({"every": 8}, {"players_every": 8}, {"framing": "middle22"}):
        other = new | {"settings": new["settings"] | change}
        assert not cr.only_the_charge_differs(base, other)
    assert not cr.only_the_charge_differs(base, new | {"source": "b"})


def test_one_more_gap_is_allowed_and_two_are_not():
    def gap(n):
        return {"without_a_position": {"longer_than": {"5": n}}}

    assert cr.gaps(gap(4), gap(5))["holds"] and cr.gaps(gap(4), gap(2))["holds"]
    assert not cr.gaps(gap(4), gap(6))["holds"]
