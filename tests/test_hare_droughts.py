"""How long the watch goes on asking for the whole field, and whether the hare's own finds would have done."""

import pytest

from training.experiments.hare import droughts

GRID = [(x, y) for y in range(128, 2000, 192) for x in range(128, 7600, 192)]
HALVES = [(0, 800), (1000, 1800)]


def ball(x, score=0.9):
    return [[float(x), 900.0, score]]


def test_a_drought_is_a_run_of_asks_whatever_was_answered():
    b = {0: [], 16: ball(500, 0.5), 56: ball(500), 97: [], 400: ball(1, 0.39), 1000: [], 1041: ball(1, 0.4)}  # fmt: skip
    got = droughts.split(b.keys(), b, HALVES, 20.0)
    assert [(d["kind"], d["asks"], d["answered"]) for d in got] == [
        ("start of a half", [0, 16, 56], True),  # 40 frames are 2 s, no gap over it
        ("after a give-up", [97], False),
        ("after a give-up", [400], False),  # 0.39 answers nothing
        ("start of a half", [1000], False),
        ("after a give-up", [1041], True),
    ]
    assert droughts.split([40], b, HALVES, 20.0)[0]["kind"] == "start of a half"
    assert droughts.split([41], b, HALVES, 20.0)[0]["kind"] == "after a give-up"


def test_weak_answers_do_not_cut_a_long_drought_into_many():
    """Every ask brings a find of 0.5, and 0.8 s later the watch asks again: 40 s."""
    asks = range(0, 816, 16)
    b = {t: ball(500, 0.5) for t in asks}
    now = droughts.split(asks, b, [(0, 1000)], 20.0)
    assert len(now) == 1 and len(now[0]["asks"]) == 51
    assert len(droughts.split(asks, b, [(0, 1000)], 20.0, first_written=True)) == 51


def told(b, t, end, hare):
    return droughts.confirmed(t, hare[t][0], end, hare, b, GRID, 20.0, lambda p: 20.0)


def test_the_hare_knew_the_ball_if_it_is_where_the_drought_ends():
    looks = range(0, 400, 8)
    hare = {t: ball(1000 + 4 * t) for t in looks}
    b = {t: ball(1000 + 4 * t) if t == 240 else [] for t in looks}
    for t in (0, 200, 240):  # however long before
        assert told(b, t, 240, hare)
    # the best of the answers counts, and 3 ball widths are 60 px
    for away, near in ((60, True), (61, False)):
        assert told({240: ball(1960 + away) + ball(1960, 0.5)}, 0, 240, hare) == near
    # a candidate that was lost on the way is not where the ball is, though the hare sees it again
    gone = {t: [] if 40 <= t < 200 else rows for t, rows in hare.items()}
    assert not told(b, 0, 240, gone) and told(b, 200, 240, gone)


def test_the_counts_of_a_game():
    looks = range(0, 800, 8)
    b = {t: ball(1000 + t) if t in (240, 600) else [] for t in looks}
    b |= {t + 4: [] for t in looks}  # a second finder that looked at every 4th frame
    # the hare has the ball from 208 on, and something else before
    hare = {t: ball(1000 + t) if t >= 208 else ball(6000) for t in looks}
    asks = [*range(0, 248, 8), 600, 792]
    got = droughts.count(asks, b, hare, [(0, 800)], 20.0, GRID, lambda p: 20.0, 9.9, 1.2)  # fmt: skip
    assert got["looks in the halves"] == 100
    assert got["asks"] == {"start of a half": 1, "after a give-up": 2, "repeated": 30, "all": 33}  # fmt: skip
    assert got["asks for 1,000 looks"]["all"] == 330.0
    assert got["laptop hours for 90 minutes"]["all"] == pytest.approx(13_500 * 0.33 * 9.9 / 3600, abs=0.01)  # fmt: skip
    long = got["droughts"]
    assert (long["all"], long["with more than one ask"], long["never answered"]) == (3, 1, 1)  # fmt: skip
    assert (long["longest seconds"], long["longer than 10 s"]) == (12.0, 1)
    assert long["share of all asks in those longer than 10 s"] == round(31 / 33, 3)
    first = got["the hare at the first ask of a drought"]
    assert (first["droughts judged"], first["not judged"]) == (2, 1)
    assert first["the hare has a find of that score"] == 2
    assert first["its best one is confirmed"] == 1  # the one at 600
    assert first["asks in the droughts its best one would have ended"] == 1
    assert first["laptop seconds of these asks"] == 10
    again = got["the hare at the repeated asks"]
    assert again["repeated asks judged"] == again["the hare has a find of that score"] == 30  # fmt: skip
    assert again["its best one is confirmed"] == again["any of them is confirmed"] == 5
    assert got["as first written"]["asks"]["all"] == 33


def test_ten_seconds_are_not_longer_than_ten():
    for last, n in ((200, 0), (208, 1)):
        d = droughts.split(range(0, last + 8, 8), {}, [(0, 800)], 20.0)
        assert droughts.lengths(d, 20.0)["longer than 10 s"] == n


def test_a_find_that_is_not_the_best_is_told_apart():
    looks = range(0, 80, 8)
    hare = {t: ball(6000, 0.95) + ball(1000) for t in looks}
    b = {t: ball(1000) if t == 40 else [] for t in looks}
    got = droughts.count(range(0, 48, 8), b, hare, [(0, 80)], 20.0, GRID, lambda p: 20.0, 9.9, 1.2)  # fmt: skip
    first = got["the hare at the first ask of a drought"]
    assert (first["its best one is confirmed"], first["any of them is confirmed"]) == (0, 1)  # fmt: skip


def test_the_asks_of_a_checked_candidate_go_by_cause():
    b = {t: ball(1000, 0.3) if t < 400 else ball(1000, 0.1) for t in range(0, 800, 4)}
    asked = {0: "no candidate", 160: "doubt", 900: "doubt"}
    asked |= dict.fromkeys(range(480, 800, 8), "no candidate")
    got = droughts.by_cause(asked, b, [(0, 800)], 20.0, 0.2, 7.2)
    assert got["looks in the halves"] == 100
    assert got["of them without a find of 0.2 on the whole field"] == 50
    assert got["asks"]["doubt"]["asks"] == 1 and got["asks"]["doubt"]["nothing to find"] == 0  # fmt: skip
    every = got["asks"]["all"]
    assert (every["asks"], every["nothing to find"]) == (42, 40)
    assert every["laptop hours for 90 minutes"] == pytest.approx(13_500 * 0.42 * 7.2 / 3600, abs=0.01)  # fmt: skip
    long = got["droughts"]
    assert (long["all"], long["longer than 10 s"], long["never answered"]) == (3, 1, 1)
