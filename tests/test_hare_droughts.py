"""How long the watch goes on asking for the whole field, and whether the hare's own finds would have done."""

from training.experiments.hare import droughts

GRID = [(x, y) for y in range(128, 2000, 192) for x in range(128, 7600, 192)]
HALVES = [(0, 800), (1000, 1800)]


def ball(x, score=0.9):
    return [[float(x), 900.0, score]]


def test_a_drought_lasts_until_a_sure_find_comes_back():
    b = {0: [], 8: ball(500, 0.3), 16: ball(500), 400: [], 408: ball(700), 1000: [], 1100: ball(500)}  # fmt: skip
    got = droughts.split(b.keys(), b, HALVES, 20.0)
    assert [(d["kind"], d["asks"], d["answered"]) for d in got] == [
        ("start of a half", [0, 8, 16], True),
        ("after a give-up", [400, 408], True),
        ("start of a half", [1000], False),
        ("after a give-up", [1100], True),  # more than a second later
    ]
    late = droughts.split([600], b, HALVES, 20.0)
    assert late[0]["kind"] == "after a give-up"  # the first ask, but not at the start


def test_the_hare_knew_the_ball_if_the_second_finder_sees_it_where_the_hare_followed():
    looks = range(0, 80, 8)
    hare = {t: ball(1000 + 4 * t) for t in looks}
    late = {t: ball(1000 + 4 * t) if t >= 32 else [] for t in looks}
    elsewhere = {t: ball(5000) for t in looks}

    def told(b, find):
        return droughts.confirmed(0, find, hare, b, GRID, 20.0, lambda p: 20.0)

    assert told(late, hare[0][0])  # 1.6 s later
    assert not told(elsewhere, hare[0][0])
    assert not told({t: rows if t >= 48 else [] for t, rows in late.items()}, hare[0][0])  # fmt: skip


def test_the_counts_of_a_game():
    looks = range(0, 800, 8)
    b = {t: ball(1000 + t) if t >= 240 else [] for t in looks}
    # the hare has the ball from 208 on, and something else before
    hare = {t: ball(1000 + t) if t >= 208 else ball(6000) for t in looks}
    asks = list(range(0, 248, 8))
    got = droughts.count(asks, b, hare, [(0, 800)], 20.0, GRID, lambda p: 20.0, 9.9)
    assert got["asks"] == {"start of a half": 1, "after a give-up": 0, "repeated": 30, "all": 31}  # fmt: skip
    assert got["asks for 1,000 looks"]["all"] == 310.0
    assert got["droughts"]["longest seconds"] == 12.0
    assert got["droughts"]["share of all asks in those longer than 10 s"] == 1.0
    knew = got["repeated asks and the hare"]
    assert knew["the hare has a find of that score"] == 30
    assert knew["its best one is confirmed"] == 5  # 208 to 240
    assert knew["any of them is confirmed"] == 5
