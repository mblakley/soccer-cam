"""Following with two tiles and coming back by signals (training/experiments/hare/follow_first.py), on made-up looks."""

from collections import Counter

import numpy as np
import pytest

from training.experiments.hare import follow_first as ff
from training.experiments.hare.path_score import known_places
from training.experiments.hare.two_stage_finds import Grid

FIELD = np.array([[500, 400], [7200, 400], [7200, 1800], [500, 1800]], np.float32)
SIZE, FPS = (7680, 2160), 20.0


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """This test needs none."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """No files here."""


def made(finds, ball, people=None, n=2000):
    """A game of ``n`` frames, a look every 8, with a ball 20 px wide everywhere."""
    return {
        "name": "g", "n": n, "fps": FPS, "size": SIZE, "play": [(0, n)], "finds": finds,
        "people": people or {}, "looks": list(range(0, n, 8)), "ball": ball,
        "known": known_places(ball, n, FPS), "polygon": FIELD, "grid": Grid((460, 240, 7240, 1860)),
        "diameter": lambda p: 20.0, "states": Counter(),
    }  # fmt: skip


def shoe_game(shoe_score):
    """The ball is followed, then leaves the tiles at frame 400 while something else stays in them until 800."""
    finds, ball = {}, {}
    for t in range(0, 2000, 8):
        away = t >= 400
        xy = [5000.0, 1000.0] if away else [2000.0, 1000.0]
        finds[t] = [[*xy, 0.8, 20.0]]
        if 400 <= t < 800:
            finds[t].append([2010.0 + 3 * (t - 400) / 8, 1000.0, shoe_score, 20.0])
        ball[t] = tuple(xy)
    return made(finds, ball)


def test_a_wrong_thing_without_a_signal_is_never_noticed():
    r = ff.count(shoe_game(0.6), [])
    assert r["stretches on a wrong object"] == 1 and r["noticed in time"] == 0
    assert r["share noticed"] == 0
    # one look at the start, and one when the thing is gone
    assert r["share of looks with a signal"] == pytest.approx(2 / 250, abs=1e-4)
    assert r["seconds to the signal"] == [20.0]


def test_a_signal_at_the_first_wrong_look_brings_the_ball_back_at_once():
    r = ff.count(shoe_game(0.4), ["weak50"])
    assert r["stretches on a wrong object"] == 0


def test_a_signal_two_seconds_later_counts_and_a_later_one_does_not():
    game = shoe_game(0.6)
    for t in range(400, 800, 8):
        game["finds"][t][1][2] = 0.6 if t < 432 else 0.4
    r = ff.count(game, ["weak50"])
    assert (r["noticed in time"], r["share noticed"]) == (1, 1.0)
    game = shoe_game(0.6)
    for t in range(400, 800, 8):
        game["finds"][t][1][2] = 0.6 if t < 480 else 0.4
    assert ff.count(game, ["weak50"])["noticed in time"] == 0


def test_the_two_tiles_are_two_and_hold_the_place_ahead():
    grid = Grid((460, 240, 7240, 1860))
    here = ff.tiles_for(grid, (2000.0, 1000.0), None)
    assert len(here) == 2 and grid.holding(2000.0, 1000.0) <= here
    ahead = ff.tiles_for(grid, (2000.0, 1000.0), (1500.0, 1000.0))
    assert grid.holding(2500.0, 1000.0) <= ahead


def test_what_each_signal_says():
    def says(find, **k):
        given = {"last": (2000.0, 1000.0), "dt": 0.4, "kept": [find], "history": [], "seen": None, "before": None}  # fmt: skip
        return ff.signs(find, *(given | k).values(), FIELD, lambda p: 20.0)

    good = [2010.0, 1000.0, 0.9, 20.0]
    assert says(good) == set()
    assert says([2010.0, 1000.0, 0.4, 20.0]) == {"weak50"}
    assert says([2010.0, 1000.0, 0.9, 40.0]) == {"size"}
    assert says([2000.0 + 17.5 / 0.22 * 20 + 40, 1000.0, 0.9, 20.0]) == {"jump"}
    assert says(good, history=[(2005.0, 1000.0)] * 10) == {"still"}
    assert says([2000.0, 380.0, 0.9, 20.0]) == {"jump", "above"} - {"jump"}
    assert says([2010.0, 1830.0, 0.9, 20.0], last=None) == {"beside"}
    assert says(good, kept=[good, [2200.0, 1000.0, 0.5, 20.0]]) == {"several"}
    far = {"boxes": [[6000, 900, 6050, 1000]], "xy": (2010.0, 1000.0)}
    assert says(good, seen=far) == {"lonely"}


def test_the_same_spot_of_a_player_and_players_who_leave():
    def look(x, spread):
        boxes = [[x + d * spread, 900, x + d * spread + 50, 1000] for d in (0, 2, 4)]
        return {"boxes": boxes, "xy": (x + 25.0, 990.0)}

    def says(before, seen):
        find = [*seen["xy"], 0.9, 20.0]
        return ff.signs(find, seen["xy"], 0.4, [find], [], seen, before, FIELD, lambda p: 20.0)  # fmt: skip

    assert says(look(2000, 60), look(2300, 60)) == {"same-spot"}
    assert "leaving" in says(look(2000, 60), look(2300, 260))


def test_the_plan_ends_on_either_number():
    good = {"hours for 90 minutes": 7.9, "share noticed": 0.95}
    assert ff.verdict({"a": good})["lives"]
    assert not ff.verdict({"a": good, "b": good | {"hours for 90 minutes": 8.1}})[
        "lives"
    ]
    assert not ff.verdict({"a": good, "b": good | {"share noticed": 0.89}})["lives"]
    assert not ff.verdict({"a": good | {"share noticed": None}})["lives"]
    assert ff.hours(0) == pytest.approx(6.375) and ff.hours(0.15) < 8 < ff.hours(0.16)


def test_signals_are_added_until_enough_is_noticed():
    game = shoe_game(0.6)
    for t in range(416, 800, 8):
        game["finds"][t][1][2] = 0.4
    curve = ff.choose(game)
    assert [r.get("added") for r in curve] == [None, "weak50"]
    assert curve[-1]["share noticed"] == 1.0


def test_a_game_can_be_read_with_the_marks_in_play_only(monkeypatch):
    from training.experiments.hare import game_table

    # inside until frame 100, then four seconds and more beyond the line
    places = {t: (1000.0, 900.0 if t < 100 else 300.0) for t in range(0, 300, 20)}
    samples = [{"frame": t, "state": "ball", "source_xy": xy} for t, xy in places.items()]  # fmt: skip
    way = {"samples": samples, "polygon": FIELD, "size": SIZE, "fps": FPS, "path": np.zeros((400, 2))}  # fmt: skip
    monkeypatch.setattr(game_table, "load", lambda folder: way)
    monkeypatch.setattr(ff, "join", lambda rows: ({0: [], 8: []}, {}))
    monkeypatch.setattr(ff.Path, "read_bytes", lambda self: b'{"play": [[0, 400]]}')
    every = ff.read_game("g=dir=table=rows")
    played = ff.read_game("g=dir=table=rows", playing=True)
    assert set(every["ball"]) == set(places)
    assert set(played["ball"]) == {t for t in places if t < 100}
    assert np.isfinite(every["known"][200, 0]) and np.isnan(played["known"][200, 0])
