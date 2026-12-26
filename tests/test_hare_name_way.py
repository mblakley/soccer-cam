"""The candidate is named by 3 ball widths, losses and hours (training/experiments/hare/name_way.py), on made-up places and rows."""

import json

import pytest

from training.experiments.hare import name_way

LOOKS = list(range(0, 1600, 8))
BALL, AWAY = (1000.0, 900.0), (1061.0, 900.0)
STRONG = dict.fromkeys(LOOKS, BALL)
PLAY = [(0, 800), (800, 1600)]


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real file system, in place of the shared stand-in."""


def lost(*spans, strong=STRONG):
    """How many looks each loss has, for a path that is off the ball in ``spans`` = (first look, how many, where)."""
    path: dict = dict(STRONG)
    for first, n, xy in spans:
        for t in LOOKS[first : first + n]:
            path[t] = xy
    path = {t: xy for t, xy in path.items() if xy}
    return [len(r) for r in name_way.losses(path, strong, LOOKS, PLAY)]


def test_a_loss_is_thirteen_looks_without_a_position_or_away_from_the_strong_path():
    assert lost((10, 12, AWAY)) == [] and lost((10, 13, AWAY)) == [13]
    assert lost((10, 13, None)) == [13]
    assert lost((10, 7, AWAY), (17, 6, None)) == [13]  # of both kinds
    assert lost((10, 40, (1060.0, 900.0))) == []  # 60 px are not apart
    assert lost((10, 7, AWAY), (18, 7, AWAY)) == []  # one good look ends it


def test_half_time_ends_a_loss_and_a_look_without_a_strong_place_is_passed_over():
    assert lost((88, 24, AWAY)) == [] and lost((87, 26, AWAY)) == [13, 13]
    strong = {t: xy for t, xy in STRONG.items() if t not in LOOKS[15:20]}
    assert lost((10, 17, AWAY), strong=strong) == []
    assert lost((10, 18, AWAY), strong=strong) == [13]


def rows(*games):
    keys = ("hours", "close", "losses")
    return {f"g{n}": dict(zip(keys, g, strict=True)) for n, g in enumerate(games)}


def test_of_the_ways_that_qualify_the_quickest_is_named():
    ways = {
        "long": rows((5.0, 0.99, 0), (8.0, 0.99, 0)),
        "slow": rows((7.9, 0.95, 0), (6.0, 0.95, 0)),
        "quick": rows((7.0, 0.85, 4), (7.5, 0.90, 4)),
        "better": rows((7.5, 0.86, 4), (7.0, 0.90, 4)),
        "wide": rows((3.0, 0.849, 0), (3.0, 0.99, 0)),
        "loses": rows((3.0, 0.99, 5), (3.0, 0.99, 0)),
    }
    got = name_way.name(ways)
    assert (got["named"], got["step"]) == ("better", 3)
    assert got["order"] == ["better", "quick", "slow"]
    assert got["fails"]["long"] == ["g1: 8.00 h"] and got["fails"]["better"] == []
    assert got["fails"]["wide"] == ["g0: 84.9% within 3 widths"]
    assert got["fails"]["loses"] == ["g0: 5 losses"]


def test_if_none_qualifies_losses_go_before_widths_and_widths_before_hours():
    ways = {
        "long": rows((9.0, 0.84, 0), (5.0, 0.84, 0)),
        "a": rows((5.0, 0.80, 6), (5.0, 0.80, 9)),
        "b": rows((7.0, 0.60, 8), (7.0, 0.70, 8)),
        "c": rows((7.0, 0.61, 8), (7.0, 0.61, 0)),
        "d": rows((6.9, 0.61, 8), (6.0, 0.90, 0)),
    }
    got = name_way.name(ways)
    assert (got["named"], got["step"]) == ("d", 4)
    assert got["order"] == ["d", "c", "b", "a"]
    assert name_way.name({"long": ways["long"]})["named"] is None


def test_hours_are_compared_unrounded():
    ways = {
        "in": rows((7.99, 0.9, 0), (7.96, 0.9, 0)),
        "out": rows((8.0, 0.99, 0), (5.0, 0.99, 0)),
    }
    assert name_way.name(ways)["order"] == ["in"]


def test_a_filled_way_is_never_named_but_said_to_be_second():
    ways = {
        "a": rows((7.0, 0.7, 30), (7.0, 0.7, 30)),
        "a-fill": rows((7.3, 0.7, 20), (7.3, 0.7, 20)),
    }
    got = name_way.name_both(ways)
    assert (got["named"], got["second, with filling"]) == ("a", "a-fill")
    assert got["order"] == ["a"] and "g0: 20 losses" in got["fails with filling"]
    ways["a-fill"] = rows((7.3, 0.7, 31), (7.3, 0.7, 20))
    assert name_way.name_both(ways)["second, with filling"] is None


def test_the_halves_are_counted_over_the_segments(tmp_path):
    doc = {
        "segments": [
            {"seg": "a", "global_offset": 0},
            {"seg": "b", "global_offset": 500},
        ],
        "game_state": [
            {"phase": "first_half", "start": ["a", 10], "end": ["a", 400]},
            {"phase": "halftime", "start": ["a", 400], "end": ["b", 20]},
            {"phase": "second_half", "start": ["b", 20], "end": ["b", 300]},
        ],
    }
    (tmp_path / "game.json").write_text(json.dumps(doc))
    assert name_way.halves(tmp_path / "game.json") == [(10, 400), (520, 800)]


def test_a_finished_game_is_read_printed_and_written(tmp_path, monkeypatch, capsys):
    np = pytest.importorskip("numpy")
    from training.experiments.hare import game_table, scoreboard, two_stage_finds

    work = tmp_path / "ways"
    (work / "rows").mkdir(parents=True)
    (work / "out" / "b").mkdir(parents=True)
    looks = {"frames": {str(t): [] for t in LOOKS}}
    (work / "out" / "b" / "looks.json").write_text(json.dumps(looks))
    outline = {"polygon": [[100, 400], [7300, 400], [7400, 1500], [50, 1500]], "picture": [7680, 2160]}  # fmt: skip
    (work / "setting.json").write_text('{"hare_margin": 200.0}')
    (work / "out" / "b" / "field_polygon.json").write_text(json.dumps(outline))
    (work / "finds").mkdir()
    tiles = "way,looks,tiles_mean,crops\nb,200,45,0\nb-hare1-prev,200,1.2,300\n"
    (work / "finds" / "tiles.csv").write_text(tiles)
    for way in ("b", "b-hare1-prev"):
        (work / "out" / way).mkdir(exist_ok=True)
        receipt = {"looks": 200, "players_every": 4, "choosings": 1}
        (work / "out" / way / "cpu-receipt.json").write_text(json.dumps(receipt))
    (work / "tiles-all.csv").write_text("way,hours_every_8\nb,30.4\nb-hare1-prev,7.4\n")
    (work / "rows" / "outline.json").write_text(json.dumps(outline))
    head = "in_play,ball_x,ball_y,b_x,b_y,b_state,b-hare1-prev_x,b-hare1-prev_y,b-hare1-prev_state\n"  # fmt: skip
    lines = "1,1000,900,1000,900,right,3000,900,wrong\n1,1000,900,1001,900,right,,,\n0,1,1,1,1,right,1,1,right\n"  # fmt: skip
    (work / "rows" / "marks.csv").write_text(head + lines)
    doc = {
        "segments": [{"seg": "a", "global_offset": 0}],
        "game_state": [{"phase": "first_half", "start": ["a", 0], "end": ["a", 1600]}],
    }
    (tmp_path / "game.json").write_text(json.dumps(doc))

    def load(folder):
        path = np.full((1600, 2), BALL)
        if folder.name == "b-hare1-prev":
            path[80:240] = np.nan
        return {"path": path, "source": "g", "fps": 20.0}

    monkeypatch.setattr(game_table, "load", load)
    monkeypatch.setattr(scoreboard, "widths_at", lambda at, *_: np.full(len(at), 20.0))
    monkeypatch.setattr(two_stage_finds, "strong_places", lambda *a: STRONG)
    game = [work, work, tmp_path / "game.json"]
    args = ["--game", "one", *game, "--game", "two", *game, "--out", tmp_path / "n.json"]  # fmt: skip
    name_way.main([str(a) for a in args])
    got = json.loads((tmp_path / "n.json").read_text())
    row = got["games"]["one"]["b-hare1-prev"]
    assert (row["losses"], row["longest loss, looks"], row["longest loss, seconds"]) == (1, 20, 7.6)  # fmt: skip
    assert row["losses begin at second"] == [4.0] and row["within 3 widths"] == 0
    # 20 looks of 8 frames
    assert row["seconds in losses without a position"] == 8.0
    assert row["seconds in losses far off"] == 0.0 and 7.35 < row["hours"] < 7.45
    assert got["games"]["two"]["b"]["within 3 widths"] == 2
    assert (got["name"]["named"], got["name"]["step"]) == ("b-hare1-prev", 4)
    assert "named by step 4: b-hare1-prev; it fails: ['one: 0.0% within" in capsys.readouterr().out  # fmt: skip
    with pytest.raises(SystemExit, match="named twice"):
        name_way.main([str(a) for a in ["--game", "one", *game, "--game", "one", *game]])  # fmt: skip
    (work / "tiles-all.csv").write_text("way,hours_every_8\nb,30.4\nb-hare1-prev,7.9\n")
    with pytest.raises(SystemExit, match="other hours for b-hare1-prev"):
        name_way.main([str(a) for a in args])
