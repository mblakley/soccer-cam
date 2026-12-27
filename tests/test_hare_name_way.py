"""The candidate is named by the ball in the picture and hours (training/experiments/hare/name_way.py), on made-up places and rows."""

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
    keys = ("hours", "in the picture", "close", "losses")
    return {f"g{n}": dict(zip(keys, g, strict=True)) | {"marks": m} for n, (m, g) in enumerate(zip((280, 504), games, strict=True))}  # fmt: skip


def test_ninety_five_percent_is_a_count():
    assert (name_way.needed(280), name_way.needed(504)) == (266, 479)


def test_of_the_ways_with_the_ball_in_the_picture_the_quickest_is_named():
    ways = {
        "long": rows((5.0, 280, 0.99, 0), (8.0, 504, 0.99, 0)),
        "slow": rows((7.9, 280, 0.99, 0), (6.0, 504, 0.99, 0)),
        "quick": rows((7.0, 266, 0.60, 40), (6.5, 479, 0.70, 40)),
        "level": rows((6.5, 266, 0.61, 40), (7.05, 479, 0.70, 40)),
        "not level": rows((7.06, 280, 0.99, 0), (7.0, 504, 0.99, 0)),
        "one short": rows((3.0, 280, 0.99, 0), (3.0, 478, 0.99, 0)),
    }
    got = name_way.name(ways)
    assert (got["named"], got["step"]) == ("level", 3)
    assert got["order"] == ["level", "quick", "not level", "slow"]
    assert got["fails"]["long"] == ["g1: 8.00 h"] and got["fails"]["level"] == []
    assert got["fails"]["one short"] == ["g1: 478 of 504 in the picture, 479 needed"]


def test_if_none_qualifies_the_picture_goes_before_hours():
    ways = {
        "long": rows((9.0, 265, 0.9, 0), (5.0, 504, 0.9, 0)),
        "a": rows((5.0, 264, 0.1, 9), (5.0, 460, 0.1, 9)),
        "b": rows((7.0, 262, 0.1, 9), (7.0, 504, 0.1, 9)),
        "c": rows((6.9, 262, 0.1, 9), (6.0, 504, 0.1, 9)),
    }
    got = name_way.name(ways)
    assert (got["named"], got["step"], got["order"]) == ("c", 4, ["c", "b", "a"])
    assert name_way.name({"long": ways["long"]})["named"] is None


def test_the_rule_before_goes_by_widths_and_losses():
    ways = {
        "close": rows((7.99, 200, 0.85, 4), (7.5, 400, 0.90, 4)),
        "wide": rows((3.0, 280, 0.849, 0), (3.0, 504, 0.99, 0)),
    }
    assert name_way.name_by_widths(ways)["named"] == "close"
    del ways["close"]
    ways["loses"] = rows((3.0, 280, 0.99, 5), (3.0, 504, 0.99, 0))
    got = name_way.name_by_widths(ways)
    assert (got["named"], got["step"]) == ("wide", 4)


def test_a_late_way_is_never_named_but_said_to_be_second():
    named, filled = "b-hare1s-prev-keepc", "b-hare1s-prev-keepc-2nd-fill"
    ways = {
        named: rows((7.0, 266, 0.7, 30), (7.0, 479, 0.7, 30)),
        filled: rows((5.3, 266, 0.7, 20), (5.3, 479, 0.7, 20)),
    }
    got = name_way.name_all(ways)
    assert (got["named"], got["second"]) == (named, filled)
    assert got["order"] == [named] and got["order with the late ones"] == [filled, named]  # fmt: skip
    ways[filled] = rows((5.3, 265, 0.7, 20), (5.3, 479, 0.7, 20))
    got = name_way.name_all(ways)
    assert got["second"] is None and "265 of 280" in got["fails"][filled][0]
    late = ["b-hare2s-prev-keepc-4th", "b-hare1s-prev-keepc-2nd", "b-hare2s-prev-keepc-2nd-lost", "b-hare1s-prev-fill", "b-hare-mix0-2nd", "b-hare1s-prev-keepc-noplayers"]  # fmt: skip
    assert all(map(name_way.late, late))
    assert not any(map(name_way.late, [named, "b-hare2s-prev-2nd", "b-hare3s-prev-keepc-2nd", "b-hare-mix0"]))  # fmt: skip


def test_ways_not_told_apart_have_zero_in_the_interval_on_every_game():
    def marks(**out):
        """100 marks a minute apart; ``out``: at how many the ball is out of the picture."""
        return [{"at_s": str(60 * n)} | {f"{w}_in_picture": str(int(n >= k)) for w, k in out.items()} for n in range(100)]  # fmt: skip

    both = {"one": marks(a=4, b=5, c=30, d=4, e=4), "two": marks(a=4, b=4, c=4, d=4, e=4)}  # fmt: skip
    ways = {w: rows((h, 0, 0, 0), (h, 0, 0, 0)) for w, h in (("a", 7.0), ("b", 6.0), ("c", 3.0), ("d", 5.0), ("e", 8.0))}  # fmt: skip
    got = name_way.not_told_apart("a", ways, both)
    assert list(got) == ["d", "b"] and got["b"]["one"][0] == -1


def test_the_edge_of_the_view_says_the_same_as_the_whole_picture():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from training.cli.cohort_measure import RenderedView

    view = RenderedView([[300, 700], [2500, 420], [5200, 420], [7400, 700], [6900, 1700], [900, 1700]], 7680, 2160)  # fmt: skip
    rng = np.random.default_rng(1)
    camera, places = {}, {}
    for t in range(60):
        x, y, hfov = rng.uniform(800, 6900), rng.uniform(500, 1500), rng.uniform(25, 60)
        camera[t] = [x, y, hfov]
        places[t] = (x + rng.uniform(-1200, 1200), y + rng.uniform(-500, 500))
    whole = {t: view.contains(tuple(camera[t]), xy)[0] for t, xy in places.items()}
    assert name_way.shown(view, camera, places) == whole
    assert 10 < sum(whole.values()) < 50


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
    head = "frame,at_s,in_play,ball_x,ball_y,b_x,b_y,b_state,b_in_picture,b-hare1-prev_x,b-hare1-prev_y,b-hare1-prev_state,b-hare1-prev_in_picture\n"  # fmt: skip
    lines = "88,4.4,1,1000,900,1000,900,right,1,3000,900,wrong,0\n208,10.4,1,1000,900,1001,900,right,1,,,,0\n300,15,0,1,1,1,1,right,1,1,1,right,1\n"  # fmt: skip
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
        camera = "off" if folder.name == "b-hare1-prev" else "on"
        return {"path": path, "source": "g", "fps": 20.0, "camera": camera, "polygon": [], "size": (7680, 2160)}  # fmt: skip

    def shown(view, camera, places):
        return {t: not (camera == "off" and 80 <= t < 400) for t in places}

    monkeypatch.setattr(game_table, "load", load)
    monkeypatch.setattr(name_way, "shown", shown)
    monkeypatch.setattr("training.cli.cohort_measure.RenderedView", lambda *a: None)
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
    # both marks are out of the picture, 6 s apart, and the strong place for 40 looks of 8 frames
    assert row["in the picture"] == 0 and row["marks in a row out of the picture"] == 2
    assert row["marks in a row out of the picture, seconds"] == 6.0
    assert row["seconds the strong place is out of view"] == 16.0
    assert row["longest the strong place is out of view, seconds"] == 15.6
    assert got["games"]["two"]["b"]["within 3 widths"] == 2
    assert (got["name"]["named"], got["name"]["step"]) == ("b-hare1-prev", 4)
    assert got["name"]["by the rule of 3 widths"] == "b-hare1-prev"
    assert got["name"]["challenger"] is None
    said = capsys.readouterr().out
    assert "provisional name, by step 4: b-hare1-prev; it fails: ['one: 0 of 2 in the picture, 2 needed'" in said  # fmt: skip
    # marks that the tables and the edge of the view put on other sides
    monkeypatch.setattr(name_way, "shown", lambda view, camera, places: dict.fromkeys(places, True))  # fmt: skip
    with pytest.raises(SystemExit, match="b-hare1-prev has 2 marks on the other side"):
        name_way.main([str(a) for a in args])
    monkeypatch.setattr(name_way, "shown", shown)
    (work / "tiles-all.csv").write_text("way,hours_every_8\nb,30.4\nb-hare1-prev,7.9\n")
    with pytest.raises(SystemExit, match="other hours for b-hare1-prev"):
        name_way.main([str(a) for a in args])


def test_a_second_count_of_a_game_adds_its_ways_and_must_agree(monkeypatch, capsys):
    row = {
        "hours": 5.0, "in the picture": 1, "marks": 1, "close": 1.0, "losses": 0, "within 3 widths": 1, "longest loss, seconds": 0.0,
        "seconds in losses without a position": 0.0, "seconds in losses far off": 0.0, "marks in a row out of the picture": 0,
        "marks in a row out of the picture, seconds": 0.0, "seconds the strong place is out of view": 0.0,
        "longest the strong place is out of view, seconds": 0.0,
    }  # fmt: skip
    counts = {
        "first": {"b": row, "a": row},
        "more": {"b": row, "a-fill": row | {"hours": 4.0}},
        "other": {"b": row | {"hours": 6.0}},
    }

    def read(work, part, game_json):
        rows = counts[work.name]
        return rows, [{"frame": "8", "at_s": "1"} | {f"{w}_in_picture": "1" for w in rows}]  # fmt: skip

    monkeypatch.setattr(name_way, "read", read)

    def names(*counts):
        name_way.main([v for g, c in counts for v in ("--game", g, c, c, "game.json")])
        return capsys.readouterr().out

    said = names(("one", "first"), ("one", "more"), ("two", "first"), ("two", "more"))
    assert "provisional name, by step 3: b;" in said
    assert "the first is the challenger: {'a':" in said
    assert "second, of the late ways: a-fill" in said
    assert "names nothing" in names(("one", "first"), ("one", "more"))
    with pytest.raises(SystemExit, match="two counts of one differ in b"):
        names(("one", "first"), ("one", "other"))
