"""A broken instrument is refused before a path is chosen from it."""

import json

import pytest

from training.experiments.hare import instrument_check as ic

SIZE = (4000, 1000)
OUTLINE = [[0, 900], [4000, 900], [4000, 100], [0, 100]]
FIELD = {"polygon": OUTLINE}


def rows(path, players, looks=range(0, 400, 8), **more):
    """Half a game's rows with ``players`` standing on the field at each look."""
    boxes = [[0.02 + 0.03 * i, 0.4, 0.03 + 0.03 * i, 0.6, 0.9] for i in range(players)]
    looks = list(looks)
    doc = {
        "game": "heat__2026.06.10_vs_X_away",
        "width": SIZE[0],
        "height": SIZE[1],
        "polygon_px": OUTLINE,
        "b_sha256": "b",
        "tiles_per_frame": 60,
        "game_json_sha256": "g",
        "frames": looks,
        "balls": [[[0.5, 0.5, 0.9, 0.01]] for _ in looks],
        "player_boxes": [boxes for _ in looks],
    } | more
    path.write_text(json.dumps(doc))
    return path


@pytest.fixture
def work(tmp_path, mock_file_system, monkeypatch):
    """A whole recorded game with 22 players, and a fixed minute that comes out as before."""
    monkeypatch.setattr(ic, "check_minute", lambda minute: ({"as_before": 1.0}, []))
    monkeypatch.setattr(ic, "MINUTE", tmp_path / "minute.json")
    (tmp_path / "minute.json").write_text("{}")
    game = {
        "game_id": "heat__2026.06.10_vs_X_away",
        "segments": [
            {"seg": "a", "frames": 400, "fps": 20.0, "w": SIZE[0], "h": SIZE[1]}
        ],
    }
    (tmp_path / "game.json").write_text(json.dumps(game))
    (tmp_path / "field.json").write_text(json.dumps(FIELD))
    rows(tmp_path / "rows.json", 22)
    return tmp_path


def run(work, *more, players="rows.json", finds="rows.json"):
    out = work / "check.json"
    out.unlink(missing_ok=True)
    call = ["check", "--game-dir", work, "--field", work / "field.json", "--every", 8]
    call += ["--players", work / players, "--finds", work / finds, "--out", out]
    ic.main([str(v) for v in [*call, "--no-marks", *more]])
    return json.loads(out.read_text())


def test_a_sound_instrument_passes_and_says_what_it_measured(work):
    doc = run(work)
    assert doc["wrong"] == []
    assert doc["players"]["files"][str(work / "rows.json")]["median"] == 22
    assert doc["fps"] == 20
    assert doc["search"] == {"looks": 50, "pictures_a_look": 60, "pictures": 3000}


def test_five_players_a_look_are_refused_and_the_numbers_kept(work):
    rows(work / "few.json", 5)
    with pytest.raises(SystemExit, match="5 players on the field a look"):
        run(work, players="few.json")
    assert len(json.loads((work / "check.json").read_text())["wrong"]) == 1


def test_looks_without_players_are_refused(work):
    rows(work / "half.json", 22, range(0, 200, 8))
    with pytest.raises(SystemExit, match="25 of 50 looks at the ball have no players"):
        run(work, players="half.json")


@pytest.mark.parametrize(
    ("more", "why"),
    [
        ({"game": "heat__2026.06.11_vs_Y_away"}, "another recording"),
        ({"game": None, "input_binding": {"video_sha256": "x"}}, "another recording"),
        ({"width": 7680}, "a picture of 7680 x 1000"),
        ({"polygon_px": [[0, 900], [4000, 900], [4000, 150], [0, 100]]}, "outline"),
        ({"game_json_sha256": "other"}, "different game_json_sha256"),
    ],
)
def test_files_of_something_else_are_refused(work, more, why):
    rows(work / "other.json", 22, **more)
    with pytest.raises(SystemExit, match=why):
        run(work, players="other.json")


def test_a_wrong_speed_or_a_thinner_search_is_refused():
    looks = range(0, 400, 8)
    assert ic.check_speed(20, [20.0, 20.1], looks, 8) == []
    assert ic.check_speed(20, [19.772, 19.999], looks, 8) == []
    assert "segments of 19.5 to 20" in ic.check_speed(20, [19.5, 20], looks, 8)[0]
    assert "2 frames a second" in ic.check_speed(2, [], looks, 8)[0]
    assert "segments of 20 to 30" in ic.check_speed(24, [20.0, 30.0], looks, 8)[0]
    assert "every 8 frames" in ic.check_speed(20, [], range(0, 400, 16), 8)[0]


def test_marks_must_be_there_inside_the_picture_and_as_many_as_said():
    ball = {"state": "ball", "source_xy": [10, 10]}
    gone = {"state": "not_visible", "source_xy": None}
    assert ic.check_marks([ball, gone], SIZE, 1) == ({"ball": 1, "all": 2}, [])
    assert ic.check_marks([gone], SIZE, None)[1] == ["no mark of the ball"]
    assert "not 2" in ic.check_marks([ball], SIZE, 2)[1][0]
    far = {"state": "ball", "source_xy": [5000, 10]}
    assert "outside the picture" in ic.check_marks([ball, far], SIZE, None)[1][0]


def test_a_minute_that_comes_out_differently_is_refused(monkeypatch):
    path = {str(t): [100.0, 100.0] for t in range(0, 800, 8)}
    minute = {"path": path}
    monkeypatch.setattr(ic, "minute_path", lambda _: path | {"0": [101.0, 100.0]})
    assert ic.check_minute(minute) == ({"looks": 100, "as_before": 1.0}, [])
    moved = path | {"0": [150.0, 100.0], "8": [150.0, 100.0]}
    monkeypatch.setattr(ic, "minute_path", lambda _: moved)
    assert "98.0% as before" in ic.check_minute(minute)[1][0]
