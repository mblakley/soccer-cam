"""Did the finder have the ball at a mark? (training/experiments/hare/mark_finds.py)"""

import csv
import json

import pytest

from training.experiments.hare import mark_finds as mf


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """No video tools are used here."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests write to a real temporary folder."""


def mark(t, x, y, state, play=1, brief=0):
    return {"frame": t, "at_s": t / 20, "ball_x": x, "ball_y": y, "side": "near" if y >= 1000 else "far"} | {
        "in_play": play, "outside_brief": brief, "new_state": state}  # fmt: skip


def test_each_mark_gets_its_rank_and_its_place(tmp_path, capsys):
    finds = {0: [[0.5, 0.5, 0.2, 0.01], [0.1, 0.5, 0.9, 0.01]], 4: [[0.1, 0.5, 0.9, 0.01]], 200: []}  # fmt: skip
    doc = {"width": 1000, "height": 2000, "frames": list(finds), "balls": list(finds.values())}  # fmt: skip
    (tmp_path / "b.json").write_text(json.dumps(doc))
    marks = [mark(1, 520, 1010, "wrong"), mark(5, 100, 1000, "right"), mark(200, 400, 300, "none", brief=1),
             mark(201, 400, 300, "wrong", play=0)]  # fmt: skip
    with (tmp_path / "marks.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, marks[0])
        out.writeheader()
        out.writerows(marks)
    game = f"g={tmp_path / 'marks.csv'}={tmp_path / 'b.json'}"
    mf.main(["--game", game, "--every", "4", "--ways", "new", "--of", "new", "--out", str(tmp_path / "out")])  # fmt: skip
    got = json.loads((tmp_path / "out" / "counts.json").read_text())["g"]
    field = got["on the field, near"]
    assert (field["marks"], field["passages"], field["right"]) == (2, 1, {"new": 1})
    assert field["new not right"]["2nd or 3rd"] == 1  # 0.2 behind 0.9
    assert field["new not right"]["middle score of the ball"] == 0.2
    assert field["new right"]["surest"] == 1
    outside = got["briefly outside, far"]["new not right"]
    assert (outside["no find"], outside["without a position"]) == (1, 1)
    assert got["stopped, all"]["marks"] == 1 and "surest" in capsys.readouterr().out


def test_a_mark_without_a_look_is_refused(tmp_path):
    assert mf.seen(mark(100, 1, 1, "right"), {0: []}, 4) is None


def test_passages_are_counted_by_game():
    rows = [{"game": g, "at_s": s} for g, s in (("a", 1), ("a", 5), ("a", 11), ("b", 11))]  # fmt: skip
    assert mf.passages(rows) == 3


def test_a_ball_outside_belongs_to_the_nearest_line():
    near = [[0, 1000], [250, 1100], [500, 1150], [750, 1100], [1000, 1000]]
    far = [[900, 200], [700, 150], [500, 140], [300, 150], [100, 200]]

    def at(x, y, play="1"):
        return mf.zone({"in_play": play, "ball_x": x, "ball_y": y}, near + far)

    assert at(500, 600) == "50 px or more inside" and at(500, 160) == "0 to 50 px inside"  # fmt: skip
    assert at(500, 100) == "outside, far line" and at(500, 1200) == "outside, near line"
    assert at(20, 500) == "outside, left end" and at(990, 500) == "outside, right end"
    assert at(20, 500, "0") == "stopped"
