"""A position between two looks from saved finds of that frame (training/experiments/hare/between_looks.py), on made-up marks."""

import csv
import json

import pytest

from training.experiments.hare import between_looks as bl

OUTLINE = [[200, 1200], [2500, 1400], [3700, 1400], [5400, 1350], [7400, 1200],
           [5800, 450], [4400, 350], [3700, 300], [3200, 330], [2300, 420]]  # fmt: skip
BALL = (3700.0, 900.0)


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """No video tools are used here."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests write to a real temporary folder."""


def test_the_surest_find_inside_the_square_is_taken():
    finds = [[100, 100, 0.5], [220, 100, 0.6], [100, 231, 0.9], [90, 90, 0.29]]
    assert bl.snap((100, 100), finds, 128, 0.3) == (220, 100)
    assert bl.snap((400, 100), finds, 128, 0.3) is None
    assert bl.snap((80, 80), finds[3:], 128, 0.3) is None


def test_looks_and_missing_positions_stay_and_unsaved_frames_are_counted():
    places = {8: (0.0, 0.0), 12: (0.0, 0.0), 13: (0.0, 0.0), 20: None}
    finds = {t: [[50, 0, 0.8]] for t in (8, 12, 20)}
    got, taken, unseen = bl.moved(places, "+tile", {}, finds)
    assert got == {8: (0.0, 0.0), 12: (50, 0), 13: (0.0, 0.0), 20: None}
    assert taken == {12} and unseen == {13}
    assert [bl.group(t) for t in (8, 12, 13)] == list(bl.GROUPS[:3])


def test_hours_are_one_crop_a_frame_or_one_tile_a_look():
    assert bl.hours("+tile", True) == pytest.approx(3.75 * (0.165 + 0.0126))
    assert bl.hours("+window", True) == pytest.approx(3.75 * (7 / 281 + 5 * 0.0126))
    assert bl.hours("+window", False) - bl.hours("+window", True) == pytest.approx(3.75 * 2 * 0.0126)  # fmt: skip


def test_a_path_that_lags_between_looks_is_brought_to_the_ball(tmp_path, capsys):
    frames = [8, 12, 13, 1600, 1604]
    at = {8: BALL, 12: (3600.0, 900.0), 13: (3600.0, 900.0), 1600: BALL, 1604: BALL}
    with (tmp_path / "marks.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("frame at_s side in_play ball_x ball_y b_state b_x b_y".split())
        for t in frames:
            w.writerow([t, t / 20, "far", 1, *BALL, "right", *at[t]])
        w.writerow([20, 1, "far", 0, *BALL, "none", "", ""])  # not in play
    (tmp_path / "outline.json").write_text(json.dumps({"polygon": OUTLINE, "picture": [7680, 2160]}))  # fmt: skip
    # at the last mark a surer find lies 120 px away from the ball
    other = [3820.0, 900.0, 0.9]
    rows = [{"t": t, "hare": [[*BALL, 0.6], *([other] if t == 1604 else [])]} for t in frames]  # fmt: skip
    (tmp_path / "hare.json").write_text(json.dumps({"rows": rows}))
    b = {"frames": {str(t): [[*BALL, 0.5]] for t in (8, 12, 1600, 1604)}}
    (tmp_path / "b.json").write_text(json.dumps(b))
    args = ["--hare", str(tmp_path / "hare.json"), "--b", str(tmp_path / "b.json")]
    bl.main(["--rows", f"b={tmp_path}", *args, "--out", str(tmp_path / "out.json")])
    ways = json.loads((tmp_path / "out.json").read_text())["ways"]["b"]
    n = {form: d["groups"]["all marks"]["within 3 widths"] for form, d in ways.items()}
    assert n == {"as it is": 3, "+window": 4, "+tile": 4}
    window, tile = (ways[f]["groups"] for f in ("+window", "+tile"))
    assert window["all marks"]["within 3 widths no longer"] == 1
    assert window["all marks"]["a find taken"] == 3
    assert window["at a look"] == ways["as it is"]["groups"]["at a look"]
    assert tile["other"]["no saved look"] == 1 and tile["other"]["a find taken"] == 0
    assert ways["+tile"]["rule"]["all"][0] == 0.0 and "+window" in capsys.readouterr().out  # fmt: skip
    # a table that judged a mark otherwise is refused
    text = (tmp_path / "marks.csv").read_text().replace("right", "wrong", 1)
    (tmp_path / "marks.csv").write_text(text)
    with pytest.raises(SystemExit, match="judged unlike"):
        bl.main(["--rows", f"b={tmp_path}", *args, "--out", str(tmp_path / "no.json")])
