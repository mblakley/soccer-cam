"""Does a tile hold the place of a mark? (training/experiments/hare/search_area.py)"""

import csv
import json

import pytest

from training.experiments.hare import search_area as sa

SIZE = (7680, 2160)
NEAR = [[200, 1200], [2500, 1400], [3700, 1400], [5400, 1350], [7400, 1200]]
FAR = [[5800, 450], [4400, 250], [3700, 200], [3200, 230], [2300, 320]]


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """No video tools are used here."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests write to a real temporary folder."""


def mark(x, y, zone, rank="", where="briefly outside", t=0):
    return {"game": "g", "where": where, "zone": zone, "side": "near", "frame": t, "at_s": t / 20, "ball_x": x, "ball_y": y, "rank": rank}  # fmt: skip


def test_a_ball_below_the_box_is_held_by_no_tile():
    marks = [mark(3000, 1440, "outside, near line"), mark(3000, 1700, "outside, near line"),
             mark(3000, 1000, "50 px or more inside"), mark(3000, 1700, "stopped", where="stopped")]  # fmt: skip
    near, far_out = sa.places(marks, {"g": NEAR + FAR}, SIZE)
    assert (
        near["tiles"] >= 1 and near["within_px"] == 20
    )  # the box ends 60 below the outline
    assert far_out["tiles"] == 0 and far_out["within_px"] == -240
    assert 39 < near["out_px"] < 41 and 0 < near["out_m"] < far_out["out_m"]


def test_the_search_area_and_the_detector_are_told_apart(tmp_path, capsys):
    marks = [mark(3000, 1440, "outside, near line"), mark(3000, 1700, "outside, near line", t=400),
             mark(3000, 1450, "outside, near line", rank="2", t=800)]  # fmt: skip
    with (tmp_path / "marks.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, marks[0])
        w.writeheader()
        w.writerows(marks)
    (tmp_path / "o.json").write_text(json.dumps({"polygon": NEAR + FAR}))
    sa.main(["--marks", str(tmp_path / "marks.csv"), "--outline", f"g={tmp_path / 'o.json'}", "--size", "7680", "2160", "--out", str(tmp_path / "out")])  # fmt: skip
    doc = json.loads((tmp_path / "out" / "area.json").read_text())
    line = doc["by side"][0]
    assert (line["marks"], line["passages"], line["found"]) == (3, 3, 1)
    assert (line["no find, a tile looks"], line["no find, no tile looks"]) == (1, 1)
    first, widest = doc["wider"][0], doc["wider"][-1]
    assert first["marks held"] == 2 and widest["marks held"] == 3
    assert widest["tiles"]["g"] > first["tiles"]["g"]
    assert "wider boxes" in capsys.readouterr().out


def test_a_game_without_an_outline_is_refused():
    with pytest.raises(SystemExit, match="no outline"):
        sa.places([mark(1, 1, "outside, near line")], {}, SIZE)
