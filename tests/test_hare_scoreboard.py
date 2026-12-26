"""The four figures that stand in every comparison of ball paths."""

import json

import numpy as np
import pytest

from training.experiments.hare import scoreboard as sb

FIELD = [[41, 1199], [2125, 1555], [3413, 1592], [5026, 1473], [7011, 1113], [5206, 254], [4259, 119], [3512, 111], [3003, 127], [2055, 262]]  # fmt: skip


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """No video tools are used here."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests write to a real temporary folder."""


def game(folder, marks, empty=(), lost=None):
    """``marks``: at_s, ball y, in play, the path's distance in x (None: no position), in the picture."""
    folder.mkdir()
    outline = {"polygon": FIELD, "picture": [7680, 2160]}
    (folder / "outline.json").write_text(json.dumps(outline))
    rows = ["frame,at_s,ball_x,ball_y,in_play,a_x,a_y,a_in_picture"]
    for at, y, play, off, seen in marks:
        path = "," if off is None else f"{3800 + off},{y}"
        rows.append(f"{int(at * 20)},{at},3800,{y},{play},{path},{seen}")
    (folder / "marks.csv").write_text("\n".join(rows) + "\n")
    rows = ["path,seconds", *(f"{w},{s}" for w, s in empty)]
    (folder / "without_a_position.csv").write_text("\n".join(rows) + "\n")
    if lost is not None:
        rows = ["path,seconds", *(f"{w},{s}" for w, s in lost)]
        (folder / "stretches_off_the_ball.csv").write_text("\n".join(rows) + "\n")
    return folder


def test_the_ball_is_wider_near_the_camera_and_never_under_the_least():
    far, middle, near = sb.widths_at([(3800, 200), (3800, 700), (3800, 1400)], FIELD, (7680, 2160))  # fmt: skip
    assert sb.LEAST_PX <= far < middle < near < 200


def test_marks_in_play_are_counted_by_side(tmp_path):
    wide = float(sb.widths_at([(3800, 1400)], FIELD, (7680, 2160))[0])
    marks = [
        (1, 1400, 1, 2.9 * wide, 1),
        (2, 1400, 1, 3.1 * wide, 1),
        (60, 300, 1, 0, 0),
        (61, 300, 1, None, 0),
        (90, 300, 0, 0, 1),  # not in play
    ]
    empty = [("a", 5.1), ("a", 4.9), ("b", 9)]
    out = sb.read_game(game(tmp_path / "g", marks, empty), ["a"], 3.0)["a"]
    assert out["passages"] == 2 and out["marks_without_a_width"] == 0
    assert out["near"] == {"marks": 2, "in_picture": 2, "marks_with_a_width": 2, "within": 1}  # fmt: skip
    assert out["far"] == {"marks": 2, "in_picture": 0, "marks_with_a_width": 2, "within": 1}  # fmt: skip
    assert out["all"]["within"] == 2
    assert out["over_5s_without_a_position"] == 1
    assert out["over_5s_off_the_ball"] is None


def test_a_mark_without_a_width_stays_out_of_that_column_only(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "widths_at", lambda at, *_: np.array([10.0, np.nan]))
    folder = game(tmp_path / "g", [(1, 1400, 1, 0, 1), (2, 1400, 1, 0, 1)])
    out = sb.read_game(folder, ["a"], 3.0)["a"]
    assert out["marks_without_a_width"] == 1
    assert out["all"] == {"marks": 2, "in_picture": 2, "marks_with_a_width": 1, "within": 1}  # fmt: skip


def test_games_are_added_and_hours_shown(tmp_path, capsys):
    one = game(tmp_path / "1", [(1, 1400, 1, 0, 1)], lost=[("a", 7)])
    two = game(tmp_path / "2", [(1, 300, 1, 0, 0)], lost=[("a", 8), ("a", 2)])
    out = tmp_path / "board.json"
    sb.main(["--rows", f"x={one}", f"y={two}", "--ways", "a", "--hours", "a=8.9", "--out", str(out)])  # fmt: skip
    both = json.loads(out.read_text())["ways"]["a"]["all games"]
    assert both["all"]["marks"] == 2 and both["all"]["in_picture"] == 1
    assert both["over_5s_off_the_ball"] == 2 and "hours 8.9" in capsys.readouterr().out


def test_unknown_ways_are_refused(tmp_path):
    one = game(tmp_path / "1", [(1, 1400, 1, 0, 1)])
    with pytest.raises(SystemExit, match="no path named b"):
        sb.main(["--rows", f"x={one}", "--ways", "b"])
    with pytest.raises(SystemExit, match="unknown ways"):
        sb.main(["--rows", f"x={one}", "--ways", "a", "--hours", "b=1"])
