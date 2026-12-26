"""The map from one finder's score to another's (training/experiments/hare/score_map.py), on made-up finds."""

import json

import numpy as np
import pytest

from training.experiments.hare import score_map


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests need the real file system."""


def finder(power, n=4000):
    """Finds at evenly spread scores, right with the chance score ** power, dealt out without luck."""
    rows, owed = [], 0.0
    for s in np.linspace(0.01, 0.99, n):
        owed += s**power
        rows.append([float(s), int(owed >= 1)])
        owed -= owed >= 1
    return rows


def test_the_map_gives_the_score_with_the_same_share_of_right_finds():
    b, hare = score_map.curve(finder(1)), score_map.curve(finder(2))
    shares = [p["share"] for p in hare]
    assert shares == sorted(shares) and sum(p["right"] for p in hare) == sum(r[1] for r in finder(2))  # fmt: skip
    doc = score_map.made_from(hare, b)
    for s in (0.5, 0.7, 0.9):
        assert abs(score_map.read(doc, s) - s**2) < 0.03
    assert (np.diff(score_map.read(doc, np.linspace(0, 1, 200))) >= 0).all()
    assert score_map.read(doc, 0.0) == 0.0
    # a finder read on its own scale keeps its scores up to the last point, and is level from there
    same = score_map.made_from(b, b)
    assert abs(score_map.read(same, 0.6) - 0.6) < 1e-9
    assert score_map.read(same, 1.0) == pytest.approx(b[-1]["score"])


def test_groups_that_fall_are_joined():
    rows = finder(1)
    # the surest finds are wrong ones, as a finder that is sure of heads and posts
    worse = rows + [[0.999, 0]] * 400
    points = score_map.curve(worse)
    shares = [p["share"] for p in points]
    assert len(points) < score_map.GROUPS and shares == sorted(shares)
    assert sum(p["finds"] for p in points) == len(worse)


def test_a_map_is_made_from_the_other_games():
    games = {n: {"hare": finder(p), "b": finder(1)} for n, p in (("x", 1), ("y", 2), ("z", 2))}  # fmt: skip
    got = score_map.maps(games)
    assert got["x"]["made_from"] == ["y", "z"] and got["all"]["made_from"] == ["x", "y", "z"]  # fmt: skip
    changed = score_map.maps(games | {"x": {"hare": finder(3), "b": finder(1)}})
    assert changed["x"]["map"] == got["x"]["map"] and changed["y"]["map"] != got["y"]["map"]  # fmt: skip


def test_finds_go_through_the_map_in_their_order():
    doc = {"from": [0.0, 0.5, 1.0], "to": [0.0, 0.2, 0.8]}
    got = score_map.through({8: [[1.0, 2.0, 0.75, 9.0], [3.0, 4.0, 0.5]]}, doc)
    assert got == {8: [[1.0, 2.0, 0.5, 9.0], [3.0, 4.0, 0.2]]}


def test_only_looks_beside_a_mark_in_play_count(tmp_path, capsys):
    outline = [[41, 1199], [2125, 1555], [3413, 1592], [5026, 1473], [7011, 1113], [5206, 254], [4259, 119], [3512, 111], [3003, 127], [2055, 262]]  # fmt: skip
    ball, away = [3000.0, 900.0], [5000.0, 900.0]
    frames = {str(t): [[*ball, 0.9], [*away, 0.5]] for t in range(0, 400, 8)}
    (tmp_path / "f.json").write_text(json.dumps({"frames": frames}))
    (tmp_path / "field.json").write_text(json.dumps({"polygon": outline}))
    marks = ["frame,ball_x,ball_y,in_play", "80,3000,900,1", "163,3000,900,1", "240,3000,900,0"]  # fmt: skip
    (tmp_path / "marks.csv").write_text("\n".join(marks))
    args = ["points", "--game", "g", "--marks", tmp_path / "marks.csv", "--field", tmp_path / "field.json", "--fps", 20]  # fmt: skip
    args += ["--hare", tmp_path / "f.json", "--b", tmp_path / "f.json", "--out", tmp_path / "p.json"]  # fmt: skip
    score_map.main([str(v) for v in args])
    doc = json.loads((tmp_path / "p.json").read_text())
    # the look at 160 lies between two marks more than 1.25 s apart, so the ball's place there is not known; 240 is not in play
    assert doc["marks_in_play"] == 2 and doc["looks"] == 1
    assert doc["hare"] == doc["b"] == [[0.9, 1], [0.5, 0]]
    with pytest.raises(SystemExit, match="exists"):
        score_map.main([str(v) for v in args])
