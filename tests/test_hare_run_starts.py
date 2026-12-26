"""Where a thing's run of finds began (training/experiments/hare/run_starts.py)."""

import csv
import json

import numpy as np
import pytest

from training.experiments.hare import run_starts as rs

FIELD = [[500, 500], [7000, 500], [7000, 1800], [500, 1800]]


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """No video tools are used here."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests write to a real temporary folder."""


def game():
    """The ball rises from the field over the far line; a spare ball lies beyond it and is missed twice."""
    finds = {}
    for k in range(20):
        ball = [3000.0 + 10 * k, 700.0 - 20 * k, 0.5]
        spare = [[5000.0 + k % 2, 450.0, 0.8]] if k not in (6, 7) else []
        finds[4 * k] = [ball, *spare]
    return finds


def test_a_run_remembers_where_it_began():
    got = rs.link(game(), {76}, 20.0, lambda xy: 10.0, np.array(FIELD, np.float32), 10.0)  # fmt: skip
    ball, spare = got[76]
    assert (ball["outside"], ball["began_inside"], ball["age_s"]) == (1, 1, 3.8)
    assert ball["inside_s_ago"] == 1.8  # at look 10 it was on the line
    assert (spare["outside"], spare["began_inside"], spare["ever_inside"]) == (1, 0, 0)
    assert spare["age_s"] == 3.8  # two looks without it do not end it


def test_a_long_gap_or_a_long_way_begins_a_new_run():
    here = [1000.0, 700.0, 0.5]
    outline = np.array(FIELD, np.float32)
    gap = rs.link({0: [here], 20: [here]}, {20}, 20.0, lambda xy: 10.0, outline, 10.0)
    assert gap[20][0]["age_s"] == 0
    far = {0: [here], 4: [[1000.0 + 3 / 0.22 * 10 * 1.5, 700.0, 0.5]]}  # 4.5 m in 0.2 s
    assert rs.link(far, {4}, 20.0, lambda xy: 10.0, outline, 10.0)[4][0]["age_s"] == 0
    assert rs.link(far, {4}, 20.0, lambda xy: 10.0, outline, 30.0)[4][0]["age_s"] == 0.2


def test_the_rule_needs_both_limits_and_every_game():
    def part(ball, other, n=20):
        return {"the ball, outside": {"finds": n, "began_inside, %": ball}, "other things, outside": {"finds": 50, "began_inside, %": other}}  # fmt: skip

    good = {"all games": part(80, 20), "a": part(80, 20), "b": part(10, 20, n=5)}
    assert rs.speaks({"tight": good, "wide": good})["speaks_for"]
    assert not rs.speaks({"tight": good, "wide": good | {"all games": part(55, 20)}})["speaks_for"]  # fmt: skip
    assert not rs.speaks({"tight": good, "wide": good | {"a": part(10, 20)}})["speaks_for"]  # fmt: skip


def test_the_ball_and_the_other_things_at_a_mark(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rs, "ball_diameter", lambda *_: lambda xy: 10.0)
    (tmp_path / "f.json").write_text(json.dumps({"frames": game()}))
    (tmp_path / "o.json").write_text(json.dumps({"polygon": FIELD, "fps": 20.0}))
    head = "frame,at_s,ball_x,ball_y,side,in_play,outside_brief\n"
    (tmp_path / "m.csv").write_text(head + "77,3.85,3190,320,far,1,1\n70,3.5,1,1,far,0,0\n")  # fmt: skip
    text = f"g={tmp_path / 'm.csv'}={tmp_path / 'o.json'}={tmp_path / 'f.json'}"
    rs.main(["--game", text, "--every", "4", "--out", str(tmp_path / "out")])
    with (tmp_path / "out" / "finds.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["limit"] == "tight"]
    assert [(r["ball"], r["began_inside"]) for r in rows] == [("0", "0"), ("1", "1")]
    assert "the ball, outside" in capsys.readouterr().out
