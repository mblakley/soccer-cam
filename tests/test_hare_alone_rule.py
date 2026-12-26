"""The charge for what stays alone: its seconds, the balls that wait for a kick, and the verdict."""

import argparse
import csv
import json

import numpy as np
import pytest

from training.experiments.hare import alone_rule as ar
from training.experiments.hare import clip_path
from video_grouper.inference import experiment_framer as framer


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """No video tools are used here."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests write to a real temporary folder."""


CFG = framer.TrackConfig(play_alone_s=2.0)
TIMES = np.arange(40) * 0.2


def test_a_stay_may_miss_a_second_and_ends_when_players_come():
    rows = [np.array([[1000.0 + k % 3, 700.0, 0.5]]) for k in range(40)]
    alone = [np.array([True])] * 40
    for k in (5, 6, 7, 8):
        rows[k] = np.zeros((0, 3))
        alone[k] = np.zeros(0, bool)
    assert all(m.all() for m in framer.staying_alone(TIMES, rows, alone, CFG))
    alone[20] = np.array([False])  # 4.0 s before it and 3.8 s after it
    kept = framer.staying_alone(TIMES, rows, alone, CFG)
    assert not kept[20][0] and kept[19][0] and kept[21][0]
    long = framer.staying_alone(TIMES, rows, alone, framer.replace(CFG, play_alone_s=3.9))  # fmt: skip
    assert not any(m.any() for m in long)
    found = ar.stays(TIMES, rows, alone, CFG)
    assert [(s["first"], s["last"]) for s in found] == [(0, 39)]  # one thing, visited


def kicked():
    """A ball lies at (1000, 700) until look 19, then runs to the right; another find never moves."""
    rows = []
    for k in range(40):
        x = 1000.0 + max(0, k - 19) * 60
        rows.append(np.array([[x, 700.0, 0.6], [6000.0, 900.0, 0.9]]))
    return rows


def test_a_ball_that_waited_for_its_kick_moves_off():
    rows = kicked()
    stay = {"xy": np.array([1000.0, 700.0]), "first": 0, "last": 19}
    moved = ar.moves_off(TIMES, rows, stay, 24.0, lambda xy: 10.0)
    assert [(j, xy.tolist()) for j, xy in moved] == [(20, [1060.0, 700.0]), (21, [1120.0, 700.0])]  # fmt: skip
    assert (
        round(ar.speed(TIMES, stay, moved, lambda xy: 10.0), 1) == 6.6
    )  # 120 px, 2.64 m in 0.4 s
    # a thing that is only not found any more has not moved
    gone = [r[:1] if k <= 19 else r[1:] for k, r in enumerate(rows)]
    assert ar.moves_off(TIMES, gone, stay, 24.0, lambda xy: 10.0) is None


def test_only_a_kick_asks_for_the_path_and_the_rest_is_counted(monkeypatch, tmp_path):
    """The ball's size makes the same steps a kick (13 m/s) or somebody walking off (6.6 m/s)."""
    rows = kicked()
    still = np.array([[1000.0, 700.0]] * 160)
    follows = still.copy()
    follows[80:, 0] = [1000 + (t // 4 - 19) * 60 for t in range(80, 160)]
    ways = {"before": follows, "after": still}
    monkeypatch.setattr(ar, "load", lambda p: {"source": "s", "fps": 20.0, "polygon": [], "size": (1, 1), "path": ways[p.name]})  # fmt: skip
    monkeypatch.setattr(ar, "holdout_lists", lambda p: ([], []))
    given = {"times": TIMES, "rows": rows, "cfg": CFG}
    monkeypatch.setattr(ar, "chooser_input", lambda *_: given)
    monkeypatch.setattr(ar, "alone_in", lambda _: [np.array([k <= 19, False]) for k in range(40)])  # fmt: skip
    args = argparse.Namespace(before=tmp_path / "before", after=tmp_path / "after", seconds=2.0, holdout=None, chooser=[])  # fmt: skip
    monkeypatch.setattr(ar, "ball_diameter", lambda *_: lambda xy: 5.0)
    got = ar.kicks(args)
    assert (got["kicked"], got["moved_off_slower"], got["lost"]) == (1, 0, 1)
    monkeypatch.setattr(ar, "ball_diameter", lambda *_: lambda xy: 10.0)
    got = ar.kicks(args)
    assert (got["kicked"], got["moved_off_slower"], got["lost"]) == (0, 1, 0)


def test_the_shortest_time_that_spares_the_right_ball_is_chosen():
    def at(struck):
        return {"in play": {"looks": 200, "struck": struck}}

    found = {0.0: at(0), 1.0: at(9), 2.0: at(3), 3.0: at(2), 4.0: at(0)}
    assert ar.choose_seconds(found) == 3.0
    assert ar.choose_seconds({0.0: at(0), 1.0: at(9)}) is None


def test_only_the_ball_itself_counts_as_struck():
    rows = [np.array([[1000.0, 1200.0, 0.4], [3000.0, 700.0, 0.9]])] * 3
    masks = [np.array([True, False]), np.array([False, True]), np.array([True, True])]
    judged = {0: (1010.0, 1200.0, True), 4: (1010.0, 1200.0, True), 8: (3400.0, 700.0, True)}  # fmt: skip
    looks = ar.struck_at_the_ball([0, 4, 8], rows, masks, judged)
    assert [q["struck"] for q in looks] == [True, False]  # at 8 the ball is not found
    assert ar.shares(looks)["near, in play"] == {"looks": 2, "struck": 1}


def test_the_choosers_input_is_caught_before_anything_is_chosen(tmp_path, monkeypatch):
    (tmp_path / "game.json").write_text(json.dumps({"game_id": "g"}))
    rows = [np.zeros((0, 3))]

    def main(argv):
        framer.track_ball(np.zeros(1), rows, None, player_feet=[[]])
        raise AssertionError("the path was chosen")

    was = framer.track_ball
    monkeypatch.setattr(clip_path, "main", main)
    got = ar.chooser_input(["--game-dir", str(tmp_path)], held=())
    assert got["rows"] is rows and got["play_zone_support"] is None
    assert framer.track_ball is was
    with pytest.raises(SystemExit, match="held out"):
        ar.chooser_input(["--game-dir", str(tmp_path)], held=("g",))


def column(right=10, near=4, far=6, seen=10, wrong=0.1, long=1, gaps=2, beside=3):
    play = {"marks": {"rough": right, "in_picture": seen}, "near": {"rough": near}, "far": {"rough": far}}  # fmt: skip
    play |= {"time": {"wrong": wrong}, "losses": {"longer_than": {"5": long}}}
    return {"play_only": play, "without_a_position": {"longer_than": {"5": gaps}}, "beside_the_field": {"count": beside}}  # fmt: skip


def judge(tmp_path, after, lost_kicks=0, cases=()):
    table = {"columns": {"release-beside": column(), "release-alone": after}}
    (tmp_path / "table.json").write_text(json.dumps(table))
    (tmp_path / "kicks.json").write_text(json.dumps({"lost": lost_kicks}))
    places = [(f"p{n}", "judged-by-players", "wrong", "right") for n in range(3)]
    with (tmp_path / "cases.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["id", "kind", "release-beside is", "release-alone is", "game"])
        out.writerows([*r, "g"] for r in [*places, *cases])
    game = f"g={tmp_path / 'table.json'}={tmp_path / 'kicks.json'}"
    return ar.verdict(
        argparse.Namespace(game=[game], cases=tmp_path / "cases.csv", places=["p0", "p1", "p2"], before="release-beside", after="release-alone")
    )  # fmt: skip


def test_the_verdict_needs_every_point(tmp_path):
    assert judge(tmp_path, column())["passes"]
    for worse in ({"right": 9}, {"near": 3}, {"far": 5}, {"seen": 9}, {"wrong": 0.2}, {"long": 2}, {"gaps": 3}, {"beside": 4}):  # fmt: skip
        assert not judge(tmp_path, column(**worse))["passes"], worse
    assert not judge(tmp_path, column(), lost_kicks=1)["passes"]
    lost = judge(tmp_path, column(), cases=[("m", "marks", "right", "wrong")])
    assert lost["cases_lost"] == ["m"] and not lost["passes"]
    told = judge(tmp_path, column(), cases=[("j", "judged-by-players", "right", "wrong")])  # fmt: skip
    assert told["passes"] and told["cases_lost_for_information"] == ["j"]
    fewer = judge(tmp_path, column(), cases=[("p0x", "judged", "wrong", "wrong")])
    assert fewer["places_right"] == ["p0", "p1", "p2"]
