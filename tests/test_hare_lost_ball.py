"""Was a lost ball not seen or not chosen, and the rule for another way of choosing."""

import json
from dataclasses import asdict

import numpy as np
import pytest

from training.experiments.hare import lost_ball as lb
from video_grouper.inference.experiment_framer import TrackConfig

SIZE, FPS = (7680, 2160), 20.0
SHA = "a" * 64
FIELD = [[100, 1900], [2000, 2000], [3800, 2050], [5700, 2000], [7600, 1900],
         [6500, 400], [5200, 330], [3800, 300], [2500, 330], [1200, 400]]  # fmt: skip
CFG = TrackConfig(angular_link=True, great_circle=True, play_zone_cost=2.5, play_zone_kth=4)  # fmt: skip


def write(folder, crowd, path, given):
    """A folder as ``clip_path`` leaves it."""
    folder.mkdir()
    receipt = {"source_sha256": SHA, "frame_count": 201, "source_seconds": 201 / FPS}
    receipt |= {"source_width": SIZE[0], "source_height": SIZE[1], "crowd": crowd}
    for name, doc in (
        ("cpu-receipt.json", receipt),
        (
            "hare-track-evidence.json",
            {"final": {str(t): [*p, "chosen"] for t, p in path.items()}},
        ),  # fmt: skip
        ("looks.json", {"frames": {str(t): f for t, f in given.items()}}),
        ("field_polygon.json", {"polygon": FIELD}),
        ("clip-framer-diagnostics.json", {"track_config": asdict(CFG)}),
    ):
        (folder / name).write_text(json.dumps(doc))
    return folder


def test_how_the_ball_was_seen():
    known = np.full((60, 2), np.nan)
    known[16] = [1000, 1200]
    looks = np.array([8, 16, 40])
    given = {8: [], 16: [[1000, 1210, 0.4], [3000, 500, 0.9]], 40: [[1050, 1200, 0.9]]}

    def seen(t, xy=(1000, 1200), found=None):
        return lb.seen(t, xy, known, looks, given, found or {})

    assert seen(16) == "given"
    assert seen(8) == "not_found"
    assert seen(8, found={8: [[1000, 1200, 0.5]]}) == "left_out"
    assert seen(8, found={8: [[1000, 1200, 0.1]]}) == "not_found"  # too weak to count
    assert seen(25) == "no_look"
    assert seen(42) == "best"  # 50 px off, but two frames later
    assert seen(40) == "not_found"  # and not in the very frame


def test_a_long_loss_ends_where_the_marks_stop():
    state = dict.fromkeys(range(100), "right") | dict.fromkeys(range(20, 60), "wrong")
    state |= dict.fromkeys(range(80, 100), "none") | dict.fromkeys(
        range(150, 200), "wrong"
    )
    assert lb.stretches(state, 20) == [(20, 59), (150, 199)]


def test_ways_of_choosing_are_compared_on_the_same_marks(tmp_path, mock_file_system):
    looks = range(0, 201, 8)
    ball, spare = [1000, 1500], [6800, 1500]
    given = {t: [[*ball, 0.9], [*spare, 0.6]] for t in looks}
    samples = [{"frame": t, "state": "ball", "source_xy": ball} for t in range(0, 201, 20)]  # fmt: skip
    marks = tmp_path / "marks.json"
    marks.write_text(json.dumps({"provenance": {"source_sha256": SHA}, "samples": samples}))  # fmt: skip
    crowd = [[900 + 20 * i, 1300, 930 + 20 * i, 1500] for i in range(14)]
    players = tmp_path / "players.json"
    players.write_text(json.dumps({"frames": {}, "people": {str(t): crowd for t in looks}}))  # fmt: skip
    first = write(tmp_path / "a", "degrees", dict.fromkeys(looks, spare), given)
    other = write(tmp_path / "b", "metres", dict.fromkeys(looks, ball), given)
    third = write(tmp_path / "c", "off", dict.fromkeys(looks, ball), given)
    out = tmp_path / "one.json"
    common = ["--marks", str(marks), "--players", str(players)]
    lb.main(["one", "--work", str(first), str(other), str(third), *common, "--out", str(out)])  # fmt: skip
    got = json.loads(out.read_text())
    now = got["ways"]["degrees"]
    assert now["marks"]["near"]["off_the_ball_and_the_ball_was"] == {"best": 11}
    assert [loss["looks"] for loss in now["long_losses"]] == [{"best": 26}]
    # the spare ball is far from all players, so today's charge is there to keep it out
    assert now["seconds"]["near"]["wrong_and_charged"] == pytest.approx(201 / FPS)
    assert got["against"]["metres"]["near"] == {
        "marks": 11,
        "right_before": 0,
        "regained": 11,
        "lost": 0,
        "passages_better": 1,
        "passages_worse": 0,
    }
    total = tmp_path / "total.json"
    lb.main(["total", "--reports", str(out), "--out", str(total)])
    verdict = json.loads(total.read_text())
    # one passage is one case, however many marks it holds
    assert not verdict["metres"]["checks"]["enough passages better"]
    assert not verdict["metres"]["near_decided"] and verdict["take"] == "degrees"
    with pytest.raises(SystemExit, match="two folders"):
        again = ["one", "--work", str(first), str(first), *common]
        lb.main([*again, "--out", str(tmp_path / "no.json")])


def test_passages_are_counted_once():
    def way(paths):
        return {"fps": 20, "marks": [{"t": t, "near": True, "path": p} for t, p in paths]}  # fmt: skip

    before = way([(0, "wrong"), (100, "wrong"), (900, "right"), (2000, "none")])
    after = way([(0, "right"), (100, "right"), (900, "wrong"), (2000, "right")])
    got = lb.against(before, after)
    assert got["near"]["regained"] == 3 and got["near"]["lost"] == 1
    assert (got["near"]["passages_better"], got["near"]["passages_worse"]) == (2, 1)
    assert got["far"]["marks"] == 0


def case(regained, better, wrong=0.0, charged=0.0):
    """One clip of 100 s before and after, with everything on the near side."""

    def ways(right, wrong, charged):
        none = dict.fromkeys([*lb.STATES, "wrong_and_charged"], 0.0)
        near = none | {"right": right, "wrong": wrong, "wrong_and_charged": charged}
        near["near"] = 100 - right - wrong
        return {"seconds": {"near": near, "far": none}, "losses": {"longer_than": {"5": 0}}}  # fmt: skip

    band = {"regained": regained, "lost": 0, "passages_better": better, "passages_worse": 0}  # fmt: skip
    return {
        "first": "degrees",
        "ways": {"degrees": ways(80, 10, 0), "off": ways(86, 10 + wrong, charged)},
        "against": {"off": {"near": band, "far": dict.fromkeys(band, 0)}},
    }


def test_the_rule():
    good = lb.verdict({"a": case(6, 3)}, "off")
    assert good["passes"] and good["near_decided"]
    assert not lb.verdict({"a": case(6, 2)}, "off")["passes"]  # too few passages
    assert not lb.verdict({"a": case(6, 3, wrong=1.5)}, "off")["passes"]
    guard = lb.verdict({"a": case(6, 3, charged=3.5)}, "off")["checks"]
    assert not guard["charged wrong finds at most half of what is regained"]


def test_metres_are_taken_before_no_charge_at_all():
    def v(passes, near, far):
        gain = {"near": {"regained": near, "lost": 0}, "far": {"regained": far, "lost": 0}}  # fmt: skip
        return {"passes": passes, "change": gain}

    assert lb.chosen({"metres": v(True, 5, 5), "off": v(True, 9, 5)}, "degrees") == "metres"  # fmt: skip
    assert lb.chosen({"metres": v(True, 5, 5), "off": v(True, 9, 9)}, "degrees") == "off"  # fmt: skip
    assert lb.chosen({"metres": v(False, 5, 5), "off": v(True, 6, 5)}, "degrees") == "off"  # fmt: skip
    assert lb.chosen({"metres": v(False, 5, 5), "off": v(False, 9, 9)}, "degrees") == "degrees"  # fmt: skip


def test_a_long_stay_beside_the_field_is_named():
    beside, on = [4000, 200], [4000, 1200]
    path = {t: beside if 80 <= t <= 320 or 400 <= t < 480 else on for t in range(0, 801, 8)}  # fmt: skip
    way = {"path": path, "frames": sorted(path), "fps": 20.0}
    way["polygon"] = np.asarray(FIELD, np.float32)
    # 4 s beside the field, from frame 400, is a ball being fetched
    assert lb.outside_long(way, []) == [[80, 12.0]]
    assert lb.outside_long(way, [(200, 800)]) == []
