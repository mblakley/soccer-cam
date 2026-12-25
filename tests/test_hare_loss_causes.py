"""One cause for every stretch off the ball, and what the position was on instead."""

import json

import numpy as np
import pytest

from tests.test_hare_lost_ball import FIELD, SHA, write
from training.experiments.hare import loss_causes as lc

BALL, PLAYER = [3000, 1500], [3660, 1200, 3740, 1400]  # 16 degrees apart
FEET, HEAD = [3700, 1390], [3700, 1215]


def test_the_part_of_a_player():
    assert lc.on_player(FEET, [PLAYER]) == "feet"
    assert lc.on_player(HEAD, [PLAYER]) == "head"
    assert lc.on_player([3700, 1300], [PLAYER]) == "body"
    assert lc.on_player(BALL, [PLAYER]) is None


def test_a_find_that_stays_lies_still():
    finds = {t: [[500 + (t % 2), 900, 0.5], [t * 10, 900, 0.9]] for t in range(0, 200, 8)}  # fmt: skip
    still = lc.lies_still(finds, 20)
    assert still(80, [500, 900]) and not still(80, [800, 900])
    assert not still(400, [500, 900])  # it was gone by then


def test_every_loss_has_one_cause(tmp_path, mock_file_system):
    """Looks every 8 frames for 10 s; the ball is marked every second except for the last 2 s."""
    looks = range(0, 201, 8)
    path, given, players = {}, {}, {}
    for t in looks:
        ball, players[t] = [*BALL, 0.9], [PLAYER]
        given[t] = [ball]
        path[t] = BALL
        if 24 <= t <= 56:  # there, but a player's foot was taken
            given[t], path[t] = [ball, [*FEET, 0.5]], FEET
        elif 80 <= t <= 112:  # not there
            given[t], path[t] = [[*HEAD, 0.5]], HEAD
        elif 136 <= t:
            given[t] = []
            del path[t]
    samples = [{"frame": t, "state": "ball", "source_xy": BALL} for t in range(0, 161, 20)]  # fmt: skip
    samples.append({"frame": 150, "state": "obscured", "source_xy": None})
    samples.append({"frame": 190, "state": "obscured", "source_xy": None})
    marks = tmp_path / "marks.json"
    marks.write_text(json.dumps({"provenance": {"source_sha256": SHA}, "samples": samples}))  # fmt: skip
    finds, people = tmp_path / "finds.json", tmp_path / "players.json"
    finds.write_text(json.dumps({"frames": {str(t): f for t, f in given.items()}}))
    boxes = {str(t): b for t, b in players.items()}
    people.write_text(json.dumps({"frames": {}, "people": boxes}))
    out = tmp_path / "causes.json"
    lc.main(
        ["--work", str(write(tmp_path / "way", "degrees", path, given))]
        + ["--marks", str(marks), "--finds", str(finds), "--players", str(people)]
        + ["--play", "0:201", "--out", str(out)]
    )
    got = json.loads(out.read_text())
    told = {(r["cause"], r["instead"], r["cut_off"]) for r in got["stretches"]}
    # neither object was held for three seconds, so neither lies still
    assert told == {
        ("best, not chosen", "feet", False),
        ("not seen", "head", False),
        ("hidden", "nothing", True),
    }
    assert sum(c["seconds"] for c in got["by_cause"]) == pytest.approx(
        got["judged_lost_s"] - got["too_short_to_list_s"]
    )
    longest = [r["seconds"] for r in got["stretches"]]
    assert longest == sorted(longest, reverse=True)
    assert got["not_judged"]["play_s"] == pytest.approx((201 - 161) / 20)
    # the wait of the last three seconds began in the judged time
    assert got["not_judged"]["waits_longer_than_2_s"] == 0


def test_a_ball_outside_the_outline_is_out_of_play():
    outside = [3800, 2110]
    way = {"fps": 20, "n": 100, "path": {}, "frames": [], "samples": [], "given": {}}
    way |= {"looks": np.array([]), "polygon": np.array(FIELD, np.float32)}
    way |= {"state": dict.fromkeys(range(40), "none"), "known": np.array([outside] * 100, float)}  # fmt: skip
    (stretch,) = lc.causes(way, {}, {}, [(0, 100)])["stretches"]
    assert (stretch["cause"], stretch["instead"]) == ("out of play", "nothing")
    assert (stretch["seconds"], stretch["cut_off"]) == (2.0, True)
