import json
import random

import cv2
import numpy as np
import pytest

from tests.test_hare_field_score import (  # noqa: F401
    GAME,
    HELD,
    _game,
    mock_ffmpeg,
    mock_file_system,
    scored,
)
from training.experiments.hare import near_feet as nf

BALL, SHOE = (300.0, 300.0), (420.0, 300.0)


def test_a_ball_is_at_the_feet_and_not_at_the_head():
    box = [(100, 100, 150, 250)]
    assert nf.at_feet((125, 245), box) and nf.at_feet((170, 260), box)
    assert not nf.at_feet((125, 110), box) and not nf.at_feet((300, 245), box)


def test_only_a_wrong_weak_or_rivalled_find_is_asked():
    ref = (100, 1200, 0.8)
    assert nf.question(ref, [(105, 1200, 0.9)]) is None
    assert nf.question(ref, []) == {"why": "nothing found", "spots": [("reference", ref)]}  # fmt: skip
    near, far = (200, 1200, 0.9), (2000, 1200, 0.9)
    assert nf.question(ref, [near])["spots"] == [("reference", ref), ("hare", near)]
    assert nf.question(ref, [far])["spots"] == [("reference", ref)]
    assert nf.question(ref, [(100, 1200, 0.5)])["why"] == "weak"
    assert nf.question(ref, [(100, 1200, 0.9), far])["why"] == "a rival"


def test_the_picture_holds_both_spots_and_stays_inside_the_frame():
    spots = [("reference", (5.0, 2150.0)), ("hare", (205.0, 2100.0))]
    x0, y0, side = nf.window(spots, 7680, 2160)
    assert side == 400 and (x0, y0) == (0, 1760)
    assert all(x0 <= x < x0 + side and y0 <= y < y0 + side for _, (x, y) in spots)


def test_the_moments_are_spread_and_the_games_take_turns():
    gj = {"segments": [{"seg": f"s{i}", "global_offset": 1000 * i, "frames": 1000} for i in range(5)]}  # fmt: skip
    moments = [{"t": t, "ref": (0, 0, 1)} for t in range(0, 5000, 5)]
    got = nf.spread(moments, gj, 20, 2, 12, random.Random(1))
    assert len(got) == 12 and len({m["seg"] for m in got}) == 2
    assert min(b["t"] - a["t"] for a, b in zip(got, got[1:], strict=False)) >= 60
    assert all(m["f"] == m["t"] - 1000 * int(m["seg"][1]) for m in got)

    one, two = {"spots": [1]}, {"spots": [1, 2]}
    games = [[one | {"g": 0} for _ in range(9)] + [two | {"g": 0}], [one | {"g": 1}]]
    rows = nf.in_turn(games, 4, random.Random(1))
    assert sorted(r["g"] for r in rows) == [0, 0, 0, 1] and two | {"g": 0} in rows


class _TwoSpots:
    """Stands in for the model: a shoe scores above the ball."""

    def __init__(self, run, session, keep):
        self.spec = {"offsets": [-2, 0, 2], "crop": 256}

    def add(self, t, img):
        self.frames.add(t, img)

    def __call__(self, t, centre):
        assert all(t + o in self.frames for o in self.spec["offsets"])
        self.last_candidate_peaks = [
            (*p, s)
            for p, s in ((BALL, 0.7), (SHOE, 0.9))
            if max(abs(p[0] - centre[0]), abs(p[1] - centre[1])) <= 128
        ]


def test_a_shoe_above_the_ball_becomes_one_item_with_two_spots(scored, monkeypatch):  # noqa: F811
    tmp, _, held = scored
    game = _game(tmp, GAME)
    doc = json.loads((game / "game.json").read_text())
    doc["segments"][0]["fps"] = 20
    (game / "game.json").write_text(json.dumps(doc))
    seen = {"seg": "s0", "f": 12, "x": BALL[0], "y": BALL[1], "conf": 0.9}
    (game / nf.REFERENCE).write_text(json.dumps(seen) + "\n")
    marks = (game / "ball_labels.jsonl").read_text()
    (tmp / "person.onnx").write_bytes(b"player")
    monkeypatch.setattr(nf, "NEAR_Y", 250)
    monkeypatch.setattr(nf, "HareModel", _TwoSpots)
    monkeypatch.setattr(
        "video_grouper.inference.phase_detector.persons",
        lambda img, session: [(270, 200, 330, 305)],
    )
    args = ["--game-dir", str(game), "--run", str(tmp / "run"), "--title", "Near"]
    args += ["--person-model", str(tmp / "person.onnx"), "--person-sha256"]
    args += [nf.sha256_bytes(b"player"), "--stage", str(tmp / "stage"), *held]
    args += ["--provider", "CPUExecutionProvider"]
    out = tmp / "set"
    with pytest.raises(SystemExit, match="nothing worth asking"):
        nf.main([*args, "--out", str(out)])  # a person already marked this moment
    assert marks and not out.exists()
    (game / "ball_labels.jsonl").write_text("")
    nf.main([*args, "--out", str(out)])
    (item,) = json.loads((out / "manifest.json").read_text())["items"]
    assert (item["seg"], item["f"], item["why"]) == ("s0", 12, "another place")
    assert (item["a"]["origin"], item["a"]["xy"]) == ("reference", list(BALL))
    assert (item["b"]["origin"], item["b"]["xy"]) == ("hare", list(SHOE))
    assert len(item["images"]) == 9 and item["images"][item["center"]] == "k001-4.jpg"
    picture = cv2.imread(str(out / "images" / "k001-4.jpg"))
    x, y = (int(v * picture.shape[0]) for v in item["a"]["at"])
    assert picture[y, x].min() > 200  # the white ball is where the page will mark it
    assert np.median(picture) < 200

    args[1] = str(_game(tmp, HELD))
    with pytest.raises(SystemExit):
        nf.main([*args, "--out", str(tmp / "held")])
    assert not (tmp / "held").exists()
