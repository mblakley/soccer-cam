"""The shake measurement comparison: a known shake is found and taken out at every size."""

from fractions import Fraction

import cv2
import numpy as np
import pytest

from tests.test_hare import PANO_FIELD
from training.experiments.hare import shake_cost as sc


def clip(shifts, width=1920, height=540, change_at=None):
    av = pytest.importorskip("av")
    rng = np.random.default_rng(0)
    scene = cv2.GaussianBlur(
        rng.integers(0, 256, (height + 40, width + 40), np.uint8), (0, 0), 3
    )
    scene = cv2.normalize(scene, None, 0, 255, cv2.NORM_MINMAX)
    for i, (dx, dy) in enumerate(shifts):
        if i == change_at:
            scene = scene[::-1, ::-1]
        view = cv2.warpAffine(
            scene,
            np.float32([[1, 0, 20 - dx], [0, 1, 20 - dy]]),
            (width, height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        )
        planes = np.vstack([view, np.full((height // 2, width), 128, np.uint8)])
        frame = av.VideoFrame.from_ndarray(planes, "yuv420p")
        frame.pts, frame.time_base = i, Fraction(1, 20)
        yield frame


def test_a_known_shake_is_taken_out_each_way():
    rng = np.random.default_rng(1)
    shifts = rng.uniform(-4, 4, (30, 2))
    field = np.asarray(PANO_FIELD, np.float32) / 4
    got = sc.compare(
        clip(shifts), field, ["1", "1f", "0.5", "1af", "1afs4"], gap=5, workers=1
    )
    ways = got["ways"]
    assert got["frames"] == 30 and got["none"] > 10 and got["shake_px"][2] > 2
    assert all(way["left"] < got["none"] / 2 and way["ms"] > 0 for way in ways.values())
    assert ways["1f"]["left"] < ways["1"]["left"] / 2
    assert ways["1af"]["left"] < ways["1f"]["left"] / 2 and ways["1"]["anchors"] == 0
    assert all(way["seen"] < got["seen_none"] for way in ways.values())
    assert ways["1"]["off_px"] == [0, 0, 0] and ways["0.5"]["off_px"][0] > 0


def test_keeping_the_transform_gives_the_same_answer():
    rng = np.random.default_rng(2)
    field = np.asarray(PANO_FIELD, np.float32) / 4
    ways = [sc.Way(name, field, 1) for name in ("1", "1r")]
    answers = {way: [] for way in ways}
    for i, frame in enumerate(clip(rng.uniform(-6, 6, (8, 2)))):
        for way in ways:
            way.consume(frame, i)
            answers[way].append(list(way.responses))
    today, kept = ways
    assert np.abs(np.subtract(today.deltas, kept.deltas)).max() < 1e-3
    assert np.ptp(np.asarray(today.deltas)[:, 0]) > 5
    assert np.allclose(answers[today][1:], answers[kept][1:], atol=1e-3)


def test_following_points_takes_a_known_shake_out():
    shifts = np.random.default_rng(3).uniform(-4, 4, (12, 2))
    way = sc.Way("k", np.asarray(PANO_FIELD, np.float32) / 4, 1)
    for i, frame in enumerate(clip(shifts)):
        way.consume(frame, i)
    path = np.cumsum(way.deltas, axis=0)[:, :2]
    assert np.allclose(path, shifts - shifts[0], atol=0.5)


def test_a_new_anchor_is_taken_when_the_picture_changes_and_the_path_goes_on():
    field = np.asarray(PANO_FIELD, np.float32) / 4
    way = sc.Way("1af", field, 1)
    shifts = np.array([[0, 0], [2, 1], [3, 1], [1, 0], [2, 2], [0, 1], [1, 1], [2, 0]])
    for i, frame in enumerate(clip(shifts, change_at=4)):
        way.consume(frame, i)
    assert way.anchors == 2
    path = np.cumsum(way.deltas, axis=0)[:, :2]
    assert np.allclose(path[:4], shifts[:4], atol=0.3)
    # the changed frame cannot be measured: the path holds there and goes on from it
    assert np.allclose(path[5:] - path[4], shifts[5:] - shifts[4], atol=0.3)


@pytest.mark.parametrize("name", ["1fs4", "1fs16", "0.5", "0.5f", "0.25f"])
def test_a_still_picture_is_measured_as_still(name):
    """A patch 650 px wide once reported half a pixel of shake in every frame."""
    field = np.asarray(PANO_FIELD, np.float32)
    way = sc.Way(name, field, 1)
    for i, frame in enumerate(clip(np.zeros((3, 2)), 7680, 2160)):
        way.consume(frame, i)
    assert np.abs(np.asarray(way.deltas)[:, :2]).max() < 0.01


def test_an_unknown_way_and_a_missing_first_way_are_refused():
    field = np.asarray(PANO_FIELD, np.float32) / 4
    for ways, why in ((["1", "1s9"], "unknown"), (["1f"], "first way")):
        with pytest.raises(SystemExit, match=why):
            sc.compare([], field, ways, gap=5, workers=1)


def test_a_clip_shorter_than_the_gap_is_refused():
    field = np.asarray(PANO_FIELD, np.float32) / 4
    with pytest.raises(SystemExit, match="only 3"):
        sc.compare(clip(np.zeros((3, 2))), field, ["1"], gap=5, workers=1)
