"""The shake measurement comparison: a known shake is found and taken out at every size."""

from fractions import Fraction

import cv2
import numpy as np
import pytest

from tests.test_hare import PANO_FIELD
from training.experiments.hare import shake_cost as sc


def clip(shifts, width=1920, height=540):
    av = pytest.importorskip("av")
    rng = np.random.default_rng(0)
    scene = cv2.GaussianBlur(
        rng.integers(0, 256, (height + 40, width + 40), np.uint8), (0, 0), 3
    )
    scene = cv2.normalize(scene, None, 0, 255, cv2.NORM_MINMAX)
    for i, (dx, dy) in enumerate(shifts):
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
    got = sc.compare(clip(shifts), field, ["1", "1f", "0.5"], gap=5, workers=1)
    ways = got["ways"]
    assert got["frames"] == 30 and got["none"] > 10 and got["shake_px"][2] > 2
    assert all(way["left"] < got["none"] / 2 and way["ms"] > 0 for way in ways.values())
    assert ways["1f"]["left"] < ways["1"]["left"] / 2
    assert ways["1"]["off_px"] == [0, 0, 0] and ways["0.5"]["off_px"][0] > 0


def test_a_clip_shorter_than_the_gap_is_refused():
    field = np.asarray(PANO_FIELD, np.float32) / 4
    with pytest.raises(SystemExit, match="only 3"):
        sc.compare(clip(np.zeros((3, 2))), field, ["1"], gap=5, workers=1)
