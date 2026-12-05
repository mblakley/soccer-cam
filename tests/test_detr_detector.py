"""Box-query (DETR-family) ball detector: geometry, decoding, dispatch."""

import json
from types import SimpleNamespace

import numpy as np

from video_grouper.inference import detr_detector as dd
from video_grouper.inference.ball_detector import (
    DetectorConfig,
    DetectorFrame,
    create_detector,
)

POLY = np.asarray(
    [[300, 1900], [2000, 2000], [3840, 2040], [5680, 2000], [7380, 1900],
     [6200, 700], [5000, 680], [3840, 675], [2680, 680], [1480, 700]],
    float,
)  # fmt: skip


class FakeSession:
    """Returns one confident query at a fixed source pixel, from whichever tile holds it."""

    def __init__(self, ball_xy=None, q=300, classes=2):
        self.ball_xy = ball_xy
        self.q, self.c = q, classes
        self.calls = []

    def get_inputs(self):
        return [SimpleNamespace(name="input", shape=[1, 3, 512, 512])]

    def get_outputs(self):
        return [
            SimpleNamespace(name="dets", shape=[1, self.q, 4]),
            SimpleNamespace(name="labels", shape=[1, self.q, self.c]),
        ]

    def get_modelmeta(self):
        info = {"means": [0.485, 0.456, 0.406], "stds": [0.229, 0.224, 0.225]}
        return SimpleNamespace(custom_metadata_map={"m": json.dumps(info)})

    def run(self, names, feeds):
        blob = feeds["input"]
        assert blob.shape == (1, 3, 512, 512) and blob.dtype == np.float32
        self.calls.append(None)
        boxes = np.zeros((1, self.q, 4), np.float32)
        logits = np.full((1, self.q, self.c), -10.0, np.float32)
        x, y = self.origins[len(self.calls) - 1]
        if self.ball_xy is not None:
            bx, by = self.ball_xy
            if x <= bx < x + dd.TILE and y <= by < y + dd.TILE:
                boxes[0, 0] = [(bx - x) / dd.TILE, (by - y) / dd.TILE, 0.02, 0.02]
                logits[0, 0, 1] = 3.0
        return [boxes, logits]


def test_band_tiles_cover_the_field_with_overlap():
    rect = dd.field_band_rect(POLY, 7680, 2160)
    assert rect == (260, 515, 7420, 2100)
    origins = dd.tile_origins(rect)
    xs = sorted({x for x, _ in origins})
    ys = sorted({y for _, y in origins})
    assert xs[0] == rect[0] and xs[-1] + dd.TILE >= rect[2]
    assert ys[0] == rect[1] and ys[-1] + dd.TILE >= rect[3]
    assert all(
        b - a <= dd.TILE - dd.TILE_OVERLAP for a, b in zip(xs, xs[1:], strict=False)
    )


def test_decode_scales_to_tile_px_and_uses_the_best_class():
    boxes = np.asarray([[[0.5, 0.25, 0.02, 0.04], [0.1, 0.1, 0.1, 0.1]]], np.float32)
    logits = np.asarray([[[-5.0, 2.0], [-6.0, -6.0]]], np.float32)
    rows = dd.decode(boxes, logits, 560, 0.05)
    assert len(rows) == 1
    cx, cy, s, d = rows[0]
    assert (cx, cy) == (280.0, 140.0)
    assert abs(s - 1 / (1 + np.exp(-2.0))) < 1e-6
    assert abs(d - 0.04 * 560) < 1e-4


def test_merge_keeps_the_strongest_of_nearby_candidates():
    rows = [
        (100.0, 100.0, 0.5, 8.0),
        (105.0, 100.0, 0.9, 8.0),
        (300.0, 100.0, 0.4, 8.0),
    ]
    assert dd.merge(rows, 12.0, 20) == [
        (105.0, 100.0, 0.9, 8.0),
        (300.0, 100.0, 0.4, 8.0),
    ]
    assert len(dd.merge(rows, 12.0, 1)) == 1


def test_dispatch_and_detect_find_the_ball_at_native_resolution():
    ball = (4100.0, 1200.0)
    sess = FakeSession(ball)
    cfg = DetectorConfig(POLY, 7680, 2160, stride=1)
    det = create_detector(sess, cfg)
    assert isinstance(det, dd.DetrBoxDetector)
    sess.origins = det.origins
    rows = det.detect(DetectorFrame(np.zeros((2160, 7680, 3), np.uint8), 0, 0.0))
    assert len(sess.calls) == len(det.origins)
    assert len(rows) == 1  # the same ball seen by overlapping tiles merges to one
    cx, cy, s, d = rows[0]
    assert abs(cx - ball[0]) < 1 and abs(cy - ball[1]) < 1 and s > 0.9


def test_unsampled_frames_run_nothing():
    sess = FakeSession()
    det = create_detector(sess, DetectorConfig(POLY, 7680, 2160, stride=4))
    sess.origins = det.origins
    assert det.detect(DetectorFrame(np.zeros((2160, 7680, 3), np.uint8), 3, 0.1)) == []
    assert sess.calls == []
