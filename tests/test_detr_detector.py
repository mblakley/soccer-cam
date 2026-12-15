"""Box-query (DETR-family) ball detector: geometry, decoding, detection."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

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
        return [
            SimpleNamespace(name="input", shape=[1, 3, 512, 512], type="tensor(float)")
        ]

    def get_outputs(self):
        return [
            SimpleNamespace(name="dets", shape=[1, self.q, 4], type="tensor(float)"),
            SimpleNamespace(
                name="labels", shape=[1, self.q, self.c], type="tensor(float)"
            ),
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


def test_detect_finds_the_ball_at_native_resolution():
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


class LogitsFirstSession(FakeSession):
    """D-FINE's export: logits first, one class, unit normalisation in the metadata."""

    def get_outputs(self):
        return [
            SimpleNamespace(name="logits", shape=[1, self.q, 1]),
            SimpleNamespace(name="boxes", shape=[1, self.q, 4]),
        ]

    def get_modelmeta(self):
        norm = {"means": [0.0, 0.0, 0.0], "stds": [1.0, 1.0, 1.0]}
        return SimpleNamespace(
            custom_metadata_map={
                "bench_norm": '"unit"',
                "bench_normalisation": json.dumps(norm),
            }
        )

    def run(self, names, feeds):
        self.blobs = getattr(self, "blobs", []) + [feeds["input"]]
        boxes, logits = super().run(names, feeds)
        out = {"boxes": boxes, "logits": logits[:, :, 1:]}
        return [out[n] for n in names]


def test_logits_first_model_is_read_and_unit_normalised():
    ball = (4100.0, 1200.0)
    sess = LogitsFirstSession(ball, classes=2)
    det = dd.DetrBoxDetector(sess, DetectorConfig(POLY, 7680, 2160, stride=1))
    assert (det.box_out, det.logit_out) == ("boxes", "logits")
    assert np.allclose(det.mean, 0.0) and np.allclose(det.std, 1.0)
    sess.origins = det.origins
    frame = np.full((2160, 7680, 3), 255, np.uint8)
    rows = det.detect(DetectorFrame(frame, 0, 0.0))
    assert np.allclose(sess.blobs[0], 1.0)  # x / 255 only, no ImageNet shift
    assert len(rows) == 1 and abs(rows[0][0] - ball[0]) < 1 and rows[0][2] > 0.9


def test_unsampled_frames_run_nothing():
    sess = FakeSession()
    det = dd.DetrBoxDetector(sess, DetectorConfig(POLY, 7680, 2160, stride=4))
    sess.origins = det.origins
    assert det.detect(DetectorFrame(np.zeros((2160, 7680, 3), np.uint8), 3, 0.1)) == []
    assert sess.calls == []


def test_only_sampled_frames_need_their_pixels():
    # the decoder converts a frame to BGR only when the detector reads it
    sess = FakeSession()
    det = dd.DetrBoxDetector(sess, DetectorConfig(POLY, 7680, 2160, stride=4))
    assert [det.reads_pixels(i) for i in range(9)] == [i % 4 == 0 for i in range(9)]
    assert det.detect(DetectorFrame(None, 3, 0.1)) == []
    with pytest.raises(RuntimeError, match="needs its pixels"):
        det.detect(DetectorFrame(None, 4, 0.2))


def test_stored_rows_are_normalised_best_first_and_padded():
    from training.cli.b_person_rows import MAX_BALLS, encode_candidates

    poly = POLY.astype(np.float32)
    rows = [(4100.0, 1200.0, 0.4, 20.0), (100.0, 100.0, 0.9, 10.0)]
    out = encode_candidates(rows, poly, 7680, 2160)
    assert out.shape == (MAX_BALLS, 5)
    assert np.allclose(out[0], [100 / 7680, 100 / 2160, 0.9, 10 / 2160, 1.0])
    assert np.allclose(out[1], [4100 / 7680, 1200 / 2160, 0.4, 20 / 2160, 0.0])
    assert not out[2:].any()
    many = [(4000.0 + i, 1200.0, i / 100, 10.0) for i in range(20)]
    kept = encode_candidates(many, poly, 7680, 2160)
    assert kept[0, 2] == np.float32(0.19) and np.all(kept[:, 2] > 0)
