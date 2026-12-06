"""Box-query (DETR-family) ball detector: geometry, decoding, dispatch."""

import hashlib
import json
import threading
from types import SimpleNamespace

import cv2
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


def test_logits_first_model_is_dispatched_and_unit_normalised():
    ball = (4100.0, 1200.0)
    sess = LogitsFirstSession(ball, classes=2)
    det = create_detector(sess, DetectorConfig(POLY, 7680, 2160, stride=1))
    assert isinstance(det, dd.DetrBoxDetector)
    assert (det.box_out, det.logit_out) == ("boxes", "logits")
    assert np.allclose(det.mean, 0.0) and np.allclose(det.std, 1.0)
    sess.origins = det.origins
    frame = np.full((2160, 7680, 3), 255, np.uint8)
    rows = det.detect(DetectorFrame(frame, 0, 0.0))
    assert np.allclose(sess.blobs[0], 1.0)  # x / 255 only, no ImageNet shift
    assert len(rows) == 1 and abs(rows[0][0] - ball[0]) < 1 and rows[0][2] > 0.9


def test_unsampled_frames_run_nothing():
    sess = FakeSession()
    det = create_detector(sess, DetectorConfig(POLY, 7680, 2160, stride=4))
    sess.origins = det.origins
    assert det.detect(DetectorFrame(np.zeros((2160, 7680, 3), np.uint8), 3, 0.1)) == []
    assert sess.calls == []


# --- tile preparation beside GPU inference (EXP-DEV-7) ---------------------------


class ContentSession(FakeSession):
    """Rows that depend on every input pixel, so a tile prepared from the wrong
    pixels, or fed out of order, changes them. Records each input's digest."""

    def __init__(self, providers=("CPUExecutionProvider",), fail_at=None):
        super().__init__()
        self.providers = list(providers)
        self.fail_at = fail_at
        self.digests = []

    def get_providers(self):
        return self.providers

    def run(self, names, feeds):
        blob = feeds["input"]
        if self.fail_at is not None and len(self.digests) == self.fail_at:
            raise RuntimeError("inference failed")
        self.digests.append(hashlib.sha256(blob.tobytes()).hexdigest())
        boxes = np.zeros((1, self.q, 4), np.float32)
        logits = np.full((1, self.q, self.c), -10.0, np.float32)
        m = blob[0].mean(axis=0)  # (512, 512)
        for k in range(3):
            yx = np.unravel_index(np.argmax(m), m.shape)
            boxes[0, k] = [yx[1] / 512, yx[0] / 512, 0.02, 0.02]
            logits[0, k, 1] = float(m[yx]) - k
            m[max(0, yx[0] - 20) : yx[0] + 20, max(0, yx[1] - 20) : yx[1] + 20] = -9
        return [boxes, logits]


def _old_detect(det, bgr):
    """The detection before tile preparation moved to threads: the whole frame
    converted to RGB, then each tile prepared and run in turn."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rows = []
    for x, y in det.origins:
        tile = rgb[y : y + dd.TILE, x : x + dd.TILE]
        th, tw = tile.shape[:2]
        if th < dd.TILE or tw < dd.TILE:
            tile = cv2.copyMakeBorder(
                tile, 0, dd.TILE - th, 0, dd.TILE - tw, cv2.BORDER_CONSTANT
            )
        out = det.session.run(
            [det.box_out, det.logit_out], {det.input_name: det._blob(tile)}
        )
        for cx, cy, s, d in dd.decode(out[0], out[1], dd.TILE, dd.SCORE_FLOOR):
            if cx < tw and cy < th:
                rows.append((x + cx, y + cy, s, d))
    return dd.merge(rows, dd.MERGE_RADIUS, dd.TOP_K)


GPU = ("CUDAExecutionProvider", "CPUExecutionProvider")
# A field running off the right and bottom edges of a 7000 x 2100 frame: the last
# tiles are clipped by the frame and padded.
EDGE_POLY = np.asarray(
    [[300, 2090], [2000, 2095], [3500, 2099], [5600, 2095], [6990, 2090],
     [6990, 700], [5000, 680], [3500, 675], [2000, 680], [300, 700]],
    float,
)  # fmt: skip
# A band narrower and shorter than one tile.
SMALL_POLY = np.asarray(
    [[3000, 1100], [3100, 1105], [3200, 1110], [3300, 1105], [3400, 1100],
     [3400, 900], [3300, 895], [3200, 890], [3100, 895], [3000, 900]],
    float,
)  # fmt: skip


@pytest.mark.parametrize(
    "poly, w, h",
    [(POLY, 7680, 2160), (EDGE_POLY, 7000, 2100), (SMALL_POLY, 7680, 2160)],
    ids=["field", "clipped-at-edges", "band-under-one-tile"],
)
@pytest.mark.parametrize(
    "providers", [GPU, ("CPUExecutionProvider",)], ids=["gpu", "cpu"]
)
def test_detect_is_byte_identical_to_the_serial_code(poly, w, h, providers):
    rng = np.random.default_rng(5)
    frames = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for _ in range(2)]
    ref_sess = ContentSession()
    ref = create_detector(ref_sess, DetectorConfig(poly, w, h, stride=1))
    expected = [_old_detect(ref, f) for f in frames]

    sess = ContentSession(providers)
    det = create_detector(sess, DetectorConfig(poly, w, h, stride=1))
    try:
        got = [det.detect(DetectorFrame(f, i, i / 20)) for i, f in enumerate(frames)]
    finally:
        det.close()

    assert got == expected and any(expected)
    assert sess.digests == ref_sess.digests  # the same inputs, in the same order
    assert (det._pool is None) and (ref._pool is None)


def test_tiles_are_prepared_on_worker_threads_only_on_a_gpu(monkeypatch):
    seen = set()
    real = dd.DetrBoxDetector._tile

    def spy(self, rgb, origin):
        seen.add(threading.current_thread().name.startswith("detr-tile-prep"))
        return real(self, rgb, origin)

    monkeypatch.setattr(dd.DetrBoxDetector, "_tile", spy)
    frame = np.zeros((2160, 7680, 3), np.uint8)
    for providers, on_threads in [(GPU, True), (("CPUExecutionProvider",), False)]:
        seen.clear()
        det = create_detector(
            ContentSession(providers), DetectorConfig(POLY, 7680, 2160)
        )
        assert (det._pool is not None) is on_threads
        det.detect(DetectorFrame(frame, 0, 0.0))
        det.close()
        assert seen == {on_threads}
    # a session without providers (a test double, or an old runtime) stays serial
    det = create_detector(FakeSession(), DetectorConfig(POLY, 7680, 2160))
    assert det._pool is None


def test_a_failed_inference_raises_and_close_stops_the_threads():
    before = {t.name for t in threading.enumerate()}
    sess = ContentSession(GPU, fail_at=7)
    det = create_detector(sess, DetectorConfig(POLY, 7680, 2160))
    frame = np.zeros((2160, 7680, 3), np.uint8)
    with pytest.raises(RuntimeError, match="inference failed"):
        det.detect(DetectorFrame(frame, 0, 0.0))
    sess.fail_at = None
    assert det.detect(DetectorFrame(frame, 4, 0.2)) == _old_detect(det, frame)
    det.close()
    det.close()  # twice is harmless
    left = {t.name for t in threading.enumerate()} - before
    assert not any(n.startswith("detr-tile-prep") for n in left)
