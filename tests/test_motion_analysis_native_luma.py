"""Opt-in luma measurement and streaming of finalized motion corrections."""

import math
from fractions import Fraction

import av
import cv2
import numpy as np
import pytest

from tests.test_render_motion import (
    _clip,
    _field,
    mock_ffmpeg,  # noqa: F401 - real media fixture
    mock_file_system,  # noqa: F401 - real filesystem fixture
)
from video_grouper.pipeline.steps.motion_analysis import (
    MotionAnalysisConfig,
    MotionEstimator,
    StreamingMotion,
)
from video_grouper.pipeline.steps.render import _load_field


@pytest.mark.parametrize("layout", ["yuv420p", "yuvj420p", "nv12"])
def test_native_luma_reads_padded_rows_only_when_enabled(layout):
    frame = av.VideoFrame(174, 96, layout)
    frame.pts, frame.time_base = 17, Fraction(1, 1000)
    plane = frame.planes[0]
    rows = np.arange(plane.height, dtype=np.uint8)[:, None] + 16
    plane.update(np.broadcast_to(rows, (plane.height, plane.line_size)).tobytes())
    for chroma in frame.planes[1:]:
        chroma.update(bytes([128]) * chroma.buffer_size)

    polygon = np.zeros((10, 2))
    default = MotionEstimator(polygon, MotionAnalysisConfig(), "source")
    native = MotionEstimator(
        polygon, MotionAnalysisConfig(), "source", native_luma=True
    )
    default.consume(frame, 0)
    native.consume(frame, 0)
    gray = cv2.cvtColor(frame.to_ndarray(format="rgb24"), cv2.COLOR_RGB2GRAY)
    for i, (y, x, h, w) in enumerate(native.regions):
        np.testing.assert_array_equal(default.previous[i], gray[y : y + h, x : x + w])
        np.testing.assert_array_equal(
            native.previous[i], np.broadcast_to(rows[y : y + h], (h, w))
        )
    with pytest.raises(ValueError, match="invalid frame clock"):
        native.consume(frame, 1)
    assert native.points == [17]


@pytest.mark.parametrize("strength", ["light", "standard"])
def test_native_luma_and_rgb_fallback_measure_the_same_shake(tmp_path, strength):
    clip = tmp_path / "in.mp4"
    pts = _clip(clip)
    polygon = _load_field(str(_field(tmp_path / "field.json")))
    request = MotionAnalysisConfig(stabilization_strength=strength)
    deltas = {}
    for layout in ("yuv420p", "nv12", "rgb24"):
        estimator = MotionEstimator(polygon, request, str(clip), native_luma=True)
        with av.open(str(clip)) as media:
            for index, frame in enumerate(media.decode(media.streams.video[0])):
                converted = frame.reformat(format=layout)
                converted.pts, converted.time_base = frame.pts, frame.time_base
                estimator.consume(converted, index)
        assert estimator.points == pts
        deltas[layout] = np.asarray(estimator.deltas)
    assert np.abs(deltas["yuv420p"][:, :2]).max() > 1
    np.testing.assert_allclose(deltas["nv12"], deltas["yuv420p"], atol=1e-6)
    tolerance = 0.2 if strength == "standard" else 0.4
    np.testing.assert_allclose(deltas["rgb24"], deltas["yuv420p"], atol=tolerance)


def _measurements(strength="standard"):
    """Inject measured deltas without decoding or fitting any video."""
    estimator = MotionEstimator(
        np.zeros((10, 2)), MotionAnalysisConfig(stabilization_strength=strength), "test"
    )
    estimator._set_geometry(7680, 2160, Fraction(1, 1000))
    return estimator


@pytest.mark.parametrize(
    ("strength", "lookahead", "pixels", "degrees", "log_scale"),
    [
        ("light", 1.0, 30, 0.5, 0.003),
        ("standard", 1.0, 60, 1.0, 0.005),
        ("heavy", 1.5, 80, 1.5, 0.005),
        ("extreme", 2.0, 100, 2.5, 0.008),
    ],
)
def test_streaming_motion_matches_finish_on_irregular_clock(
    strength, lookahead, pixels, degrees, log_scale
):
    est = _measurements(strength)
    stream = StreamingMotion(est)
    assert stream.lookahead_seconds == lookahead
    assert stream.ready() == []
    rng = np.random.default_rng(447)
    pts = 1_700_000_000_000 + np.cumsum(rng.integers(36, 64, size=120))
    pts[70:] += 300  # Several corrections become final at once.
    times = (pts - pts[0]) * 0.001
    deltas = rng.normal(size=(len(pts), 4)) * [1, 2, 0.0003, 0.0002]
    deltas[0] = 0
    deltas[50] = [2000, -2000, 0.8, 0.2]
    deltas[51] = -deltas[50]

    emitted = []
    for i, point in enumerate(pts):
        est.points.append(int(point))
        est.deltas.append(tuple(deltas[i]))
        emitted.extend(stream.ready())
        assert len(emitted) == np.count_nonzero(times + lookahead <= times[i])
        assert stream.ready() == []
    assert 50 < len(emitted) < len(pts)
    (a, _, dx), (b, _, dy) = emitted[50][1]
    assert (dx, dy) == (pixels, -pixels)
    assert math.atan2(b, a) == pytest.approx(math.radians(degrees))
    assert math.log(math.hypot(a, b)) == pytest.approx(log_scale)

    canonical = est.finish("a" * 64)
    assert stream.finish("a" * 64) == canonical
    emitted.extend(stream.ready())
    assert [i for i, _ in emitted] == list(range(len(pts)))
    np.testing.assert_allclose(
        [affine for _, affine in emitted],
        [row.sampling_affine for row in canonical.frames],
        atol=1e-12,
        rtol=0,
    )
    assert stream.ready() == []


def test_streaming_motion_accepts_exact_endpoint_and_flushes_short_clips():
    est = _measurements()
    stream = StreamingMotion(est)
    est.points.extend([20, 1019])
    est.deltas.extend([(0.0,) * 4, (1.0, 0.0, 0.0, 0.0)])
    assert stream.ready() == []
    est.points.append(1020)
    est.deltas.append((0.0,) * 4)
    assert [i for i, _ in stream.ready()] == [0]
    stream.finish("a" * 64)
    assert [i for i, _ in stream.ready()] == [1, 2]
    est = _measurements()
    stream = StreamingMotion(est)
    est.points.append(873)
    est.deltas.append((0.0,) * 4)
    assert stream.ready() == []
    track = stream.finish("a" * 64)
    assert stream.ready() == [(0, track.frames[0].sampling_affine)]


def test_streaming_motion_rejects_wrong_clocks_and_partial_measurements():
    est = _measurements()
    stream = StreamingMotion(est)
    est.points.append(4)
    with pytest.raises(ValueError, match="incomplete"):
        stream.ready()
    est.deltas.append((0.0,) * 4)
    assert stream.ready() == []
    est.points.append(4)
    est.deltas.append((0.0,) * 4)
    with pytest.raises(ValueError, match="invalid frame clock"):
        stream.ready()
    est.time_base = Fraction(1, 90_000)
    with pytest.raises(ValueError, match="invalid clock"):
        stream.finish("a" * 64)


def test_streaming_motion_detects_changed_measurements_at_finish():
    est = _measurements()
    stream = StreamingMotion(est)
    est.points.extend([0, 500, 1000])
    est.deltas.extend([(0.0,) * 4] * 3)
    assert len(stream.ready()) == 1
    est.deltas[1] = (1.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="streamed corrections differ"):
        stream.finish("a" * 64)


def test_streaming_motion_detects_clock_changes_even_on_a_steady_path():
    est = _measurements()
    stream = StreamingMotion(est)
    est.points.extend([81, 581, 1081])
    est.deltas.extend([(0.0,) * 4] * 3)
    assert len(stream.ready()) == 1
    est.points[1] += 1
    with pytest.raises(ValueError, match="clock changed"):
        stream.finish("a" * 64)


def test_streaming_motion_follows_real_consume_calls_on_synthetic_luma():
    est = MotionEstimator(
        np.zeros((10, 2)), MotionAnalysisConfig(native_luma=True), "synthetic"
    )
    stream = StreamingMotion(est)
    frame = av.VideoFrame(174, 96, "yuv420p")
    frame.time_base = Fraction(1, 90_000)
    plane = frame.planes[0]
    plane.update(np.random.default_rng(5).bytes(plane.buffer_size))
    clock = [900, 1000, 45_450, 90_899, 90_900, 121_000, 181_000]
    rows = []
    for i, pts in enumerate(clock):
        frame.pts = pts
        est.consume(frame, i)
        rows.extend(stream.ready())
    assert [i for i, _ in rows] == [0, 1, 2, 3, 4]
    result = stream.finish("f" * 64)
    rows.extend(stream.ready())
    assert [row.pts for row in result.frames] == clock
    assert [i for i, _ in rows] == list(range(len(clock)))
    assert stream.ready() == []
