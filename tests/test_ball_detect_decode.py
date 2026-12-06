"""ball_detect's decode thread: same detections as the serial loop, and its edge cases.

The reference is the serial loop ``detect_video_candidates`` ran before decoding
moved to its own thread: every frame decoded with the stream's default
threading and converted to BGR in the detection loop.
"""

import json
import os
import queue
import sys
import threading
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest

from tests.test_detector_seam import FIELD, TemporalSession
from video_grouper.inference import ball_detector
from video_grouper.inference.ball_detector import (
    DetectorConfig,
    DetectorFrame,
    HeatmapDetector,
    create_detector,
    decoded_frames,
)
from video_grouper.inference.yolo_detector import YoloBoxDetector


@pytest.fixture
def mock_ffmpeg():
    """Use the real PyAV decoder."""


def _reference_candidates(video_path, sess, polygon, **kw):
    """The serial decode loop as it was before the decode thread (rows only)."""
    cands = {}
    with av.open(str(video_path)) as container:
        vs = container.streams.video[0]
        fps = float(vs.average_rate) if vs.average_rate else 20.0
        config = DetectorConfig(
            polygon, vs.codec_context.width, vs.codec_context.height, **kw
        )
        detector = create_detector(sess, config)
        try:
            for idx, frame in enumerate(container.decode(video=0)):
                timestamp = frame.time if frame.time is not None else idx / fps
                rows = detector.detect(
                    DetectorFrame(frame.to_ndarray(format="bgr24"), idx, timestamp)
                )
                if config.sampled(idx):
                    cands[idx] = rows
        finally:
            detector.close()
    return cands


@pytest.fixture(scope="module", params=["ffv1", "libx264"])
def moving_ball_video(tmp_path_factory, request):
    """17 frames of a ball crossing the field, a different frame each time:
    lossless intra-only (ffv1), and inter-predicted (H.264, where frame threads
    decode frames in parallel)."""
    codec = request.param
    path = tmp_path_factory.mktemp("decode") / f"moving_{codec}.mkv"
    rng = np.random.default_rng(7)
    with av.open(str(path), "w") as container:
        stream = container.add_stream(codec, rate=20)
        stream.width, stream.height = 1920, 1200
        if codec == "ffv1":
            stream.pix_fmt = "bgr0"
        else:
            stream.pix_fmt = "yuv420p"
            stream.options = {"g": "8", "bf": "2", "threads": "1"}
        for i in range(17):
            bgr = np.full((1200, 1920, 3), 20, np.uint8)
            bgr[200:1100:7, ::5] = rng.integers(0, 40, (129, 384, 3), dtype=np.uint8)
            x = 300 + 70 * i
            bgr[598 + i % 3 : 604 + i % 3, x : x + 5] = [120, 200, 255]
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(bgr, format="bgr24")
            ):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


@pytest.mark.parametrize("stride", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("stabilize", [False, True])
def test_threaded_decode_matches_serial_loop(moving_ball_video, stride, stabilize):
    """Every plane of the stack moves the scores, so a frame stacked from the
    wrong pixels, or not read at all, changes the rows."""
    kw = {
        "stride": stride,
        "tile_w": 64,
        "overlap": 8,
        "target_width": 480,
        "far_margin": 8,
        "top_k": 5,
        "stabilize": stabilize,
    }
    expected = _reference_candidates(moving_ball_video, TemporalSession(), FIELD, **kw)
    rows, info = ball_detector.detect_video_candidates(
        moving_ball_video, TemporalSession(), FIELD, **kw
    )
    assert json.dumps(rows) == json.dumps(expected)
    assert sorted(rows) == list(range(0, 17, stride))
    assert any(rows.values())
    assert info["n_frames"] == 17


def test_only_frames_the_detector_reads_are_converted(moving_ball_video, monkeypatch):
    seen = []

    class Recorder:
        def __init__(self, inner):
            self.inner = inner

        def reads_pixels(self, index):
            return self.inner.reads_pixels(index)

        def detect(self, frame):
            seen.append((frame.index, frame.bgr is not None))
            return self.inner.detect(frame)

        def close(self):
            self.inner.close()

    real = ball_detector.create_detector
    monkeypatch.setattr(ball_detector, "create_detector", lambda *a: Recorder(real(*a)))
    ball_detector.detect_video_candidates(
        moving_ball_video, TemporalSession(), FIELD, stride=4, target_width=480
    )
    # A sampled frame stacks itself and the two before it; frame 1, 5, 9, 13 are
    # never read at stride 4.
    assert seen == [(i, i % 4 != 1) for i in range(17)]


def test_reads_pixels_per_detector():
    heat = HeatmapDetector(
        TemporalSession(), DetectorConfig(FIELD, 1920, 1200, stride=4, target_width=96)
    )
    assert [heat.reads_pixels(i) for i in range(9)] == [
        True,
        False,
        True,
        True,
        True,
        False,
        True,
        True,
        True,
    ]
    for stride in (1, 2, 3):
        heat.cfg = DetectorConfig(FIELD, 1920, 1200, stride=stride)
        assert all(heat.reads_pixels(i) for i in range(12))
    stabilized = HeatmapDetector(
        TemporalSession(),
        DetectorConfig(FIELD, 1920, 1200, stride=8, stabilize=True, target_width=96),
    )
    assert all(stabilized.reads_pixels(i) for i in range(16))

    yolo = object.__new__(YoloBoxDetector)
    yolo.cfg = DetectorConfig(FIELD, 1920, 1200, stride=4)
    assert [yolo.reads_pixels(i) for i in range(9)] == [i % 4 == 0 for i in range(9)]


@pytest.mark.parametrize("stabilize", [False, True])
def test_heatmap_refuses_a_frame_it_reads_without_pixels(stabilize):
    """The detector enforces its own contract: a frame it reads must carry pixels.
    With the stabilizer on that is every frame, sampled or not."""
    heat = HeatmapDetector(
        TemporalSession(),
        DetectorConfig(
            FIELD, 1920, 1200, stride=4, target_width=96, stabilize=stabilize
        ),
    )
    frame = np.zeros((1200, 1920, 3), np.uint8)
    heat.detect(DetectorFrame(frame, 0, 0.0))
    if stabilize:
        with pytest.raises(RuntimeError, match="needs its pixels"):
            heat.detect(DetectorFrame(None, 1, 0.05))
        return
    heat.detect(DetectorFrame(None, 1, 0.05))  # not read at stride 4
    with pytest.raises(RuntimeError, match="needs its pixels"):
        heat.detect(DetectorFrame(None, 2, 0.1))


@pytest.fixture(scope="module")
def gap_video(tmp_path_factory):
    """12 frames at 20 fps with a 2 s hole after frame 5 (a camera dropout):
    the detector restarts its history there."""
    path = tmp_path_factory.mktemp("gap") / "gap.mkv"
    rng = np.random.default_rng(11)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=20)
        stream.width, stream.height, stream.pix_fmt = 1920, 1200, "bgr0"
        stream.codec_context.time_base = Fraction(1, 20)
        for i in range(12):
            bgr = np.full((1200, 1920, 3), 20, np.uint8)
            bgr[200:1100:7, ::5] = rng.integers(0, 40, (129, 384, 3), dtype=np.uint8)
            x = 300 + 70 * i
            bgr[598:604, x : x + 5] = [120, 200, 255]
            frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
            frame.pts = i if i < 6 else i + 40
            frame.time_base = Fraction(1, 20)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(path)) as c:
        times = [f.time for f in c.decode(video=0)]
    assert times[6] - times[5] > 1.0  # the hole survived muxing
    return path


@pytest.mark.parametrize("stride", [3, 4, 5])
@pytest.mark.parametrize("stabilize", [False, True])
def test_threaded_decode_matches_serial_loop_across_a_gap(gap_video, stride, stabilize):
    kw = {
        "stride": stride,
        "tile_w": 64,
        "overlap": 8,
        "target_width": 480,
        "far_margin": 8,
        "top_k": 5,
        "stabilize": stabilize,
    }
    expected = _reference_candidates(gap_video, TemporalSession(), FIELD, **kw)
    rows, _ = ball_detector.detect_video_candidates(
        gap_video, TemporalSession(), FIELD, **kw
    )
    assert json.dumps(rows) == json.dumps(expected)
    assert any(rows.values())


class BrightestBoxSession:
    """A six-column box model whose one box sits on each tile's brightest pixel,
    scored by its brightness: any change in the pixels it is fed moves the rows."""

    def __init__(self):
        self.input = SimpleNamespace(
            name="images", shape=[1, 3, 640, 640], type="tensor(float)"
        )
        self.output = SimpleNamespace(
            name="output0", shape=[1, 1, 6], type="tensor(float)"
        )

    def get_modelmeta(self):
        return SimpleNamespace(
            custom_metadata_map={
                "task": "detect",
                "names": "{0: 'ball'}",
                "args": '{"nms": true}',
            }
        )

    def get_inputs(self):
        return [self.input]

    def get_outputs(self):
        return [self.output]

    def run(self, names, feed):
        tile = feed["images"][0].sum(axis=0)
        y, x = np.unravel_index(int(tile.argmax()), tile.shape)
        score = float(tile[y, x]) / 3
        return [np.array([[[x - 3, y - 3, x + 3, y + 3, score, 0]]], np.float32)]


@pytest.mark.parametrize("stride", [1, 4])
def test_box_detector_through_the_video_loop_matches_serial(moving_ball_video, stride):
    expected = _reference_candidates(
        moving_ball_video, BrightestBoxSession(), FIELD, stride=stride, threshold=0.1
    )
    rows, _ = ball_detector.detect_video_candidates(
        moving_ball_video, BrightestBoxSession(), FIELD, stride=stride, threshold=0.1
    )
    assert json.dumps(rows) == json.dumps(expected)
    assert sorted(rows) == list(range(0, 17, stride))
    assert any(rows.values())


# --- decoded_frames edge cases, against a stand-in container -----------------


class FakeFrame:
    def __init__(self, index, fail_convert=False, untimed=False):
        self.index = index
        self.time = None if untimed else index / 20
        self.fail_convert = fail_convert

    def to_ndarray(self, format):
        assert format == "bgr24"
        if self.fail_convert:
            raise ValueError(f"cannot convert frame {self.index}")
        return np.full((2, 2, 3), self.index % 256, np.uint8)


class FakeContainer:
    """Yields ``n`` frames (``None`` = without end); ``fail_at`` raises from the
    decoder at that index, ``bad_convert`` makes that frame's conversion fail,
    frames in ``untimed`` have no presentation time."""

    def __init__(self, n=None, fail_at=None, bad_convert=None, untimed=()):
        self.n = n
        self.fail_at = fail_at
        self.bad_convert = bad_convert
        self.untimed = set(untimed)
        self.decoded = 0

    def decode(self, video=0):
        i = 0
        while self.n is None or i < self.n:
            if i == self.fail_at:
                raise av.InvalidDataError(1094995529, "Invalid data found", "x")
            self.decoded += 1
            yield FakeFrame(
                i, fail_convert=i == self.bad_convert, untimed=i in self.untimed
            )
            i += 1


def _decode_threads():
    return [t for t in threading.enumerate() if t.name == "ball-detect-decode"]


def test_decoded_frames_to_end_of_file():
    frames = list(decoded_frames(FakeContainer(6), lambda i: i % 2 == 0, 20.0))
    assert [f.index for f in frames] == list(range(6))
    assert [f.timestamp for f in frames] == [i / 20 for i in range(6)]
    assert [f.bgr is not None for f in frames] == [i % 2 == 0 for i in range(6)]
    assert frames[4].bgr is not None and frames[4].bgr[0, 0, 0] == 4
    assert not _decode_threads()


def test_decoded_frames_empty_stream():
    assert list(decoded_frames(FakeContainer(0), lambda i: True, 20.0)) == []
    assert not _decode_threads()


def test_decode_error_is_raised_after_the_frames_before_it():
    got = []
    with pytest.raises(av.InvalidDataError):
        for frame in decoded_frames(FakeContainer(10, fail_at=3), lambda i: True, 20):
            got.append(frame.index)
    assert got == [0, 1, 2]
    assert not _decode_threads()


def test_conversion_error_is_raised_in_the_caller():
    got = []
    container = FakeContainer(10, bad_convert=2)
    with pytest.raises(ValueError, match="cannot convert frame 2"):
        for frame in decoded_frames(container, lambda i: True, 20):
            got.append(frame.index)
    assert got == [0, 1]
    assert not _decode_threads()


def test_unread_frame_is_never_converted():
    # Frame 2's conversion would fail, but the detector does not read it.
    frames = list(
        decoded_frames(FakeContainer(4, bad_convert=2), lambda i: i != 2, 20.0)
    )
    assert [f.bgr is None for f in frames] == [False, False, True, False]


def test_read_ahead_must_hold_a_frame():
    with pytest.raises(ValueError, match="at least 1"):
        next(decoded_frames(FakeContainer(3), lambda i: True, 20.0, queue_frames=0))
    assert not _decode_threads()


@pytest.fixture
def put_blocked(monkeypatch):
    """An event set the first time the decode thread finds the queue full, so a
    test waits for that state instead of sleeping."""
    blocked = threading.Event()

    class WatchedQueue(queue.Queue):
        def put(self, item, block=True, timeout=None):
            try:
                super().put(item, block, timeout)
            except queue.Full:
                blocked.set()
                raise

    monkeypatch.setattr(
        ball_detector,
        "queue",
        SimpleNamespace(Queue=WatchedQueue, Full=queue.Full, Empty=queue.Empty),
    )
    return blocked


def test_read_ahead_is_bounded(put_blocked):
    container = FakeContainer()  # endless
    frames = decoded_frames(container, lambda i: True, 20.0, queue_frames=3)
    assert next(frames).index == 0
    assert put_blocked.wait(10), "the decoder never waited for room"
    # 1 handed out + 3 queued + 1 decoded and waiting for room.
    assert container.decoded == 5
    frames.close()
    assert not _decode_threads()


def test_closing_early_stops_the_decoder():
    container = FakeContainer()  # endless: only a stop ends it
    frames = decoded_frames(container, lambda i: True, 20.0)
    for frame in frames:
        if frame.index == 2:
            break
    frames.close()
    # close() returned, so the thread has been joined: nothing decodes any more.
    assert not _decode_threads()


def test_close_never_starts_another_read(monkeypatch):
    """A stop that arrives just after the decoder queued a frame is seen before
    its next read: closing never starts a new read of the file."""
    events = []

    class CapturedEvent(threading.Event):
        def __init__(self):
            super().__init__()
            events.append(self)

    class StopAfterSecondPut(queue.Queue):
        def put(self, item, block=True, timeout=None):
            super().put(item, block, timeout)
            if getattr(item, "index", None) == 1:
                events[0].set()  # close() lands right after this put

    monkeypatch.setattr(
        ball_detector,
        "threading",
        SimpleNamespace(Event=CapturedEvent, Thread=threading.Thread),
    )
    monkeypatch.setattr(
        ball_detector,
        "queue",
        SimpleNamespace(Queue=StopAfterSecondPut, Full=queue.Full, Empty=queue.Empty),
    )

    class Counting(FakeContainer):
        reads_after_stop = 0

        def decode(self, video=0):
            for frame in super().decode(video):
                self.reads_after_stop += int(events[0].is_set())
                yield frame

    container = Counting()  # endless
    frames = decoded_frames(container, lambda i: True, 20.0)
    assert next(frames).index == 0
    assert events[0].wait(10), "frame 1 was never queued"
    frames.close()
    assert container.decoded == 2
    assert container.reads_after_stop == 0
    assert not _decode_threads()


class ProviderSession:
    def __init__(self, *providers):
        self.providers = list(providers)

    def get_providers(self):
        return self.providers


CPU_ONLY = ProviderSession("CPUExecutionProvider")
DML = ProviderSession("DmlExecutionProvider", "CPUExecutionProvider")
CUDA = ProviderSession("CUDAExecutionProvider", "CPUExecutionProvider")


@pytest.mark.parametrize(
    ("session", "cpus", "threads"),
    [
        (CPU_ONLY, 32, 4),
        (CPU_ONLY, 8, 4),
        (CPU_ONLY, 6, 3),
        (CPU_ONLY, 1, 1),
        (CPU_ONLY, None, 1),
        (None, 32, 4),  # a test double with no providers counts as the CPU
        (DML, 32, 8),
        (CUDA, 32, 8),
        (DML, 6, 6),
        (DML, None, 1),
    ],
)
def test_decode_thread_count(monkeypatch, session, cpus, threads):
    monkeypatch.setattr(ball_detector.os, "cpu_count", lambda: cpus)
    assert ball_detector.decode_thread_count(session) == threads


def test_detection_decode_uses_capped_frame_threads(moving_ball_video, monkeypatch):
    monkeypatch.setattr(ball_detector.os, "cpu_count", lambda: 32)
    seen = {}

    def spy(container, reads_pixels, fps, **kw):
        stream = container.streams.video[0]
        seen["type"], seen["count"] = str(stream.thread_type), stream.thread_count
        yield from ()

    monkeypatch.setattr(ball_detector, "decoded_frames", spy)
    ball_detector.detect_video_candidates(
        moving_ball_video, TemporalSession(), FIELD, stride=4, target_width=480
    )
    assert "AUTO" in seen["type"]
    assert seen["count"] == 4  # the test session has no GPU provider

    class DmlSession(TemporalSession):
        def get_providers(self):
            return ["DmlExecutionProvider", "CPUExecutionProvider"]

    ball_detector.detect_video_candidates(
        moving_ball_video, DmlSession(), FIELD, stride=4, target_width=480
    )
    assert seen["count"] == 8


def test_configured_decode_threads_override_the_automatic_count(
    moving_ball_video, monkeypatch
):
    seen = {}

    def spy(container, reads_pixels, fps, **kw):
        seen["count"] = container.streams.video[0].thread_count
        yield from ()

    monkeypatch.setattr(ball_detector, "decoded_frames", spy)
    ball_detector.detect_video_candidates(
        moving_ball_video,
        TemporalSession(),
        FIELD,
        stride=4,
        target_width=480,
        decode_threads=6,
    )
    assert seen["count"] == 6


def test_decode_threads_config_reaches_the_detector_and_refuses_negatives(
    tmp_path, monkeypatch
):
    from pydantic import ValidationError

    from video_grouper.pipeline.steps import ball_detect

    with pytest.raises(ValidationError):
        ball_detect.BallDetectStepConfig(decode_threads=-1)
    seen = {}

    def fake_detect(path, session, polygon, **kw):
        seen["decode_threads"] = kw["decode_threads"]
        return {0: []}, {
            "src_w": 1920,
            "src_h": 1200,
            "fps": 20.0,
            "n_frames": 1,
            "timing": {"fps_assumed": False, "frames_with_estimated_time": 0},
        }

    monkeypatch.setattr(ball_detect, "detect_video_candidates", fake_detect)
    ball_detect._run_detection_with_session(
        "game.mp4",
        str(tmp_path / "detections.json"),
        TemporalSession(),
        FIELD,
        ball_detect.BallDetectStepConfig(decode_threads=3),
    )
    assert seen["decode_threads"] == 3


def test_cleanup_survives_an_interrupt_at_stop(monkeypatch):
    """An interrupt while closing (here, inside stop.set()) still stops and
    joins the decoder before close() returns, and is raised after."""

    class InterruptedOnce(threading.Event):
        fired = False

        def set(self):
            if not InterruptedOnce.fired:
                InterruptedOnce.fired = True
                raise KeyboardInterrupt
            super().set()

    monkeypatch.setattr(
        ball_detector,
        "threading",
        SimpleNamespace(Event=InterruptedOnce, Thread=threading.Thread),
    )
    frames = decoded_frames(FakeContainer(), lambda i: True, 20.0)  # endless
    assert next(frames).index == 0
    with pytest.raises(KeyboardInterrupt):
        frames.close()
    assert InterruptedOnce.fired
    assert not _decode_threads()


def test_frames_without_a_timestamp_are_flagged():
    frames = list(decoded_frames(FakeContainer(5, untimed={1, 3}), lambda i: True, 25))
    assert [f.estimated_time for f in frames] == [False, True, False, True, False]
    assert frames[1].timestamp == 1 / 25 and frames[3].timestamp == 3 / 25


def test_estimated_timing_is_recorded_in_the_artifact(
    moving_ball_video, tmp_path, monkeypatch
):
    """Damaged camera files are processed; how much timing was estimated goes
    into the candidates artifact so a consumer can refuse it."""
    from video_grouper.pipeline.steps.ball_detect import (
        BallDetectStepConfig,
        _run_detection_with_session,
    )

    real_open = av.open

    class NoRate:
        """The real stream, reporting no frame rate."""

        def __init__(self, stream):
            object.__setattr__(self, "_s", stream)

        average_rate = None

        def __getattr__(self, name):
            return getattr(self._s, name)

        def __setattr__(self, name, value):
            setattr(self._s, name, value)

    class Container:
        def __init__(self, path):
            self._c = real_open(path)
            self.streams = SimpleNamespace(video=[NoRate(self._c.streams.video[0])])

        def decode(self, video=0):
            for i, frame in enumerate(self._c.decode(video=video)):
                if i in (2, 3, 7):
                    frame.pts = None  # no presentation time
                yield frame

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._c.close()

    monkeypatch.setattr(av, "open", Container)
    out = tmp_path / "detections.json"
    cfg = BallDetectStepConfig(detect_frame_interval=4, detect_target_width=480)
    _run_detection_with_session(
        str(moving_ball_video), str(out), TemporalSession(), FIELD, cfg
    )
    artifact = json.loads(out.read_text())
    assert artifact["timing"] == {"fps_assumed": True, "frames_with_estimated_time": 3}
    assert artifact["fps"] == 20.0
    assert artifact["n_frames"] == 17


def test_detector_failure_stops_the_decode_thread(moving_ball_video, monkeypatch):
    class Failing:
        def reads_pixels(self, index):
            return True

        def detect(self, frame):
            if frame.index == 1:
                raise ValueError("inference failure")
            return []

        def close(self):
            pass

    monkeypatch.setattr(ball_detector, "create_detector", lambda *a: Failing())
    with pytest.raises(ValueError, match="inference failure"):
        ball_detector.detect_video_candidates(
            moving_ball_video, TemporalSession(), FIELD, stride=1
        )
    assert not _decode_threads()


@pytest.fixture(scope="module")
def h264_clip(tmp_path_factory):
    src = tmp_path_factory.mktemp("damage") / "clip.mp4"
    rng = np.random.default_rng(3)
    with av.open(str(src), "w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
        # One encoder thread: the same bitstream, so the same damage, everywhere.
        stream.options = {"g": "10", "threads": "1"}
        for i in range(40):
            bgr = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
            bgr[100:140, 10 * i : 10 * i + 40] = 255
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(bgr, format="bgr24")
            ):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return src


def _decode_all(path, threaded):
    """([(presentation time, BGR)] decoded, the FFmpeg error type that ended
    decoding or None)."""
    out = []
    try:
        with av.open(str(path)) as c:
            if not threaded:
                for f in c.decode(video=0):
                    out.append((f.time, f.to_ndarray(format="bgr24")))
                return out, None
            c.streams.video[0].thread_type = "AUTO"
            c.streams.video[0].thread_count = ball_detector.decode_thread_count()
            frames = decoded_frames(c, lambda i: True, 20.0)
            try:
                for f in frames:
                    out.append((f.timestamp, f.bgr))
            finally:
                frames.close()
    except av.FFmpegError as e:
        return out, type(e)
    return out, None


@pytest.mark.parametrize(
    ("offset", "length", "fails"),
    [
        (0.5, 20000, True),  # the decoder rejects a packet: the step fails
        (0.7, 20000, True),  # ... after fewer frames with frame threads
        (0.3, 50, False),  # the decoder conceals the damage and carries on
    ],
)
def test_damaged_file_decodes_the_same_as_the_serial_loop(
    h264_clip, tmp_path, offset, length, fails
):
    """Bytes zeroed mid-stream. The threaded decode ends with the same error,
    if any, and yields the same frames, or (after an error) the first of them.
    Every frame the damage does not reach has the same pixels. A frame the
    decoder had to conceal, and frames predicted from it, can differ: with
    frame threads FFmpeg fills the damaged area from different data."""
    clean, _ = _decode_all(h264_clip, threaded=False)
    data = bytearray(h264_clip.read_bytes())
    at = int(len(data) * offset)
    data[at : at + length] = bytes(length)
    damaged = tmp_path / "damaged.mp4"
    damaged.write_bytes(bytes(data))

    serial, serial_error = _decode_all(damaged, threaded=False)
    threaded, threaded_error = _decode_all(damaged, threaded=True)
    assert (serial_error is not None) == fails
    assert threaded_error == serial_error
    # Same frames, matched by presentation time, not by position. A read
    # error can end a frame-threaded decode a few frames sooner.
    times = [t for t, _ in serial]
    assert [t for t, _ in threaded] == times[: len(threaded)]
    if not fails:
        assert len(threaded) == len(serial)
    by_time = dict(clean)
    concealed = {
        t for t, x in serial if t not in by_time or not np.array_equal(x, by_time[t])
    }
    differ = {
        t
        for (t, x), (_, y) in zip(serial, threaded, strict=False)
        if not np.array_equal(x, y)
    }
    assert differ <= concealed
    # The damage is real: it ends decoding early, or changes a frame.
    assert len(serial) < len(clean) or concealed


# --- a real clip and a real model (run on a machine that has them) -----------

REAL_CLIP = os.environ.get("SOCCER_CAM_DETECT_CLIP")
REAL_MODEL = os.environ.get("SOCCER_CAM_DETECT_MODEL")
REAL_POLYGON = os.environ.get("SOCCER_CAM_DETECT_POLYGON")

# conftest stubs onnxruntime for the whole test process (its DLLs collide with
# PyQt's on Windows), so the real model runs in a clean interpreter.
_REAL_RUN = """
import hashlib, json, os, sys
from pathlib import Path
import numpy as np
from tests.test_ball_detect_decode import _reference_candidates
from video_grouper.inference import ball_detector

clip, model, polygon_path = sys.argv[1:4]
kw = {"stride": int(os.environ.get("SOCCER_CAM_DETECT_STRIDE", "4"))}
if os.environ.get("SOCCER_CAM_DETECT_TILE_W"):
    kw["tile_w"] = int(os.environ["SOCCER_CAM_DETECT_TILE_W"])
    kw["overlap"] = min(256, kw["tile_w"] // 4)
if os.environ.get("SOCCER_CAM_DETECT_TARGET_W"):
    kw["target_width"] = int(os.environ["SOCCER_CAM_DETECT_TARGET_W"])
polygon = np.asarray(json.loads(Path(polygon_path).read_text())["polygon"], float)
session = ball_detector.create_session(Path(model), use_gpu=True)
old = json.dumps(_reference_candidates(clip, session, polygon, **kw), sort_keys=True)
rows, _ = ball_detector.detect_video_candidates(Path(clip), session, polygon, **kw)
new = json.dumps(rows, sort_keys=True)
print(json.dumps({
    "old_sha256": hashlib.sha256(old.encode()).hexdigest(),
    "new_sha256": hashlib.sha256(new.encode()).hexdigest(),
    "identical": old == new,
    "frames": len(rows),
    "candidates": sum(len(r) for r in rows.values()),
    **kw,
}))
"""


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.skipif(
    not (REAL_CLIP and REAL_MODEL and REAL_POLYGON),
    reason="set SOCCER_CAM_DETECT_CLIP, _MODEL and _POLYGON (field polygon JSON)",
)
def test_real_clip_detections_byte_identical():
    """A short real camera clip through a real detector: the candidates the
    threaded path returns serialize to the same bytes as the serial loop's.
    Optional, the same for both paths: SOCCER_CAM_DETECT_STRIDE (default 4),
    SOCCER_CAM_DETECT_TILE_W and SOCCER_CAM_DETECT_TARGET_W (a smaller tile or
    band, for a machine where the model runs on the CPU)."""
    import subprocess

    assert REAL_CLIP and REAL_MODEL and REAL_POLYGON
    root = Path(__file__).resolve().parent.parent
    done = subprocess.run(
        [sys.executable, "-c", _REAL_RUN, REAL_CLIP, REAL_MODEL, REAL_POLYGON],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    result = json.loads(done.stdout.strip().splitlines()[-1])
    print(result)
    assert result["identical"], result
    assert result["candidates"] > 0, result
