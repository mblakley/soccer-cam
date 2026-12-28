"""ball_detect's decode thread: same detections as the serial loop, and its edge cases.

The reference is the serial loop ``detect_video_candidates`` ran before decoding
moved to its own thread: every frame decoded with the stream's default
threading and converted to BGR in the detection loop.
"""

import contextlib
import json
import os
import queue
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest

from tests import intel_stand_in
from tests.test_detector_seam import FIELD, TemporalSession
from video_grouper.inference import ball_detector
from video_grouper.inference.ball_detector import (
    DetectorConfig,
    DetectorFrame,
    HeatmapDetector,
    create_detector,
    decoded_frames,
    inline_frames,
)
from video_grouper.inference.box_query_checkpoint import BoxQueryCheckpointRequest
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


# 0: the serial decode the CPU gets; 4: decoding ahead on a thread.
DECODE_MODES = pytest.mark.parametrize(
    "decode_threads", [0, 4], ids=["inline", "threaded"]
)


@DECODE_MODES
@pytest.mark.parametrize("stride", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("stabilize", [False, True])
def test_decode_matches_serial_loop(
    moving_ball_video, stride, stabilize, decode_threads
):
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
        moving_ball_video, TemporalSession(), FIELD, decode_threads=decode_threads, **kw
    )
    assert json.dumps(rows) == json.dumps(expected)
    assert sorted(rows) == list(range(0, 17, stride))
    assert any(rows.values())
    assert info["n_frames"] == 17


@DECODE_MODES
def test_position_in_the_video_is_reported_after_every_sample(
    moving_ball_video, decode_threads
):
    seen: list[tuple[int, int, int]] = []
    ball_detector.detect_video_candidates(
        moving_ball_video,
        TemporalSession(),
        FIELD,
        stride=4,
        target_width=480,
        decode_threads=decode_threads,
        on_position=lambda *position: seen.append(position),
    )
    assert seen == [(n, 17, 0) for n in (1, 5, 9, 13, 17)]


@DECODE_MODES
def test_nonzero_sample_phase_keeps_native_frames_on_the_reference_grid(
    moving_ball_video, decode_threads
):
    options = {"stride": 4, "sample_phase": 1, "target_width": 480}
    expected = _reference_candidates(
        moving_ball_video, TemporalSession(), FIELD, **options
    )
    sampled = []
    rows, _ = ball_detector.detect_video_candidates(
        moving_ball_video,
        TemporalSession(),
        FIELD,
        decode_threads=decode_threads,
        on_sampled_frame=lambda frame: sampled.append(frame.index),
        **options,
    )
    assert list(rows) == sampled == [1, 5, 9, 13]
    assert rows == expected


@DECODE_MODES
def test_only_frames_the_detector_reads_are_converted(
    moving_ball_video, monkeypatch, decode_threads
):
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
        moving_ball_video,
        TemporalSession(),
        FIELD,
        stride=4,
        target_width=480,
        decode_threads=decode_threads,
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


@DECODE_MODES
@pytest.mark.parametrize("stride", [3, 4, 5])
@pytest.mark.parametrize("stabilize", [False, True])
def test_decode_matches_serial_loop_across_a_gap(
    gap_video, stride, stabilize, decode_threads
):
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
        gap_video, TemporalSession(), FIELD, decode_threads=decode_threads, **kw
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


@DECODE_MODES
@pytest.mark.parametrize("stride", [1, 4])
def test_box_detector_through_the_video_loop_matches_serial(
    moving_ball_video, stride, decode_threads
):
    expected = _reference_candidates(
        moving_ball_video, BrightestBoxSession(), FIELD, stride=stride, threshold=0.1
    )
    rows, _ = ball_detector.detect_video_candidates(
        moving_ball_video,
        BrightestBoxSession(),
        FIELD,
        stride=stride,
        threshold=0.1,
        decode_threads=decode_threads,
    )
    assert json.dumps(rows) == json.dumps(expected)
    assert sorted(rows) == list(range(0, 17, stride))
    assert any(rows.values())


def test_checkpoint_pins_the_threaded_decoder_to_the_hashed_source(
    moving_ball_video, tmp_path, monkeypatch
):
    from tests.test_detr_detector import ContentSession

    source = tmp_path / "native.mkv"
    data = moving_ball_video.read_bytes()
    source.write_bytes(data)
    original = ball_detector.create_detector

    class Session(ContentSession):
        def get_provider_options(self):
            return {}

    def replace_before_decode(*args):
        detector = original(*args)
        with source.open("ab") as file:
            file.write(b"changed after source hash")
        return detector

    checkpoint_dir = tmp_path / "checkpoint"
    request = BoxQueryCheckpointRequest(checkpoint_dir, "settings", "model", dict)
    monkeypatch.setattr(ball_detector.ort, "__version__", "fixture", raising=False)
    monkeypatch.setattr(ball_detector, "create_detector", replace_before_decode)
    with pytest.raises(RuntimeError, match="source changed before decode"):
        ball_detector.detect_video_candidates(
            source,
            Session(),
            FIELD,
            bind_input=True,
            decode_threads=2,
            box_query_checkpoint=request,
        )
    assert not checkpoint_dir.exists()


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
        self.closed_by: list[str] = []

    def close(self):
        self.closed_by.append(threading.current_thread().name)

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


def _wait_for_decode_threads():
    for t in _decode_threads():
        t.join(10)
    assert not _decode_threads()


def test_decoded_frames_to_end_of_file():
    container = FakeContainer(6)
    frames = list(decoded_frames(lambda: container, lambda i: i % 2 == 0, 20.0))
    assert container.closed_by == ["ball-detect-decode"]
    assert [f.index for f in frames] == list(range(6))
    assert [f.timestamp for f in frames] == [i / 20 for i in range(6)]
    assert [f.bgr is not None for f in frames] == [i % 2 == 0 for i in range(6)]
    assert frames[4].bgr is not None and frames[4].bgr[0, 0, 0] == 4
    assert not _decode_threads()


def test_decoded_frames_empty_stream():
    assert list(decoded_frames(lambda: FakeContainer(0), lambda i: True, 20.0)) == []
    assert not _decode_threads()


def test_decode_error_is_raised_after_the_frames_before_it():
    got = []
    with pytest.raises(av.InvalidDataError):
        for frame in decoded_frames(
            lambda: FakeContainer(10, fail_at=3), lambda i: True, 20
        ):
            got.append(frame.index)
    assert got == [0, 1, 2]
    assert not _decode_threads()


def test_conversion_error_is_raised_in_the_caller():
    got = []
    container = FakeContainer(10, bad_convert=2)
    with pytest.raises(ValueError, match="cannot convert frame 2"):
        for frame in decoded_frames(lambda: container, lambda i: True, 20):
            got.append(frame.index)
    assert got == [0, 1]
    assert container.closed_by == ["ball-detect-decode"]
    assert not _decode_threads()


def test_an_error_opening_the_video_is_raised_in_the_caller():
    def cannot_open():
        raise FileNotFoundError("no such recording")

    with pytest.raises(FileNotFoundError, match="no such recording"):
        next(decoded_frames(cannot_open, lambda i: True, 20.0))
    assert not _decode_threads()


def test_unread_frame_is_never_converted():
    # Frame 2's conversion would fail, but the detector does not read it.
    frames = list(
        decoded_frames(lambda: FakeContainer(4, bad_convert=2), lambda i: i != 2, 20.0)
    )
    assert [f.bgr is None for f in frames] == [False, False, True, False]


def test_read_ahead_must_hold_a_frame():
    with pytest.raises(ValueError, match="at least 1"):
        next(
            decoded_frames(
                lambda: FakeContainer(3), lambda i: True, 20.0, queue_frames=0
            )
        )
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
    frames = decoded_frames(lambda: container, lambda i: True, 20.0, queue_frames=3)
    assert next(frames).index == 0
    assert put_blocked.wait(10), "the decoder never waited for room"
    # 1 handed out + 3 queued + 1 decoded and waiting for room.
    assert container.decoded == 5
    frames.close()
    assert not _decode_threads()


def test_closing_early_stops_the_decoder():
    container = FakeContainer()  # endless: only a stop ends it
    frames = decoded_frames(lambda: container, lambda i: True, 20.0)
    for frame in frames:
        if frame.index == 2:
            break
    frames.close()
    # close() returned, so the thread has been joined: nothing decodes any more.
    assert not _decode_threads()
    assert container.closed_by == ["ball-detect-decode"]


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
        SimpleNamespace(
            Event=CapturedEvent,
            Thread=threading.Thread,
            current_thread=threading.current_thread,
        ),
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
    frames = decoded_frames(lambda: container, lambda i: True, 20.0)
    assert next(frames).index == 0
    assert events[0].wait(10), "frame 1 was never queued"
    frames.close()
    assert container.decoded == 2
    assert container.reads_after_stop == 0
    assert not _decode_threads()


class ProviderSession(TemporalSession):
    def __init__(self, *providers):
        super().__init__()
        self.providers = list(providers)

    def get_providers(self):
        return self.providers


@pytest.mark.parametrize(
    ("providers", "gpu"),
    [
        (["DmlExecutionProvider", "CPUExecutionProvider"], True),
        (["CUDAExecutionProvider", "CPUExecutionProvider"], True),
        (["CPUExecutionProvider"], False),
        ([], False),
    ],
)
def test_runs_on_gpu(providers, gpu):
    assert ball_detector.runs_on_gpu(ProviderSession(*providers)) is gpu
    assert ball_detector.runs_on_gpu(object()) is False  # no providers: a test double


@pytest.mark.parametrize(
    ("cpus", "threads"), [(32, 8), (8, 8), (6, 6), (1, 1), (None, 1)]
)
def test_decode_thread_count(monkeypatch, cpus, threads):
    monkeypatch.setattr(ball_detector.os, "cpu_count", lambda: cpus)
    assert ball_detector.decode_thread_count() == threads


def _spy_on_decode(monkeypatch):
    """Record, per thread, the decoder threading each decode runs with."""
    seen = {}
    real_inline = inline_frames

    def inline(container, reads_pixels, fps, on_native_frame=None, *args, **kwargs):
        stream = container.streams.video[0]
        on_decode_thread = threading.current_thread().name == "ball-detect-decode"
        key = "threaded" if on_decode_thread else "inline"
        seen[key] = (str(stream.thread_type), stream.thread_count)
        yield from real_inline(
            container, reads_pixels, fps, on_native_frame, *args, **kwargs
        )

    monkeypatch.setattr(ball_detector, "inline_frames", inline)
    return seen


def test_gpu_inference_decodes_ahead_with_capped_frame_threads(
    moving_ball_video, monkeypatch
):
    monkeypatch.setattr(ball_detector.os, "cpu_count", lambda: 32)
    seen = _spy_on_decode(monkeypatch)
    session = ProviderSession("DmlExecutionProvider", "CPUExecutionProvider")
    ball_detector.detect_video_candidates(
        moving_ball_video, session, FIELD, stride=4, target_width=480
    )
    assert "inline" not in seen
    assert "AUTO" in seen["threaded"][0]
    assert seen["threaded"][1] == 8


def test_cpu_inference_decodes_serially_as_before(moving_ball_video, monkeypatch):
    """Decoding ahead fills the gaps CPU inference leaves the PC's other apps,
    so the CPU keeps the serial decode and the decoder's default threading."""
    seen = _spy_on_decode(monkeypatch)
    session = ProviderSession("CPUExecutionProvider")
    ball_detector.detect_video_candidates(
        moving_ball_video, session, FIELD, stride=4, target_width=480
    )
    assert "threaded" not in seen
    assert "AUTO" not in seen["inline"][0]


def test_configured_decode_threads_decode_ahead_on_any_provider(
    moving_ball_video, monkeypatch
):
    seen = _spy_on_decode(monkeypatch)
    ball_detector.detect_video_candidates(
        moving_ball_video,
        ProviderSession("CPUExecutionProvider"),
        FIELD,
        stride=4,
        target_width=480,
        decode_threads=6,
    )
    assert "inline" not in seen
    assert seen["threaded"][1] == 6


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


@pytest.mark.parametrize("where", ["stop", "drain", "join"])
def test_an_interrupt_while_closing_leaves_no_open_file(monkeypatch, where):
    """An interrupt at any point of close(): the thread still ends and closes
    its own file, which nothing else ever closes; the interrupt is raised."""
    import gc

    container = FakeContainer()  # endless: only a stop ends it
    frames = decoded_frames(lambda: container, lambda i: True, 20.0)
    assert next(frames).index == 0

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    target = {"stop": frames._stop, "drain": frames._queue, "join": frames._thread}
    name = {"stop": "set", "drain": "get_nowait", "join": "join"}[where]
    monkeypatch.setattr(target[where], name, interrupt)
    with pytest.raises(KeyboardInterrupt):
        frames.close()
    monkeypatch.undo()  # the real join again, for the wait below
    del frames  # an interrupt before the stop: dropping the decoder stops it
    gc.collect()
    _wait_for_decode_threads()
    assert container.closed_by == ["ball-detect-decode"]


def test_an_interrupt_before_cleanup_leaves_no_open_file(
    moving_ball_video, monkeypatch
):
    """An interrupt as ``closing.__exit__`` begins, while a detector error is
    unwinding, so close() is never called: the decode thread still stops and
    closes the file it opened, and only that thread closes it."""
    import gc

    containers = []
    real_open = av.open

    class Watched:
        def __init__(self, path):
            self._c = real_open(path)
            self.streams = self._c.streams
            self.closed_by: list[str] = []
            self.decoded = False
            containers.append(self)

        def decode(self, *a, **kw):
            self.decoded = True
            return self._c.decode(*a, **kw)

        def close(self):
            self.closed_by.append(threading.current_thread().name)
            self._c.close()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

    class InterruptedClosing:
        def __init__(self, thing):
            self.thing = thing

        def __enter__(self):
            return self.thing

        def __exit__(self, *exc):
            raise KeyboardInterrupt  # before close() is ever called

    class FailsMidVideo:
        """A detector error while the decode thread is still reading ahead."""

        def reads_pixels(self, index):
            return True

        def detect(self, frame):
            if frame.index == 1:
                raise ValueError("inference failure")
            return []

        def close(self):
            pass

    monkeypatch.setattr(av, "open", Watched)
    monkeypatch.setattr(ball_detector, "create_detector", lambda *a: FailsMidVideo())
    monkeypatch.setattr(
        ball_detector, "contextlib", SimpleNamespace(closing=InterruptedClosing)
    )
    with pytest.raises(KeyboardInterrupt):
        ball_detector.detect_video_candidates(
            moving_ball_video,
            TemporalSession(),
            FIELD,
            stride=4,
            target_width=480,
            decode_threads=4,
        )
    gc.collect()
    _wait_for_decode_threads()
    decoding = [c for c in containers if c.decoded]
    assert len(decoding) == 1
    assert decoding[0].closed_by == ["ball-detect-decode"]


def test_a_decoder_freed_by_garbage_collection_on_its_own_thread_stops(
    monkeypatch,
):
    """A decoder dropped without close(), in a reference cycle, collected on
    the decode thread while it holds the queue's lock: it is only told to stop,
    so nothing waits for itself or takes the lock again."""
    import gc

    stopped_in_put = []

    class CollectsWhilePutting(queue.Queue):
        def _put(self, item):  # called with the queue's lock held
            if getattr(item, "index", None) == 1:
                gc.collect()
                stopped_in_put.append(stop.is_set())
            super()._put(item)

    monkeypatch.setattr(
        ball_detector,
        "queue",
        SimpleNamespace(Queue=CollectsWhilePutting, Full=queue.Full, Empty=queue.Empty),
    )
    dropped = threading.Event()
    waited = []

    class WaitsForTheDrop(FakeContainer):
        def decode(self, video=0):
            for frame in super().decode(video):
                if frame.index == 1:
                    waited.append(dropped.wait(10))  # queued after the drop
                yield frame

    container = WaitsForTheDrop()  # endless: only a stop ends it
    frames = decoded_frames(lambda: container, lambda i: True, 20.0)
    assert next(frames).index == 0
    stop = frames._stop
    frames.cycle = frames  # only the collector can free it
    was_enabled = gc.isenabled()
    gc.disable()  # so the only collection is the one inside _put
    try:
        del frames
        assert not stop.is_set()
        dropped.set()
        _wait_for_decode_threads()
    finally:
        if was_enabled:
            gc.enable()
    assert waited == [True]
    assert stopped_in_put == [True]  # freed, and stopped, inside _put
    assert container.closed_by == ["ball-detect-decode"]


def test_an_abandoned_decoder_gives_up_and_closes_its_file(monkeypatch):
    """A caller that stops reading without closing, and keeps the decoder alive
    (an interrupt kept in the process): the thread waits for room for at most
    NO_PROGRESS_SECONDS, then closes its file; the caller learns why."""
    monkeypatch.setattr(ball_detector, "NO_PROGRESS_SECONDS", 0.3)
    container = FakeContainer()  # endless: only a stop ends it
    frames = decoded_frames(lambda: container, lambda i: True, 20.0, queue_frames=2)
    _wait_for_decode_threads()  # nothing reads: it fills the queue, then gives up
    assert container.closed_by == ["ball-detect-decode"]
    assert [next(frames).index for _ in range(2)] == [0, 1]
    with pytest.raises(RuntimeError, match="stopped early") as raised:
        next(frames)
    assert isinstance(raised.value.__cause__, TimeoutError)


@pytest.mark.parametrize("fail_at", [None, 2])
def test_the_end_or_the_error_waits_past_the_no_progress_bound(monkeypatch, fail_at):
    """A caller paused longer than the bound after the last frame still gets a
    clean end, or the decode error itself (so corruption handling sees it)."""
    monkeypatch.setattr(ball_detector, "NO_PROGRESS_SECONDS", 0.2)
    past_the_bound = threading.Event()
    first_try: list[float] = []

    class WatchesTheLastPut(queue.Queue):
        """Sets ``past_the_bound`` once the end or the error has waited for
        room longer than the bound."""

        def put(self, item, block=True, timeout=None):
            try:
                super().put(item, block, timeout)
            except queue.Full:
                last = item is ball_detector._DECODE_END or isinstance(
                    item, ball_detector._DecodeFailed
                )
                if last:
                    first_try[:1] = first_try[:1] or [time.monotonic()]
                    waited = time.monotonic() - first_try[0]
                    if waited > ball_detector.NO_PROGRESS_SECONDS:
                        past_the_bound.set()
                raise

    monkeypatch.setattr(
        ball_detector,
        "queue",
        SimpleNamespace(Queue=WatchesTheLastPut, Full=queue.Full, Empty=queue.Empty),
    )
    container = FakeContainer(3 if fail_at else 2, fail_at=fail_at)
    frames = decoded_frames(lambda: container, lambda i: True, 20.0, queue_frames=2)
    # The caller reads nothing until the last put has waited past the bound.
    assert past_the_bound.wait(10)
    assert container.closed_by == ["ball-detect-decode"]  # all decoded, queue full
    assert [next(frames).index for _ in range(2)] == [0, 1]
    if fail_at is None:
        assert next(frames, "end") == "end"
    else:
        with pytest.raises(av.InvalidDataError):
            next(frames)
    assert not _decode_threads()


def test_a_pc_asleep_does_not_count_toward_the_no_progress_bound(monkeypatch):
    """The PC sleeps (the clock jumps two hours) while the caller is between
    reads: on waking, the decode thread still waits, and the caller gets every
    frame and the end."""
    monkeypatch.setattr(ball_detector, "NO_PROGRESS_SECONDS", 5.0)
    offset = [0.0]
    full_tries = []
    real_monotonic = time.monotonic

    class SleepsOnceWhileFull(queue.Queue):
        def put(self, item, block=True, timeout=None):
            try:
                super().put(item, block, timeout)
            except queue.Full:
                full_tries.append(1)
                if len(full_tries) == 1:
                    offset[0] += 7200.0  # two hours asleep
                raise

    monkeypatch.setattr(
        ball_detector,
        "time",
        SimpleNamespace(monotonic=lambda: real_monotonic() + offset[0]),
    )
    monkeypatch.setattr(
        ball_detector,
        "queue",
        SimpleNamespace(Queue=SleepsOnceWhileFull, Full=queue.Full, Empty=queue.Empty),
    )
    container = FakeContainer(4)
    frames = decoded_frames(lambda: container, lambda i: True, 20.0, queue_frames=2)
    deadline = real_monotonic() + 10
    while len(full_tries) < 5 and real_monotonic() < deadline:
        time.sleep(0.05)  # a few tries after the wake
    assert len(full_tries) >= 5
    assert [f.index for f in frames] == [0, 1, 2, 3]
    assert container.closed_by == ["ball-detect-decode"]


def test_a_decode_error_reaches_the_caller_even_if_it_cannot_be_queued(
    monkeypatch,
):
    """If queueing the error itself fails, the thread still ends, and the
    caller gets the decode error itself, so corruption handling still sees
    it."""

    class CannotQueueTheError(queue.Queue):
        def put(self, item, block=True, timeout=None):
            if isinstance(item, ball_detector._DecodeFailed):
                raise RuntimeError("the queue broke")
            super().put(item, block, timeout)

    monkeypatch.setattr(
        ball_detector,
        "queue",
        SimpleNamespace(Queue=CannotQueueTheError, Full=queue.Full, Empty=queue.Empty),
    )
    container = FakeContainer(3, fail_at=2)
    frames = decoded_frames(lambda: container, lambda i: True, 20.0)
    assert [next(frames).index for _ in range(2)] == [0, 1]
    with pytest.raises(av.InvalidDataError):
        next(frames)
    assert container.closed_by == ["ball-detect-decode"]
    assert not _decode_threads()


def test_close_drops_a_kept_failure():
    frames = decoded_frames(lambda: FakeContainer(1, fail_at=0), lambda i: True, 20.0)
    with pytest.raises(av.InvalidDataError):
        next(frames)
    frames.close()
    assert frames._failure == []


def test_an_opener_raising_stop_iteration_is_an_error_not_the_end():
    def opener():
        raise StopIteration

    with pytest.raises(RuntimeError, match="StopIteration"):
        next(decoded_frames(opener, lambda i: True, 20.0))
    assert not _decode_threads()


def test_a_stalled_read_never_hangs_close(monkeypatch):
    monkeypatch.setattr(ball_detector, "JOIN_SECONDS", 0.2)
    reading, release = threading.Event(), threading.Event()

    class Stalls(FakeContainer):
        def decode(self, video=0):
            for frame in super().decode(video):
                if frame.index == 1:
                    reading.set()
                    release.wait(10)  # a read that does not return
                yield frame

    container = Stalls()
    frames = decoded_frames(lambda: container, lambda i: True, 20.0)
    assert next(frames).index == 0
    assert reading.wait(10)
    t0 = time.monotonic()
    frames.close()
    assert time.monotonic() - t0 < 5  # did not wait for the read
    assert container.closed_by == []  # never closed under the stalled read
    release.set()
    _wait_for_decode_threads()
    assert container.closed_by == ["ball-detect-decode"]


def test_a_video_with_no_frames_is_refused(moving_ball_video, monkeypatch):
    def no_frames(*args):
        yield from ()

    monkeypatch.setattr(ball_detector, "inline_frames", no_frames)
    with pytest.raises(RuntimeError, match="no video frames"):
        ball_detector.detect_video_candidates(
            moving_ball_video, TemporalSession(), FIELD, stride=4, target_width=480
        )


def test_negative_decode_threads_are_refused(moving_ball_video):
    with pytest.raises(ValueError, match="decode_threads"):
        ball_detector.detect_video_candidates(
            moving_ball_video, TemporalSession(), FIELD, decode_threads=-1
        )


def test_inline_frames_convert_only_read_frames_and_raise_errors():
    frames = list(inline_frames(FakeContainer(5), lambda i: i % 2 == 0, 20.0))
    assert [f.index for f in frames] == [0, 1, 2, 3, 4]
    assert [f.bgr is not None for f in frames] == [True, False, True, False, True]
    assert [f.timestamp for f in frames] == [i / 20 for i in range(5)]
    got = []
    with pytest.raises(av.InvalidDataError):
        for f in inline_frames(FakeContainer(9, fail_at=3), lambda i: True, 20.0):
            got.append(f.index)
    assert got == [0, 1, 2]


@pytest.mark.parametrize("source", ["inline", "threaded"])
def test_frames_without_a_timestamp_are_flagged(source):
    container = FakeContainer(5, untimed={1, 3})
    if source == "inline":
        frames = list(inline_frames(container, lambda i: True, 25))
    else:
        frames = list(decoded_frames(lambda: container, lambda i: True, 25))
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

        def close(self):
            self._c.close()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

    monkeypatch.setattr(av, "open", Container)
    out = tmp_path / "detections.json"
    # The stand-in container is a CPU decode.
    cfg = BallDetectStepConfig(
        detect_frame_interval=4, detect_target_width=480, hardware_decode=False
    )
    _run_detection_with_session(
        str(moving_ball_video), str(out), TemporalSession(), FIELD, cfg
    )
    artifact = json.loads(out.read_text())
    assert artifact["timing"] == {"fps_assumed": True, "frames_with_estimated_time": 3}
    assert artifact["fps"] == 20.0
    assert artifact["n_frames"] == 17


@DECODE_MODES
def test_detector_failure_stops_the_decode_thread(
    moving_ball_video, monkeypatch, decode_threads
):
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
            moving_ball_video,
            TemporalSession(),
            FIELD,
            stride=1,
            decode_threads=decode_threads,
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
        if not threaded:
            with av.open(str(path)) as c:
                for f in c.decode(video=0):
                    out.append((f.time, f.to_ndarray(format="bgr24")))
            return out, None
        frames = decoded_frames(
            lambda: av.open(str(path)),
            lambda i: True,
            20.0,
            thread_count=ball_detector.decode_thread_count(),
        )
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
# The threaded path, on any provider: the serial path is the old loop's own.
rows, _ = ball_detector.detect_video_candidates(
    Path(clip), session, polygon, decode_threads=8, **kw
)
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


# --------------------------------------------------------------------------- hardware decode


def _cpu_frames(path):
    with av.open(str(path)) as container:
        yield from container.decode(video=0)


@pytest.mark.parametrize("tags", [None, (1, 2)], ids=["untagged", "bt709-full-range"])
def test_hardware_bgr_matches_the_cpu_conversion_exactly(moving_ball_video, tags):
    """The chip's copy is NV12 without colour tags. Repacked with the first
    picture's tags, it gives the CPU's bgr24 pixels exactly, tags or not."""
    if "ffv1" in moving_ball_video.name:
        pytest.skip("the chip path is for 8-bit 4:2:0 sources")
    convert = None
    for frame in _cpu_frames(moving_ball_video):
        if tags is not None:
            frame.colorspace, frame.color_range = tags
        if convert is None:
            convert = ball_detector.HardwareBgr(
                frame.width, frame.height, frame.colorspace, frame.color_range
            )
        expected = frame.to_ndarray(format="bgr24")
        chip = frame.reformat(format="nv12")
        chip.colorspace, chip.color_range = 2, 0  # what the hardware copy carries
        assert np.array_equal(convert(chip), expected)


def test_motion_sees_the_cpu_picture_of_a_chip_frame(moving_ball_video):
    """Motion analysis reads the frames detection decodes. On the chip path it
    is given the repacked picture: the CPU's pixels, timestamp and time base."""
    if "ffv1" in moving_ball_video.name:
        pytest.skip("the chip path is for 8-bit 4:2:0 sources")
    seen = []
    convert = None
    for index, frame in enumerate(_cpu_frames(moving_ball_video)):
        if convert is None:
            convert = ball_detector.HardwareBgr(
                frame.width, frame.height, frame.colorspace, frame.color_range
            )
            observe = convert.observer(
                lambda pic, i: seen.append(
                    (i, pic.pts, pic.time_base, pic.to_ndarray(format="rgb24"))
                )
            )
        chip = frame.reformat(format="nv12")
        chip.colorspace, chip.color_range = 2, 0
        chip.pts, chip.time_base = frame.pts, frame.time_base
        observe(chip, index)
        i, pts, time_base, rgb = seen[-1]
        assert (i, pts, time_base) == (index, frame.pts, frame.time_base)
        assert np.array_equal(rgb, frame.to_ndarray(format="rgb24"))
        # The detector's conversion of the same frame reuses the repacked picture.
        assert np.array_equal(convert(chip), frame.to_ndarray(format="bgr24"))


def test_hardware_bgr_converts_a_cpu_fallback_picture_as_it_is(moving_ball_video):
    if "ffv1" in moving_ball_video.name:
        pytest.skip("the chip path is for 8-bit 4:2:0 sources")
    frame = next(_cpu_frames(moving_ball_video))
    convert = ball_detector.HardwareBgr(frame.width, frame.height, 2, 1)
    assert np.array_equal(convert(frame), frame.to_ndarray(format="bgr24"))
    with pytest.raises(RuntimeError, match="unexpected hardware picture format"):
        convert(frame.reformat(format="rgb24"))


def test_no_chip_means_the_cpu_decode_and_the_same_rows(moving_ball_video, monkeypatch):
    monkeypatch.setattr(ball_detector, "hardware_decode_available", lambda: False)
    probed = []
    monkeypatch.setattr(ball_detector, "hardware_bgr_for", probed.append)
    kw = {"stride": 4, "tile_w": 64, "overlap": 8, "target_width": 480, "top_k": 5}
    expected = _reference_candidates(moving_ball_video, TemporalSession(), FIELD, **kw)
    rows, _ = ball_detector.detect_video_candidates(
        moving_ball_video, TemporalSession(), FIELD, hardware_decode=True, **kw
    )
    assert json.dumps(rows) == json.dumps(expected)
    assert probed == []


def test_a_chip_that_cannot_open_the_video_falls_back_to_the_cpu(
    moving_ball_video, monkeypatch
):
    """The probe opens the file on the chip first; if that fails, detection
    decodes on the CPU with the same rows."""
    monkeypatch.setattr(ball_detector, "hardware_decode_available", lambda: True)
    real_open = av.open

    def chip_fails(*args, **kwargs):
        if kwargs.get("hwaccel") is not None:
            raise av.FFmpegError(-1, "no device")
        return real_open(*args, **kwargs)

    monkeypatch.setattr(av, "open", chip_fails)
    path = str(moving_ball_video)
    assert ball_detector.hardware_bgr_for(lambda **kw: av.open(path, **kw)) is None
    kw = {"stride": 4, "tile_w": 64, "overlap": 8, "target_width": 480, "top_k": 5}
    expected = _reference_candidates(moving_ball_video, TemporalSession(), FIELD, **kw)
    rows, _ = ball_detector.detect_video_candidates(
        moving_ball_video, TemporalSession(), FIELD, hardware_decode=True, **kw
    )
    assert json.dumps(rows) == json.dumps(expected)


def test_the_probe_refuses_a_rotated_source(moving_ball_video, monkeypatch):
    """The chip's copy drops the rotation tag, so the rotation check runs on a
    CPU-decoded first picture, before the chip opens the video. (PyAV cannot
    write a rotation tag, so the check reports one here.)"""
    from video_grouper.utils.video_rotation import RotatedVideoError

    events = []

    def refuse(frame, where):
        events.append(("checked", frame.format.name))
        raise RotatedVideoError(f"{where} is rotated")

    def open_video(**kw):
        events.append(("chip" if kw.get("hwaccel") else "cpu", None))
        return av.open(str(moving_ball_video), **kw)

    monkeypatch.setattr(ball_detector, "refuse_rotated", refuse)
    with pytest.raises(RotatedVideoError):
        ball_detector.hardware_bgr_for(open_video)
    expected = "bgr0" if "ffv1" in moving_ball_video.name else "yuv420p"
    assert events == [("cpu", None), ("checked", expected)]


def test_the_probe_keeps_odd_sizes_on_the_cpu(tmp_path):
    """NV12 cannot carry the last chroma column or row of an odd-sized picture
    the way the CPU's 4:2:0 does, so those sources are not decoded on the chip."""
    path = tmp_path / "odd.mkv"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("ffv1", rate=20)
        stream.width, stream.height, stream.pix_fmt = 65, 37, "yuv420p"
        for _ in range(2):
            frame = av.VideoFrame.from_ndarray(
                np.full((37, 65, 3), 90, np.uint8), format="bgr24"
            )
            for packet in stream.encode(frame.reformat(format="yuv420p")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    opened = []

    def open_video(**kw):
        opened.append(kw)
        return av.open(str(path), **kw)

    assert ball_detector.hardware_bgr_for(open_video) is None
    assert opened == [{}]


def _chip_or_skip(path):
    if not ball_detector.hardware_decode_available():
        pytest.skip(f"no {ball_detector.HARDWARE_DECODER} device")
    convert = ball_detector.hardware_bgr_for(lambda **kw: av.open(str(path), **kw))
    if convert is None:
        pytest.skip(f"{ball_detector.HARDWARE_DECODER} cannot decode the test clip")
    return convert


def test_chip_decoded_detector_input_is_bit_identical_on_a_short_clip(
    moving_ball_video,
):
    """On a PC with a graphics chip: every picture the detector would read,
    decoded on the chip and converted, equals the CPU decode's bgr24."""
    if "ffv1" in moving_ball_video.name:
        pytest.skip("the chip path is for 8-bit 4:2:0 sources")
    convert = _chip_or_skip(moving_ball_video)
    from av.codec.hwaccel import HWAccel

    accel = HWAccel(ball_detector.HARDWARE_DECODER, allow_software_fallback=False)
    with av.open(str(moving_ball_video), hwaccel=accel) as chip:
        pairs = zip(_cpu_frames(moving_ball_video), chip.decode(video=0), strict=True)
        for cpu, hw in pairs:
            assert hw.format.name == "nv12"
            assert hw.pts == cpu.pts and hw.time == cpu.time
            assert np.array_equal(convert(hw), cpu.to_ndarray(format="bgr24"))


@DECODE_MODES
def test_chip_decoding_gives_the_same_rows(moving_ball_video, decode_threads):
    if "ffv1" in moving_ball_video.name:
        pytest.skip("the chip path is for 8-bit 4:2:0 sources")
    _chip_or_skip(moving_ball_video)
    kw = {"stride": 2, "tile_w": 64, "overlap": 8, "target_width": 480, "top_k": 5}
    expected = _reference_candidates(moving_ball_video, TemporalSession(), FIELD, **kw)
    rows, info = ball_detector.detect_video_candidates(
        moving_ball_video,
        TemporalSession(),
        FIELD,
        hardware_decode=True,
        decode_threads=decode_threads,
        **kw,
    )
    assert json.dumps(rows) == json.dumps(expected)
    assert info["n_frames"] == 17


# ------------------------------------------------- a chip that fails partway through


@pytest.fixture(scope="module", params=["mkv", "mp4"])
def gop_video(tmp_path_factory, request):
    """40 frames of H.264 with B-frames and a keyframe every 8 frames, so a
    resume can land on a keyframe in the middle of the video."""
    path = tmp_path_factory.mktemp("gop") / f"gop.{request.param}"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 320, 192, "yuv420p"
        stream.options = {"g": "8", "bf": "2", "threads": "1"}
        for i in range(40):
            bgr = np.full((192, 320, 3), 30, np.uint8)
            bgr[:, (i * 7) % 300 : (i * 7) % 300 + 20] = (40, 200, 220)
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(bgr, format="bgr24")
            ):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


def _cpu_reference(path):
    with av.open(str(path)) as cpu:
        return [(f.pts, f.to_ndarray(format="bgr24")) for f in cpu.decode(video=0)]


class _ChipFailsAt:
    """A stand-in chip container: the real decode, failing after ``at`` frames;
    ``no_pts`` takes the frames' timestamps away."""

    def __init__(self, path, at, no_pts=False):
        self._c = av.open(str(path))
        self.streams = self._c.streams
        self._at, self._no_pts = at, no_pts

    def decode(self, video=0):
        for i, frame in enumerate(self._c.decode(video=video)):
            if i == self._at:
                raise av.FFmpegError(-5, "device lost")
            if self._no_pts:
                frame.pts = None
            yield frame

    def close(self):
        self._c.close()


def _resumed(path, chip, cpu_resume=None, observe=None):
    seen = []

    def on_frame(frame, idx):
        if observe is not None:
            observe(frame, idx)
        seen.append(idx)

    frames = ball_detector.decoded_frames(
        chip,
        lambda idx: True,
        20.0,
        on_native_frame=on_frame,
        cpu_resume=cpu_resume or (lambda: av.open(str(path))),
    )
    with contextlib.closing(frames):
        return list(frames), seen


@pytest.mark.parametrize("at", [1, 6, 9, 16, 39])
@pytest.mark.parametrize("no_pts", [False, True], ids=["seek", "count"])
def test_a_chip_failing_partway_carries_on_from_the_cpu(gop_video, at, no_pts):
    """The frames before the failure come from the chip, the rest from a CPU
    reopen: every frame once, in order, with the CPU's pixels and timestamps;
    the observer sees each frame once."""
    expected = _cpu_reference(gop_video)
    got, seen = _resumed(gop_video, lambda: _ChipFailsAt(gop_video, at, no_pts))
    assert [f.index for f in got] == list(range(len(expected)))
    assert seen == list(range(len(expected)))
    for frame, (pts, bgr) in zip(got, expected, strict=True):
        assert np.array_equal(frame.bgr, bgr)
        if not no_pts or frame.index >= at:
            assert frame.pts == pts


def test_a_picture_the_chip_cannot_hand_over_is_observed_after_the_resume(gop_video):
    """A repack failure in the observer's call: that frame is decoded again on
    the CPU and still reaches the observer."""
    expected = _cpu_reference(gop_video)
    failed = []

    def observe(frame, idx):
        if idx == 11 and not failed:
            failed.append(idx)
            raise ball_detector.ChipDecodeError("unexpected hardware picture format")

    got, seen = _resumed(gop_video, lambda: av.open(str(gop_video)), observe=observe)
    assert failed == [11]
    assert seen == list(range(len(expected)))
    assert [f.index for f in got] == list(range(len(expected)))


def test_a_frame_without_a_timestamp_after_the_resume_point_is_kept(gop_video):
    expected = _cpu_reference(gop_video)
    at = 12

    def cpu_without_one_pts():
        container = av.open(str(gop_video))
        real = container.decode

        def decode(video=0):
            for frame in real(video=video):
                if frame.pts == expected[at][0]:
                    frame.pts = None
                yield frame

        return SimpleNamespace(
            streams=container.streams,
            decode=decode,
            seek=container.seek,
            close=container.close,
        )

    got, _ = _resumed(
        gop_video, lambda: _ChipFailsAt(gop_video, at), cpu_resume=cpu_without_one_pts
    )
    assert [f.index for f in got] == list(range(len(expected)))
    for frame, (_, bgr) in zip(got, expected, strict=True):
        assert np.array_equal(frame.bgr, bgr)


def test_a_chip_failure_without_a_cpu_resume_fails(moving_ball_video):
    path = str(moving_ball_video)
    frames = ball_detector.decoded_frames(
        lambda: _ChipFailsAt(path, 6), lambda idx: True, 20.0
    )
    with contextlib.closing(frames), pytest.raises(av.FFmpegError):
        list(frames)


def test_other_errors_are_not_retried_on_the_cpu(gop_video):
    """An error that is not the chip's (here from the observer) is raised, not
    handed to the CPU."""
    reopened = []

    def observe(frame, idx):
        if idx == 3:
            raise RuntimeError("a bug, not a chip")

    with pytest.raises(RuntimeError, match="a bug"):
        _resumed(
            gop_video,
            lambda: av.open(str(gop_video)),
            cpu_resume=lambda: reopened.append(1) or av.open(str(gop_video)),
            observe=observe,
        )
    assert reopened == []


@pytest.mark.parametrize(
    ("chip", "log"),
    [
        ({}, "decoding on the graphics chip (Intel)"),
        ({"fail_at": 13}, "failed after 13 frames"),
        ({"fail_open": True}, "cannot decode this video"),
        ({"change": 1}, "gives other pixels"),
    ],
    ids=["works", "fails-partway", "no-chip", "other-pixels"],
)
def test_intel_decoding_gives_the_cpu_rows_and_motion_pictures(
    gop_video, monkeypatch, caplog, chip, log
):
    """Working or not, Intel's decoder never changes the rows or what motion
    analysis is shown, and every frame is seen once."""
    caplog.set_level("INFO")
    kw = {"stride": 2, "tile_w": 64, "overlap": 8, "target_width": 480, "top_k": 5}

    def run(hardware):
        shown = []
        rows, _ = ball_detector.detect_video_candidates(
            gop_video,
            TemporalSession(),
            FIELD,
            hardware_decode=hardware,
            on_native_frame=lambda f, i: shown.append(
                (i, f.pts, f.time_base, f.to_ndarray(format="rgb24").tobytes())
            ),
            **kw,
        )
        return json.dumps(rows), shown

    want = run(False)
    given = intel_stand_in.install(monkeypatch, **chip)
    monkeypatch.setattr(ball_detector, "hardware_decode_available", lambda: True)
    # No second chip to fall back to: what is left is the CPU.
    monkeypatch.setattr(ball_detector, "HARDWARE_DECODER", "no-such-decoder")
    assert run(True) == want
    assert log in caplog.text
    assert bool(given) != bool(chip.get("fail_open"))
