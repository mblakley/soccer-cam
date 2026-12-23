"""Tiny synthetic frames and packet-only clock checks. Never decode a source."""

from fractions import Fraction
from threading import Event, get_ident
from types import SimpleNamespace
from weakref import ref

import av
import numpy as np
import pytest

from training.experiments.hare.film_output import (
    FRAMES_AHEAD,
    ParallelOutput,
    StreamOutput,
)


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """Use PyAV on generated frames only."""
    yield


@pytest.fixture(autouse=True)
def mock_file_system():
    """Use a private temporary directory for the synthetic MP4."""
    yield


FIELD = [
    [5, 149],
    [80, 162],
    [160, 166],
    [240, 162],
    [315, 149],
    [294, 80],
    [220, 66],
    [160, 62],
    [80, 66],
    [24, 80],
]
AFFINE = [[1, 0, 0.25], [0, 1, -0.5]]
COMMAND = (160, 95, 60)


def picture(pts, tick):
    frame = av.VideoFrame.from_ndarray(
        np.full((270, 320), 128, np.uint8), format="yuv420p"
    )
    frame.pts, frame.time_base = pts, tick
    return frame


@pytest.mark.parametrize("parallel", [False, True])
def test_audio_and_irregular_clock(tmp_path, parallel):
    source, output = tmp_path / "in.mp4", tmp_path / "out.mp4"
    times = [0, 1, 2, 4, 5, 6, 7]
    with av.open(str(source), mode="w") as target:
        video = target.add_stream("libx264", rate=20)
        video.width, video.height, video.pix_fmt = 320, 180, "yuv420p"
        audio = target.add_stream("aac", rate=48000)
        audio.layout = "mono"
        for t in times:
            for packet in video.encode(picture(t, Fraction(1, 20))):
                target.mux(packet)
        for t in range(8):
            samples = np.full((1, 2400), 0.02 * t, dtype=np.float32)
            sound = av.AudioFrame.from_ndarray(samples, format="fltp", layout="mono")
            sound.sample_rate, sound.pts = 48000, 2400 * t
            for packet in audio.encode(sound):
                target.mux(packet)
        for stream in (video, audio):
            for packet in stream.encode():
                target.mux(packet)
    original = []
    with av.open(str(source)) as media:
        tick = media.streams.video[0].time_base
        with StreamOutput(
            media, output, FIELD, (1, 1), expected_frames=len(times)
        ) as writer:
            audio_packets = []
            for packet in media.demux(audio=0):
                if packet.pts is not None:
                    original.append((packet.pts * packet.time_base, bytes(packet)))
                audio_packets.append(packet)
            if parallel:
                with ParallelOutput(writer) as queue:
                    for i, t in enumerate(times):
                        pts = int(Fraction(t, 20) / tick)
                        queue.limit(2)
                        queue.submit(
                            i,
                            picture(pts, tick),
                            COMMAND,
                            AFFINE,
                            pts,
                            audio_packets[2 * i : 2 * i + 2],
                        )
                    queue.finish(audio_packets[2 * len(times) :])
            else:
                for packet in audio_packets:
                    writer.audio(packet)
                for i, t in enumerate(times):
                    pts = int(Fraction(t, 20) / tick)
                    writer.video(i, picture(pts, tick), COMMAND, AFFINE, pts)
    assert writer.report["status"] == "complete"
    assert writer.report["frames"] == writer.report["video_packets"] == len(times)
    assert writer.report["audio_packets"] == len(original) > 0
    assert writer.report["peak_pending_frames"] == FRAMES_AHEAD
    with av.open(str(output)) as media:
        video = media.streams.video[0]
        assert (video.width, video.height) == (1920, 1080)
        stamps, copied = [], []
        for packet in media.demux():
            if packet.pts is None:
                continue
            if packet.stream is video:
                stamps.append(packet.pts * packet.time_base)
            else:
                copied.append((packet.pts * packet.time_base, bytes(packet)))
    assert sorted(stamps) == [Fraction(t, 20) for t in times]
    assert copied == original
    with pytest.raises(FileExistsError):
        StreamOutput(None, output, FIELD, (1, 1))


@pytest.mark.parametrize("fault", ["index", "pts", "length", "warp"])
def test_reject_and_close(tmp_path, fault):
    tick = Fraction(1, 20)
    video = SimpleNamespace(
        width=320, height=180, time_base=tick, average_rate=Fraction(20)
    )
    media = SimpleNamespace(streams=SimpleNamespace(video=[video], audio=[]))
    writer = StreamOutput(media, tmp_path / "bad.mp4", FIELD, (0, 0), expected_frames=2)

    def fail(*args):
        raise ValueError("worker failed")

    if fault == "warp":
        writer._warp = fail
    with pytest.raises(ValueError) as exc, writer:
        writer.video(
            int(fault == "index"),
            picture(0, tick),
            COMMAND,
            AFFINE,
            int(fault == "pts"),
        )
    assert writer.report["status"] == "failed"
    assert writer.report["error"] == str(exc.value)
    if fault == "warp":
        assert "worker failed" in writer.report["error"]


class Picture:
    pass


class Sink:
    def __init__(self):
        self.events = []
        self.threads = set()

    def audio(self, packet):
        self.threads.add(get_ident())
        self.events.append(packet)

    def video(self, index, native, command, affine, pts):
        self.threads.add(get_ident())
        self.events.append((index, command, affine, pts))
        return native


def test_fifo_limit_and_tail():
    sink = Sink()
    first = Picture()
    weak = ref(first)
    with ParallelOutput(sink) as queue:
        queue.submit(0, first, "pan", "motion", 27, ["a", "b"])
        del first
        queue.submit(1, Picture(), "hold", "shift", 76, ["c"])
        queue.limit(0)
        assert queue.pending == 0 and weak() is None
        queue.finish(["tail"])
    assert sink.events == [
        "a",
        "b",
        (0, "pan", "motion", 27),
        "c",
        (1, "hold", "shift", 76),
        "tail",
    ]
    assert len(sink.threads) == 1 and get_ident() not in sink.threads
    assert queue.stall_seconds >= 0.0 and 1 <= queue.peak_pending <= 2
    with pytest.raises(RuntimeError):
        queue.submit(2, Picture(), None, None, 91, [])


def test_pending_bound_and_automatic_join():
    sink = Sink()
    started, ready = Event(), Event()

    def wait(packet):
        started.set()
        assert ready.wait(3)

    sink.audio = wait
    with ParallelOutput(sink) as queue:
        queue.submit(0, Picture(), None, None, 10, [1])
        assert started.wait(3)
        queue.submit(1, Picture(), None, None, 20, [])
        assert queue.peak_pending == 2
        ready.set()
        queue.limit(1)
        assert queue.pending <= 1
        with pytest.raises(ValueError):
            queue.limit(-1)
    assert [row[0] for row in sink.events] == [0, 1]


@pytest.mark.parametrize("where", ["limit", "finish", "exit", "tail"])
def test_worker_failures_surface_and_prevent_later_writes(where):
    sink = Sink()

    def fail(packet):
        raise ValueError("bad packet")

    sink.audio = fail
    with pytest.raises(ValueError, match="bad packet"), ParallelOutput(sink) as queue:
        if where == "tail":
            queue.finish([1])
        else:
            queue.submit(0, Picture(), None, None, 10, [1])
            if where == "limit":
                queue.limit(0)
            elif where == "finish":
                queue.finish([])
    assert not sink.events and queue._pool is None


def test_failure_during_caller_abort_skips_remaining_frames():
    sink = Sink()
    started, ready = Event(), Event()

    def fail(packet):
        started.set()
        assert ready.wait(3)
        raise ValueError("writer failed")

    sink.audio = fail
    with (
        pytest.raises(ValueError, match="writer failed") as caught,
        ParallelOutput(sink) as queue,
    ):
        queue.submit(0, Picture(), None, None, 10, [1])
        assert started.wait(3)
        queue.submit(1, Picture(), None, None, 20, [])
        ready.set()
        raise RuntimeError("caller failed")
    assert isinstance(caught.value.__context__, RuntimeError)
    assert not sink.events and queue._pool is None
