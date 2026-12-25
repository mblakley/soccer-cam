"""Clips read on all cores still hold every picture once, in order, with their sound."""

import asyncio
import os
import sys
import time
from fractions import Fraction

import av
import numpy as np
import psutil
import pytest

from video_grouper.pipeline import step_process
from video_grouper.utils import ffmpeg_utils
from video_grouper.utils.ffmpeg_utils import compile_clips, extract_clip

pytestmark = pytest.mark.asyncio

FPS, RATE, LEVELS = 20, 16000, 10


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """The real one here, not conftest's."""


def _level(second: float) -> int:
    """The brightness of the picture at *second*: changes with every picture."""
    return 20 + 20 * (round(second * FPS) % LEVELS)


@pytest.fixture
def recording(tmp_path):
    """12 seconds with reordered pictures, a key frame every 5 seconds, and a beep at
    the start of every second."""
    path = tmp_path / "recording.mp4"
    with av.open(str(path), "w") as out:
        video = out.add_stream("libx264", rate=FPS)
        video.width, video.height, video.pix_fmt = 320, 192, "yuv420p"
        video.options = {"g": "100", "bf": "3", "crf": "10"}
        audio = out.add_stream("aac", rate=RATE)
        audio.layout = "mono"
        n = np.arange(12 * RATE)
        sound = np.where(n % RATE < RATE // 10, 0.6 * np.sin(n * 2 * np.pi / 16), 0)
        for i in range(12 * FPS):
            gray = np.full((192 * 3 // 2, 320), 128, np.uint8)
            gray[:192] = _level(i / FPS)
            frame = av.VideoFrame.from_ndarray(gray, format="yuv420p")
            frame.pts, frame.time_base = i, Fraction(1, FPS)
            out.mux(video.encode(frame))
            part = sound[None, i * RATE // FPS : (i + 1) * RATE // FPS]
            chunk = av.AudioFrame.from_ndarray(
                part.astype(np.float32), format="fltp", layout="mono"
            )
            chunk.sample_rate = RATE
            chunk.pts, chunk.time_base = i * RATE // FPS, Fraction(1, RATE)
            out.mux(audio.encode(chunk))
        out.mux(video.encode(None))
        out.mux(audio.encode(None))
    return path


def _pictures(path) -> list[tuple[float, int]]:
    with av.open(str(path)) as clip:
        return [
            (frame.time, round(float(frame.to_ndarray()[:192].mean()) / 20) * 20)
            for frame in clip.decode(video=0)
        ]


def _beeps(path) -> list[float]:
    found, last = [], -1.0
    with av.open(str(path)) as clip:
        for frame in clip.decode(audio=0):
            loud = np.flatnonzero(np.abs(frame.to_ndarray()).max(axis=0) > 0.2)
            for sample in loud:
                at = frame.time + sample / frame.sample_rate
                if at - last > 0.3:
                    found.append(at)
                last = at
    return found


def _expected(start: float, count: int) -> list[int]:
    return [_level(start + i / FPS) for i in range(count)]


async def test_cut_and_joined_clips_keep_every_picture_and_the_sound(
    recording, tmp_path
):
    first, second = tmp_path / "1.mp4", tmp_path / "2.mp4"
    await extract_clip(str(recording), 3.5, 6.5, str(first))
    await extract_clip(str(recording), 8.5, 10.5, str(second))
    joined = tmp_path / "joined.mp4"
    await compile_clips([str(first), str(second)], str(joined))

    cut = _pictures(first)
    assert [level for _, level in cut] == _expected(3.5, 60)
    assert [at for at, _ in cut] == pytest.approx(
        [i / FPS for i in range(60)], abs=1e-3
    )
    assert _beeps(first) == pytest.approx([0.5, 1.5, 2.5], abs=0.03)

    assert [level for _, level in _pictures(joined)] == [
        *_expected(3.5, 60),
        *_expected(8.5, 40),
    ]
    beeps = _beeps(joined)
    assert beeps[:3] == pytest.approx([0.5, 1.5, 2.5], abs=0.03)
    assert np.diff(beeps[3:]) == pytest.approx([1.0], abs=0.03)


async def test_recordings_are_read_on_all_cores(recording, tmp_path, monkeypatch):
    opened = []

    def spy(path, **kwargs):
        container = av.open(path, **kwargs)
        opened.append(container.streams.video[0])
        return container

    monkeypatch.setattr(ffmpeg_utils, "av_open_read", spy)
    clip = tmp_path / "1.mp4"
    used = []
    decode = ffmpeg_utils._extract_clip_reencode_sync
    assert decode(str(recording), 1, 2, str(clip))
    used.append(opened[-1].thread_type.name)
    assert ffmpeg_utils._compile_clips_sync([str(clip)] * 2, str(tmp_path / "2.mp4"))
    used += [stream.thread_type.name for stream in opened[-2:]]
    assert used == ["AUTO"] * 3


@pytest.mark.skipif(sys.platform not in ("win32", "linux"), reason="as the service")
async def test_clips_are_cut_in_a_process_of_lower_priority():
    here = psutil.Process().nice()
    pid, there = await ffmpeg_utils._run_in_child_with_timeout(_who, timeout=60)
    assert pid != os.getpid()
    if sys.platform == "win32":
        assert there == psutil.BELOW_NORMAL_PRIORITY_CLASS
    else:
        assert there > here


async def test_a_cut_that_takes_too_long_is_ended(monkeypatch):
    started = []
    start = step_process._start_child

    def spy():
        process, conn = start()
        started.append(process)
        return process, conn

    monkeypatch.setattr(step_process, "_start_child", spy)
    with pytest.raises(TimeoutError):
        await ffmpeg_utils._run_in_child_with_timeout(time.sleep, 600, timeout=0.5)
    [helper] = started
    await asyncio.to_thread(helper.wait, 10)  # raises if it still runs


def _who() -> tuple[int, int]:
    return os.getpid(), psutil.Process().nice()
