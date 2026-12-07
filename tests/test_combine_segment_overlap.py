"""Combining camera segments that overlap: each moment appears once.

A Reolink Duo 3 starts each one-minute segment 1-3 s before it closes the
previous one: the second file's first frame shows the same camera clock as the
first file's last seconds (seen frame by frame in a local test recording,
2026-12-06). Concatenating whole segments repeated those seconds at every roll,
and a tag inside an overlap matched two segments, so it was placed in neither.
"""

from datetime import datetime, timedelta

import pytest

from video_grouper.utils.ffmpeg_utils import combine_videos, segment_overlap_cuts
from video_grouper.utils.recording_timeline import (
    PlaybackSpan,
    match_playback_span,
    read_media_spans,
)


# Real PyAV and files: override conftest's autouse mocks.
@pytest.fixture(autouse=True)
def mock_ffmpeg():
    yield


@pytest.fixture(autouse=True)
def mock_file_system():
    yield


@pytest.fixture(autouse=True)
def mock_httpx():
    yield


FPS = 10
T0 = datetime(2026, 12, 6, 18, 10, 19)


def _level(wall_index: int) -> int:
    """Gray level that encodes a frame's moment (a tenth of a second from T0)."""
    return 20 + 2 * wall_index


def _write_segment(path, first_wall_index: int, frames: int, bframes: int = 0):
    """A camera segment: flat frames whose gray level is their wall-clock moment,
    with silent audio as long as the video."""
    import av
    import numpy as np

    rate = 16000
    with av.open(str(path), "w", format="mp4") as container:
        video = container.add_stream(
            "libx264",
            rate=FPS,
            options={
                "g": "10",
                "keyint_min": "10",
                "sc_threshold": "0",
                "bf": str(bframes),
            },
        )
        video.width = video.height = 64
        video.pix_fmt = "yuv420p"
        audio = container.add_stream("aac", rate=rate)
        for i in range(frames):
            frame = av.VideoFrame(64, 64, "yuv420p")
            frame.planes[0].update(
                bytes([_level(first_wall_index + i)]) * frame.planes[0].buffer_size
            )
            for plane in frame.planes[1:]:
                plane.update(bytes([128]) * plane.buffer_size)
            frame.pts = i
            for packet in video.encode(frame):
                container.mux(packet)
        for packet in video.encode(None):
            container.mux(packet)
        samples = frames * rate // FPS
        written = 0
        while written < samples:
            n = min(1024, samples - written)
            chunk = av.AudioFrame.from_ndarray(
                np.zeros((2, n), dtype="float32"), format="fltp", layout="stereo"
            )
            chunk.sample_rate = rate
            for packet in audio.encode(chunk):
                container.mux(packet)
            written += n
        for packet in audio.encode(None):
            container.mux(packet)


def _wall_indexes(path) -> list[int]:
    """The moment each decoded frame shows, read back from its gray level."""
    import av

    moments = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            luma = frame.to_ndarray()[:64].mean()  # the Y rows of yuv420p
            moments.append(round((float(luma) - 20) / 2))
    return moments


def _audio_seconds(path) -> float:
    import av

    with av.open(str(path)) as container:
        rate = container.streams.audio[0].rate
        return sum(f.samples for f in container.decode(audio=0)) / rate


def _overlapping_pair(tmp_path, bframes: int = 0):
    """Segment A covers 0-6 s; B starts at 4 s (2 s overlap) and covers 4-10 s."""
    first = tmp_path / "RecM09_20261206_181019_181025.mp4"
    second = tmp_path / "RecM09_20261206_181023_181029.mp4"
    _write_segment(first, 0, 60, bframes)
    _write_segment(second, 40, 60, bframes)
    starts = [(str(first), T0), (str(second), T0 + timedelta(seconds=4))]
    return first, second, starts


def _playback_spans(combined: str, starts) -> list[PlaybackSpan]:
    """The wall-clock spans tags are placed by: a file's camera start plus its
    source offset (as ttt_recording_time.playback_spans builds them)."""
    by_name = {name.rsplit("\\", 1)[-1].rsplit("/", 1)[-1]: at for name, at in starts}
    return [
        PlaybackSpan(
            wall_start=(
                by_name[span["file_name"]] + timedelta(seconds=span["source_offset"])
            ).isoformat(),
            video_start=span["video_start"],
            duration=span["duration"],
        )
        for span in read_media_spans(combined)
    ]


def test_cuts_keep_each_segment_up_to_where_the_next_begins():
    cuts = segment_overlap_cuts(
        [
            ("a", T0),
            ("b", T0 + timedelta(seconds=61)),
            ("c", None),  # unknown start: neither neighbour is cut by it
            ("d", T0 + timedelta(seconds=200)),
            ("e", T0 + timedelta(seconds=150)),  # out of order: left alone
            ("f", T0 + timedelta(seconds=260)),
        ]
    )
    assert cuts == {"a": 61.0, "e": 110.0}


@pytest.mark.asyncio
async def test_without_cuts_the_overlap_repeats_and_a_tag_in_it_is_lost(tmp_path):
    first, second, starts = _overlapping_pair(tmp_path)
    combined = str(tmp_path / "combined.mp4")

    assert await combine_videos([str(first), str(second)], combined)

    moments = _wall_indexes(combined)
    assert len(moments) == 120  # 2 s shown twice
    assert moments[60] == 40  # jumps back from 5.9 s to 4.0 s
    tag = T0 + timedelta(seconds=5)
    assert match_playback_span(tag, _playback_spans(combined, starts)) is None


@pytest.mark.asyncio
async def test_overlapping_segments_combine_into_one_continuous_video(tmp_path):
    first, second, starts = _overlapping_pair(tmp_path)
    combined = str(tmp_path / "combined.mp4")

    assert await combine_videos(
        [str(first), str(second)],
        combined,
        keep_seconds=segment_overlap_cuts(starts),
    )

    # Every moment once, in order: 10 s of wall clock is 10 s of video.
    assert _wall_indexes(combined) == list(range(100))
    # No audio slack at the cut: a 0.5 s slack per roll would drift a game by
    # many seconds (AAC adds about 0.2 s at the very end either way).
    assert _audio_seconds(combined) == pytest.approx(10.0, abs=0.25)
    spans = read_media_spans(combined)
    assert [(s["source_offset"], s["video_start"]) for s in spans] == [
        (0.0, 0.0),
        (0.0, pytest.approx(4.0)),
    ]
    assert spans[0]["duration"] == pytest.approx(4.0)
    assert spans[1]["duration"] == pytest.approx(6.0)

    # A tag in what was the overlap is placed once, on the frame showing it.
    tag = T0 + timedelta(seconds=5)
    match = match_playback_span(tag, _playback_spans(combined, starts))
    assert match is not None
    index, position = match
    assert index == 1 and position == pytest.approx(5.0)


@pytest.mark.asyncio
async def test_segments_with_b_frames_are_not_cut(tmp_path):
    """Dropping trailing frames could orphan a B-frame's reference: keep them all."""
    first, second, starts = _overlapping_pair(tmp_path, bframes=2)
    combined = str(tmp_path / "combined.mp4")

    assert await combine_videos(
        [str(first), str(second)],
        combined,
        keep_seconds=segment_overlap_cuts(starts),
    )

    assert len(_wall_indexes(combined)) == 120


@pytest.mark.asyncio
async def test_the_combine_task_cuts_by_the_camera_start_times_in_state(
    tmp_path, monkeypatch
):
    """CombineTask takes each file's camera start from the group's state.json."""
    from pathlib import Path

    from video_grouper.models import DirectoryState
    from video_grouper.models.recording_file import RecordingFile
    from video_grouper.task_processors.tasks.video import combine_task

    group_dir = tmp_path / "2026.12.06-18.10.19"
    group_dir.mkdir()
    first, second, starts = _overlapping_pair(group_dir)
    state = DirectoryState(str(group_dir))
    for path, start in starts:
        await state.add_file(
            path,
            RecordingFile(
                start_time=start,
                end_time=start + timedelta(seconds=6),
                file_path=path,
                status="downloaded",
            ),
        )
    seen = {}

    async def fake_combine(paths, output, **kwargs):
        seen["paths"] = paths
        seen["keep_seconds"] = kwargs.get("keep_seconds")
        Path(output).write_bytes(b"")
        return True

    async def no_post_actions(self):
        return None

    monkeypatch.setattr(combine_task, "combine_videos", fake_combine)
    monkeypatch.setattr(
        combine_task.CombineTask, "_handle_post_combine_actions", no_post_actions
    )
    task = combine_task.CombineTask(group_dir=str(group_dir))
    task.storage_path = str(tmp_path)

    assert await task.execute()

    assert [Path(p).name for p in seen["paths"]] == [first.name, second.name]
    assert seen["keep_seconds"] == {seen["paths"][0]: 4.0}
