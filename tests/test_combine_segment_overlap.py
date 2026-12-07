"""Combining camera segments that overlap: each moment appears once.

A Reolink Duo 3 opens each new one-minute segment from its pre-record buffer,
so the new file begins with a keyframe the previous file already holds, byte for
byte, 0.5-3.9 s before its end (a local test recording, 2026-12-06: the first
packet of the second file was packet 1201 of 1269 in the first). Concatenating
whole segments repeated those seconds at every roll, and a tag inside an overlap
matched two segments, so it was placed in neither.

These segments are built the way the camera makes them: one continuous encode,
split into two files that share the packets of the overlap.
"""

from datetime import datetime, timedelta

import pytest

from video_grouper.models.recording_file import RecordingFile
from video_grouper.utils.ffmpeg_utils import combine_videos, overlap_cut_seconds
from video_grouper.utils.recording_timeline import (
    PlaybackSpan,
    camera_spans,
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
RATE = 16000
T0 = datetime(2026, 12, 6, 18, 10, 19)


def _level(moment: int) -> int:
    """Gray level that encodes a frame's moment (tenths of a second from T0)."""
    return 20 + 2 * moment


def _write_recording(path, frames: int = 100, bframes: int = 0):
    """What the camera saw: one continuous stream, keyframe every second, with
    silent audio as long as the video."""
    import av
    import numpy as np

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
        audio = container.add_stream("aac", rate=RATE)
        for i in range(frames):
            frame = av.VideoFrame(64, 64, "yuv420p")
            frame.planes[0].update(bytes([_level(i)]) * frame.planes[0].buffer_size)
            for plane in frame.planes[1:]:
                plane.update(bytes([128]) * plane.buffer_size)
            frame.pts = i
            for packet in video.encode(frame):
                container.mux(packet)
        for packet in video.encode(None):
            container.mux(packet)
        samples, written = frames * RATE // FPS, 0
        while written < samples:
            n = min(1024, samples - written)
            chunk = av.AudioFrame.from_ndarray(
                np.zeros((2, n), dtype="float32"), format="fltp", layout="stereo"
            )
            chunk.sample_rate = RATE
            for packet in audio.encode(chunk):
                container.mux(packet)
            written += n
        for packet in audio.encode(None):
            container.mux(packet)


def _split(source, target, start: float, end: float):
    """A segment file holding the source's packets from *start* to *end* seconds
    (start on a keyframe), copied byte for byte, timestamps from zero."""
    import av

    with av.open(str(source)) as src, av.open(str(target), "w", format="mp4") as dst:
        outputs = {
            stream.index: dst.add_stream_from_template(stream)
            for stream in src.streams
            if stream.type in ("video", "audio")
        }
        origin: dict[int, int] = {}
        for packet in src.demux(*src.streams):
            if packet.dts is None or packet.stream.index not in outputs:
                continue
            seconds = float(packet.pts * packet.time_base)
            if not start - 1e-6 <= seconds < end - 1e-6:
                continue
            first = origin.setdefault(packet.stream.index, packet.dts)
            packet.pts -= first
            packet.dts -= first
            packet.stream = outputs[packet.stream.index]
            dst.mux(packet)


def _moments(path) -> list[int]:
    """The moment each decoded frame shows, read back from its gray level."""
    import av

    with av.open(str(path)) as container:
        return [
            round((float(frame.to_ndarray()[:64].mean()) - 20) / 2)
            for frame in container.decode(video=0)
        ]


def _audio_seconds(path) -> float:
    import av

    with av.open(str(path)) as container:
        rate = container.streams.audio[0].rate
        return sum(f.samples for f in container.decode(audio=0)) / rate


def _segments(tmp_path, cuts, bframes: int = 0):
    """Segment files covering the given (start, end) seconds of one recording."""
    source = tmp_path / "camera.mp4"
    _write_recording(source, bframes=bframes)
    paths = []
    for i, (start, end) in enumerate(cuts):
        path = tmp_path / f"RecM09_seg{i}.mp4"
        _split(source, path, start, end)
        paths.append(str(path))
    return paths


def test_the_cut_is_where_the_next_segment_begins(tmp_path):
    first, second = _segments(tmp_path, [(0, 6), (4, 10)])
    assert overlap_cut_seconds(first, second) == pytest.approx(4.0)


def test_segments_that_do_not_overlap_are_not_cut(tmp_path):
    first, second = _segments(tmp_path, [(0, 6), (6, 10)])
    assert overlap_cut_seconds(first, second) is None


@pytest.mark.asyncio
async def test_overlapping_segments_combine_into_one_continuous_video(tmp_path):
    first, second = _segments(tmp_path, [(0, 6), (4, 10)])
    combined = str(tmp_path / "combined.mp4")

    assert await combine_videos([first, second], combined)

    # Every moment once, in order: 10 s recorded is 10 s of video.
    assert _moments(combined) == list(range(100))
    # No audio slack at the cut: 0.5 s per roll would drift a game by many seconds
    # (AAC adds about 0.2 s at the very end either way).
    assert _audio_seconds(combined) == pytest.approx(10.0, abs=0.25)
    spans = read_media_spans(combined)
    assert [(s["source_offset"], s["video_start"]) for s in spans] == [
        (0.0, 0.0),
        (0.0, pytest.approx(4.0)),
    ]
    assert spans[0]["duration"] == pytest.approx(4.0)
    assert "continues" not in spans[0] and spans[1]["continues"] is True


@pytest.mark.asyncio
async def test_without_an_overlap_the_combine_is_unchanged(tmp_path):
    first, second = _segments(tmp_path, [(0, 6), (6, 10)])
    combined = str(tmp_path / "combined.mp4")

    assert await combine_videos([first, second], combined)

    assert _moments(combined) == list(range(100))
    assert not any("continues" in span for span in read_media_spans(combined))


@pytest.mark.asyncio
async def test_a_tag_maps_across_the_join_even_when_file_names_are_off(tmp_path):
    """Camera file names are whole seconds and can be off by seconds: here the
    second file is named a second late (it truly starts 4 s in). A joined span
    starts where the previous one ends, so a tag at 4.5 s is placed once, on the
    frame showing 4.5 s. By the names alone it would fall between the two files."""
    first, second = _segments(tmp_path, [(0, 6), (4, 10)])
    combined = str(tmp_path / "combined.mp4")
    assert await combine_videos([first, second], combined)
    files = [
        RecordingFile(start_time=T0, end_time=T0, file_path=first),
        RecordingFile(
            start_time=T0 + timedelta(seconds=5), end_time=T0, file_path=second
        ),
    ]

    spans = camera_spans(combined, files)

    assert [s["file_start"] for s in spans] == [
        T0.isoformat(),
        (T0 + timedelta(seconds=4)).isoformat(),
    ]
    playback = [
        PlaybackSpan(
            wall_start=(
                datetime.fromisoformat(s["file_start"])
                + timedelta(seconds=s["source_offset"])
            ).isoformat(),
            video_start=s["video_start"],
            duration=s["duration"],
        )
        for s in spans
    ]
    match = match_playback_span(T0 + timedelta(seconds=4.5), playback)
    assert match is not None
    index, position = match
    assert index == 1 and position == pytest.approx(4.5)
    assert _moments(combined)[45] == 45


@pytest.mark.asyncio
async def test_segments_with_b_frames_are_not_cut(tmp_path):
    """Dropping trailing frames could orphan a B-frame's reference: keep them all."""
    first, second = _segments(tmp_path, [(0, 6), (4, 10)], bframes=2)
    combined = str(tmp_path / "combined.mp4")

    assert overlap_cut_seconds(first, second) is None
    assert await combine_videos([first, second], combined)
    assert len(_moments(combined)) == 120
