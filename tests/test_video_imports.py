"""Imported game videos (other sources) and the re-encode that matches their
clips to a reel's other clips. Real PyAV on tiny generated videos; no network."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import pytest

from video_grouper.utils.ffmpeg_utils import (
    ClipProfile,
    combine_videos,
    media_duration_seconds,
    normalise_clip,
    probe_clip_profile,
)
from video_grouper.utils.video_imports import (
    VideoImportError,
    VideoImportStore,
    missing_import_reason,
)

VIDEO_ID = "0b8a3f5e-4c1d-4a8e-9f00-1234567890ab"

# conftest's autouse fixtures mock av.open and the filesystem checks for every
# test; these tests read and write real files, so keep the real ones.
_REAL_AV_OPEN = av.open
_REAL_EXISTS = os.path.exists
_REAL_MAKEDIRS = os.makedirs


@pytest.fixture(autouse=True)
def real_av_and_files(mock_ffmpeg, mock_file_system):
    with (
        patch("av.open", _REAL_AV_OPEN),
        patch("os.path.exists", _REAL_EXISTS),
        patch("os.makedirs", _REAL_MAKEDIRS),
    ):
        yield


def _make_video(
    path: Path,
    w: int,
    h: int,
    fps: int,
    secs: float,
    *,
    audio: bool = True,
    tone_from: float | None = None,
    audio_delay: float = 0.0,
    first_pts: int = 0,
) -> Path:
    """A test video. ``tone_from``: the audio is a loud tone from that second
    (silence before). ``audio_delay``: the audio track starts that late.
    ``first_pts``: the video's first frame timestamp, in frames."""
    with av.open(str(path), "w", format="mp4") as c:
        v = c.add_stream("libx264", rate=fps)
        v.width, v.height, v.pix_fmt = w, h, "yuv420p"
        a = c.add_stream("aac", rate=44100, layout="mono") if audio else None
        for i in range(int(secs * fps)):
            f = av.VideoFrame.from_ndarray(
                np.full((h, w, 3), (i * 7) % 255, np.uint8), format="rgb24"
            )
            f.pts = first_pts + i
            for p in v.encode(f):
                c.mux(p)
        for p in v.encode(None):
            c.mux(p)
        if a is not None:
            n = int((secs - audio_delay) * 44100)
            start = int(audio_delay * 44100)
            for o in range(0, n, 1024):
                k = min(1024, n - o)
                t = (start + o + np.arange(k)) / 44100
                wave = np.where(
                    t >= (tone_from if tone_from is not None else 1e9),
                    0.5 * np.sin(2 * np.pi * 440 * t),
                    0.0,
                ).astype(np.float32)
                af = av.AudioFrame.from_ndarray(
                    wave.reshape(1, -1), format="fltp", layout="mono"
                )
                af.sample_rate, af.pts = 44100, start + o
                for p in a.encode(af):
                    c.mux(p)
            for p in a.encode(None):
                c.mux(p)
    return path


def _frames(path: Path) -> int:
    with av.open(str(path)) as c:
        return sum(1 for _ in c.decode(c.streams.video[0]))


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


def test_import_copies_the_file_under_the_video_id(tmp_path):
    src = _make_video(tmp_path / "Game Download.mp4", 64, 36, 25, 3)
    store = VideoImportStore(tmp_path / "storage")

    duration = store.import_file(src, VIDEO_ID)

    assert duration == pytest.approx(3.0, abs=0.2)
    dest = store.get(VIDEO_ID)
    assert dest == tmp_path / "storage" / "imports" / f"{VIDEO_ID}.mp4"
    assert dest.read_bytes() == src.read_bytes()
    assert not list(dest.parent.glob("*.part"))
    assert store.remove(VIDEO_ID) is True
    assert store.get(VIDEO_ID) is None


@pytest.mark.parametrize(
    "name, content, message",
    [
        ("missing.mp4", None, "No file at"),
        ("notes.txt", b"hello", "isn't a video file"),
        ("broken.mp4", b"\x00" * 64, "can't be read as a video"),
        ("game.mkv", b"\x00" * 64, "isn't a video file"),
    ],
)
def test_import_refuses_what_is_not_a_video(tmp_path, name, content, message):
    src = tmp_path / name
    if content is not None:
        src.write_bytes(content)
    store = VideoImportStore(tmp_path / "storage")
    with pytest.raises(VideoImportError, match=message):
        store.import_file(src, VIDEO_ID)
    assert store.get(VIDEO_ID) is None


def test_video_ids_cannot_name_paths(tmp_path):
    store = VideoImportStore(tmp_path)
    with pytest.raises(VideoImportError):
        store.path_for("../../config")
    assert store.get("../../config") is None


def test_missing_import_reason_names_the_game():
    assert missing_import_reason(
        {"game_date": "2026-10-04", "opponent_name": "Rivals"}
    ) == (
        "Import the video for 2026-10-04 vs Rivals in Soccer-Cam to include this clip."
    )
    assert "for its game" in missing_import_reason({})


# ---------------------------------------------------------------------------
# Normalise
# ---------------------------------------------------------------------------


def test_normalise_cuts_to_the_profile_with_exact_length(tmp_path):
    src = _make_video(tmp_path / "a.mp4", 160, 90, 25, 6)
    out = tmp_path / "a-n.mp4"
    asyncio.run(normalise_clip(str(src), 1.0, 3.5, str(out), ClipProfile(160, 90)))

    with av.open(str(out)) as c:
        v, a = c.streams.video[0], c.streams.audio[0]
        assert (v.width, v.height, v.average_rate) == (160, 90, 30)
        assert (a.rate, a.layout.name) == (48000, "stereo")
    assert _frames(out) == 75  # 2.5 s at 30 fps
    assert not list(tmp_path.glob("*.tmp"))


def test_a_silent_odd_shaped_source_is_letterboxed_with_silence(tmp_path):
    src = _make_video(tmp_path / "b.mp4", 64, 64, 30, 6, audio=False)
    out = tmp_path / "b-n.mp4"
    asyncio.run(normalise_clip(str(src), 2.0, 4.0, str(out), ClipProfile(160, 90)))

    with av.open(str(out)) as c:
        assert (c.streams.video[0].width, c.streams.video[0].height) == (160, 90)
        assert c.streams.audio[0].rate == 48000
        frame = next(c.decode(c.streams.video[0])).to_ndarray(format="rgb24")
    assert frame[:, :10].max() < 20  # black bar at the side
    assert _frames(out) == 60


def test_normalised_clips_from_different_sources_join(tmp_path):
    a = _make_video(tmp_path / "a.mp4", 160, 90, 25, 4)
    b = _make_video(tmp_path / "b.mp4", 64, 64, 30, 4, audio=False)
    prof = probe_clip_profile(str(a))
    for src, name in ((a, "a-n.mp4"), (b, "b-n.mp4")):
        asyncio.run(normalise_clip(str(src), 0.5, 2.5, str(tmp_path / name), prof))

    reel = tmp_path / "reel.mp4"
    assert asyncio.run(
        combine_videos(
            [str(tmp_path / "a-n.mp4"), str(tmp_path / "b-n.mp4")], str(reel)
        )
    )
    assert media_duration_seconds(str(reel)) == pytest.approx(4.0, abs=0.7)
    assert _frames(reel) == 120


def test_a_cut_past_the_end_fails_and_leaves_no_file(tmp_path):
    src = _make_video(tmp_path / "a.mp4", 64, 36, 25, 2)
    out = tmp_path / "x.mp4"
    with pytest.raises(RuntimeError, match="no video frames"):
        asyncio.run(normalise_clip(str(src), 10.0, 12.0, str(out), ClipProfile(64, 36)))
    assert not out.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_tall_sources_set_a_profile_no_taller_than_1080(tmp_path):
    src = _make_video(tmp_path / "t.mp4", 384, 2160, 5, 1, audio=False)
    prof = probe_clip_profile(str(src))
    assert (prof.width, prof.height) == (192, 1080)


def _loud_from(path: Path) -> float:
    """The second the clip's audio first gets loud."""
    with av.open(str(path)) as c:
        for frame in c.decode(c.streams.audio[0]):
            data = frame.to_ndarray()
            hit = np.nonzero(np.abs(data).max(axis=0) > 0.1)[0]
            if hit.size:
                return frame.time + hit[0] / frame.sample_rate
    return -1.0


def test_audio_stays_where_it_is_in_the_source(tmp_path):
    # The tone starts 2.0 s into the source; cut from 1.0 s, so 1.0 s into the clip.
    src = _make_video(tmp_path / "t.mp4", 64, 36, 25, 5, tone_from=2.0)
    out = tmp_path / "t-n.mp4"
    asyncio.run(normalise_clip(str(src), 1.0, 4.0, str(out), ClipProfile(64, 36)))
    assert _loud_from(out) == pytest.approx(1.0, abs=0.06)


def test_audio_that_starts_late_in_the_source_starts_late_in_the_clip(tmp_path):
    # The audio track only begins at 1.0 s (a tone throughout); the cut starts at 0.
    src = _make_video(tmp_path / "d.mp4", 64, 36, 25, 4, tone_from=0.0, audio_delay=1.0)
    out = tmp_path / "d-n.mp4"
    asyncio.run(normalise_clip(str(src), 0.0, 3.0, str(out), ClipProfile(64, 36)))
    assert _loud_from(out) == pytest.approx(1.0, abs=0.06)


def test_clip_times_count_from_the_start_of_the_files_timeline(tmp_path):
    # The first frame is at timestamp 5 s; the file's 0:00 is that frame.
    src = _make_video(tmp_path / "o.mp4", 64, 36, 25, 3, audio=False, first_pts=125)
    out = tmp_path / "o-n.mp4"
    asyncio.run(normalise_clip(str(src), 0.0, 2.0, str(out), ClipProfile(64, 36)))
    assert _frames(out) == 60
    with pytest.raises(RuntimeError, match="no video frames"):
        asyncio.run(
            normalise_clip(
                str(src), 3.1, 3.4, str(tmp_path / "x.mp4"), ClipProfile(64, 36)
            )
        )


def test_joined_clips_do_not_drift(tmp_path):
    src = _make_video(tmp_path / "s.mp4", 64, 36, 25, 4)
    parts = []
    for i in range(8):
        part = tmp_path / f"p{i}.mp4"
        asyncio.run(normalise_clip(str(src), 1.0, 3.0, str(part), ClipProfile(64, 36)))
        parts.append(str(part))
    reel = tmp_path / "reel.mp4"
    assert asyncio.run(combine_videos(parts, str(reel)))
    with av.open(str(reel)) as c:
        times = sorted(f.time for f in c.decode(c.streams.video[0]))
    assert len(times) == 480
    assert times[420] == pytest.approx(14.0, abs=0.01)  # clip 8 starts on time
