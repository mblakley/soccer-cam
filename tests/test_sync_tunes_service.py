"""Sync presses: from a recording's own sound to what the server is told."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import av
import numpy as np
import pytest

from video_grouper.models import RecordingFile
from video_grouper.task_processors.services import sync_tunes
from video_grouper.task_processors.services.sync_tunes import SyncTunes, read_sound
from video_grouper.utils.recording_timeline import MediaSpan, save_media_spans
from video_grouper.utils.sync_tune import RATE, tune_sound

ZONE = "America/New_York"
START = datetime(2026, 7, 1, 10, 0, 0)  # the camera's clock
START_UTC = datetime(2026, 7, 1, 14, 0, 0, tzinfo=UTC)
MINE, YOURS = "v2-D7-C7-A6-G6-B6", "v2-B6-G6-A6-E7-D7"


@pytest.fixture(autouse=True)
def mock_file_system():
    """Real files here; conftest's version fakes os.path.exists."""
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    yield None


class FakeApi:
    def __init__(self, *presses: dict) -> None:
        self.presses = list(presses)
        self.saved: dict[str, dict] = {}

    async def get_sync_presses(self, game_session_id: str) -> list[dict]:
        return self.presses

    async def update_sync_press(self, anchor_id: str, **result) -> bool:
        self.saved[anchor_id] = result
        next(p for p in self.presses if p["id"] == anchor_id).update(result)
        return True


def press(name: str, pattern: str, at: datetime, offset_ms: float | None = 0.0) -> dict:
    return {
        "id": name,
        "chirp_pattern": pattern,
        "device_timestamp": at.isoformat(),
        "device_clock_offset_ms": offset_ms,
        "status": "pending",
    }


def write_video(
    path: Path, sound: np.ndarray | None, rate: int = RATE, hole: float = 0
) -> None:
    """A tiny video; ``hole`` seconds without sound packets after its first 10."""
    seconds = 30 if sound is None else round(len(sound) / rate)
    with av.open(str(path), "w") as output:
        video = output.add_stream("libx264", rate=5)
        video.width = video.height = 64
        video.pix_fmt = "yuv420p"
        audio = output.add_stream("aac", rate=rate) if sound is not None else None
        if audio is not None:
            audio.layout = "mono"
        for _ in range(seconds * 5):
            output.mux(video.encode(av.VideoFrame(64, 64, "yuv420p")))
        output.mux(video.encode(None))
        if sound is None or audio is None:
            return
        for at in range(0, len(sound) - 1024, 1024):
            if 10 <= at / rate < 10 + hole:
                continue
            frame = av.AudioFrame.from_ndarray(
                sound[None, at : at + 1024].astype(np.int16),
                format="s16",
                layout="mono",
            )
            frame.sample_rate, frame.pts = rate, at
            output.mux(audio.encode(frame))
        output.mux(audio.encode(None))


def game(
    folder: Path, sound: np.ndarray | None, **video
) -> tuple[str, list[RecordingFile]]:
    """A group with combined.mp4: 30 s of the camera's file from 10:00:00."""
    write_video(folder / "combined.mp4", sound, **video)
    save_media_spans(
        str(folder / "combined.mp4"),
        [
            MediaSpan(
                file_name="cam.mp4", source_offset=0.0, video_start=0.0, duration=30.0
            )
        ],
    )
    recording = RecordingFile(
        start_time=START,
        end_time=START + timedelta(seconds=30),
        file_path=str(folder / "cam.mp4"),
    )
    return str(folder), [recording]


def noise(rate: int = RATE) -> np.ndarray:
    return np.random.default_rng(1).normal(0, 150, 30 * rate)


def add(sound: np.ndarray, notes: tuple, at: float, rate: int = RATE) -> None:
    played = tune_sound(notes, rate)
    start = round(at * rate)
    sound[start : start + len(played)] += 3000 * played


async def report(api: FakeApi, folder: str, files: list[RecordingFile]) -> None:
    await SyncTunes(api, ZONE).report("gs-1", folder, files)  # type: ignore[arg-type]


@pytest.mark.asyncio
@pytest.mark.parametrize("rate", [16000, 8000, 32000, 44100])
async def test_the_server_is_told_how_far_the_clocks_are_apart(tmp_path, rate):
    sound = noise(rate)
    add(sound, (4, 3, 1, 0, 2), 12.0, rate)
    folder, files = game(tmp_path, sound, rate=rate)
    # The camera's clock is 90 s behind; the phone's is 2 s ahead and knows it.
    pressed = START_UTC + timedelta(seconds=12 + 90 + 2)
    api = FakeApi(press("a", MINE, pressed, offset_ms=2000))
    await report(api, folder, files)
    saved = api.saved["a"]
    assert saved["status"] == "detected"
    assert saved["detected_at_video_time"] == pytest.approx(12.0, abs=0.15)
    assert saved["computed_offset_ms"] == pytest.approx(90_000, abs=150)
    assert set(saved) == {"status", "detected_at_video_time", "computed_offset_ms"}


@pytest.mark.asyncio
async def test_a_tune_after_a_hole_in_the_sound_keeps_its_time(tmp_path):
    sound = noise()
    add(sound, (4, 3, 1, 0, 2), 20.0)
    folder, files = game(tmp_path, sound, hole=4)
    api = FakeApi(press("a", MINE, START_UTC + timedelta(seconds=20)))
    await report(api, folder, files)
    assert api.saved["a"]["detected_at_video_time"] == pytest.approx(20.0, abs=0.15)


@pytest.mark.asyncio
async def test_who_was_not_heard_is_reported_as_not_found(tmp_path):
    sound = noise()
    add(sound, (4, 3, 1, 0, 2), 12.0)
    folder, files = game(tmp_path, sound)
    at = START_UTC + timedelta(seconds=12)
    api = FakeApi(press("a", MINE, at), press("b", YOURS, at))
    await report(api, folder, files)
    assert api.saved["a"]["status"] == "detected"
    assert api.saved["b"] == {"status": "failed"}


@pytest.mark.asyncio
async def test_a_recording_without_sound_settles_the_press(tmp_path):
    folder, files = game(tmp_path, None)
    api = FakeApi(press("a", MINE, START_UTC))
    await report(api, folder, files)
    assert api.saved == {"a": {"status": "failed"}}


@pytest.mark.asyncio
async def test_nothing_is_read_unless_a_press_is_waiting(tmp_path, monkeypatch):
    folder, files = game(tmp_path, noise())
    done = {**press("a", MINE, START_UTC), "status": "failed"}
    old_beep = press("b", "v1-2500hz-1s", START_UTC)
    monkeypatch.setattr(
        sync_tunes, "read_sound", lambda *a: pytest.fail("read the sound")
    )
    for api in (FakeApi(), FakeApi(done), FakeApi(old_beep)):
        await report(api, folder, files)
        assert api.saved == {}


@pytest.mark.asyncio
async def test_a_broken_video_leaves_the_press_and_is_tried_once(tmp_path, monkeypatch):
    folder, files = game(tmp_path, noise())
    video = tmp_path / "combined.mp4"
    video.write_bytes(b"not a video")
    save_media_spans(
        str(video),
        [
            MediaSpan(
                file_name="cam.mp4", source_offset=0.0, video_start=0.0, duration=30.0
            )
        ],
    )
    api = FakeApi(press("a", MINE, START_UTC))
    tunes = SyncTunes(api, ZONE)  # type: ignore[arg-type]
    await tunes.report("gs-1", folder, files)
    assert api.saved == {}
    monkeypatch.setattr(sync_tunes, "read_sound", lambda *a: pytest.fail("tried again"))
    await tunes.report("gs-1", folder, files)


@pytest.mark.asyncio
async def test_without_a_timeline_or_a_video_the_press_waits(tmp_path):
    folder, files = game(tmp_path, noise())
    api = FakeApi(press("a", MINE, START_UTC))
    (tmp_path / "combined.mp4.timeline.json").unlink()
    await report(api, folder, files)
    (tmp_path / "combined.mp4").unlink()
    await report(api, folder, files)
    assert api.saved == {}


def test_part_of_a_video_is_read_from_the_second_asked_for(tmp_path):
    sound = np.zeros(30 * RATE)
    sound[15 * RATE : 16 * RATE] = 8000 * np.sin(np.arange(RATE) * 0.8)
    write_video(tmp_path / "v.mp4", sound)
    pieces = read_sound(str(tmp_path / "v.mp4"), 14.0, 18.0)
    assert pieces is not None
    heard = np.concatenate(list(pieces)).astype(float)
    assert len(heard) == 4 * RATE
    loud = np.flatnonzero(np.abs(heard) > 2000) / RATE
    assert loud.min() == pytest.approx(1.0, abs=0.08)
    assert loud.max() == pytest.approx(2.0, abs=0.08)
