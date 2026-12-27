"""The one note of a game video that is joined and trimmed from recordings."""

import json
import os
import shutil
import struct
import subprocess

import av
import numpy as np
import pytest

from tests.test_settings_note import box, packet
from video_grouper.utils import settings_note
from video_grouper.utils.ffmpeg_utils import combine_videos, trim_video
from video_grouper.utils.settings_note import (
    XMP_BOX,
    add_joined_note,
    copy_note,
    read_settings_note,
)


# conftest.py stubs these for every test; the ones here make real videos.
@pytest.fixture(autouse=True)
def mock_ffmpeg():
    yield None


@pytest.fixture(autouse=True)
def mock_file_system():
    yield None


def film(path, note: bytes = b""):
    """Three seconds of picture, a key picture each second, and sound."""
    with av.open(str(path), "w", format="mp4") as out:
        video = out.add_stream("mpeg4", rate=10)
        video.width, video.height, video.pix_fmt, video.gop_size = 64, 48, "yuv420p", 10
        sound = out.add_stream("aac", rate=8000, layout="mono")
        for i in range(30):
            picture = np.full((48, 64, 3), i * 8, np.uint8)
            out.mux(video.encode(av.VideoFrame.from_ndarray(picture, "rgb24")))
        for i in range(24):
            wave = np.sin(np.arange(1000) / 5 + i).astype(np.float32)[None]
            frame = av.AudioFrame.from_ndarray(wave, "fltp", "mono")
            frame.sample_rate = 8000
            frame.pts = i * 1000
            out.mux(sound.encode(frame))
        out.mux(video.encode(None))
        out.mux(sound.encode(None))
    if note:
        with open(path, "ab") as f:
            f.write(box(b"uuid", XMP_BOX + note))
    return str(path)


def at(second: int) -> str:
    return f"2026-05-31T09:42:{second:02d}-04:00"


def game(second: int, *changes: str, **attributes) -> bytes:
    return packet(start=at(second), changes=changes, **attributes)


async def joined(folder, *notes: bytes, **options) -> str:
    folder.mkdir()
    files = [film(folder / f"{i}.mp4", note) for i, note in enumerate(notes)]
    out = str(folder / "combined.mp4")
    assert await combine_videos(files, out, **({"settings_note": True} | options))
    return out


def places(path) -> list[float]:
    return [round(c.at, 1) for c in settings_note._read(path).changes]


def only_a_note_was_added(path, plain) -> None:
    """Picture, sound and every offset are those of the file without a note."""
    with open(path, "rb") as one, open(plain, "rb") as other:
        whole, before = one.read(), other.read()
    assert whole.startswith(before)
    added = whole[len(before) :]
    assert added[4:24] == b"uuid" + XMP_BOX
    assert struct.unpack(">I", added[:4])[0] == len(added)


GAME = (
    game(10, f"{at(12)} exposure_mode Auto to Manual"),
    game(20, exposure_mode="Manual", image_brightness="118"),
    # Changed between the recordings: only the difference tells.
    game(40, f"{at(41)} exposure_mode Auto to Manual", image_brightness="140"),
)


@pytest.mark.asyncio
async def test_a_game_joined_from_recordings_has_one_note(tmp_path):
    out = await joined(tmp_path / "a", *GAME)
    plain = await joined(tmp_path / "b", b"", b"", b"")
    only_a_note_was_added(out, plain)
    note = read_settings_note(out)
    assert note["firmware"] == "v3"
    assert note["settings"] == {"video_size": "7680x2160", "exposure_mode": "Auto"}
    assert note["changes"] == [
        f"{at(12)} exposure_mode Auto to Manual",
        f"{at(20)} image_brightness unknown to 118",
        f"{at(40)} exposure_mode Manual to Auto",
        f"{at(40)} image_brightness 118 to 140",
        f"{at(41)} exposure_mode Auto to Manual",
    ]
    assert places(out) == [2, 3, 6, 6, 7]


@pytest.mark.asyncio
async def test_a_trimmed_game_starts_with_the_settings_of_that_moment(tmp_path):
    out = await joined(tmp_path / "a", *GAME)
    plain = await joined(tmp_path / "b", b"", b"", b"")
    for path in (out, plain):
        assert await trim_video(path, path + ".trim.mp4", "00:00:04", "00:00:02.5")
    only_a_note_was_added(out + ".trim.mp4", plain + ".trim.mp4")
    assert read_settings_note(out + ".trim.mp4") == {
        "version": 1,
        "firmware": "v3",
        "settings": {
            "video_size": "7680x2160",
            "exposure_mode": "Manual",
            "image_brightness": "118",
        },
        "changes": [
            f"{at(40)} exposure_mode Manual to Auto",
            f"{at(40)} image_brightness 118 to 140",
        ],
    }
    assert places(out + ".trim.mp4") == [2, 2]


@pytest.mark.asyncio
async def test_without_a_note_the_game_stays_as_it_was(tmp_path):
    out = await joined(tmp_path / "a", b"", b"")
    today = await joined(tmp_path / "b", b"", b"", settings_note=False)
    assert await trim_video(out, out + ".trim.mp4", "00:00:01")
    with open(out, "rb") as one, open(today, "rb") as other:
        assert one.read() == other.read()
    with open(out + ".trim.mp4", "rb") as f:
        assert XMP_BOX not in f.read()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "broken", [game(10, checksum=False), game(10, video_size="<")], ids=["sum", "xml"]
)
async def test_a_broken_note_leaves_out_only_its_own_recording(tmp_path, broken):
    out = await joined(tmp_path / "a", broken, game(20))
    assert read_settings_note(out)["settings"]["exposure_mode"] == "Auto"
    assert read_settings_note(await joined(tmp_path / "b", broken)) is None


@pytest.mark.asyncio
async def test_nothing_private_gets_into_a_game(tmp_path):
    secret = dict.fromkeys(
        ("wifi_name", "admin_password", "ip", "serial", "camera_name"), "SECRET"
    ) | {"image_camera_name": "SECRET", "video_password": "SECRET"}
    change = f"{at(12)} wifi_name SECRET to SECRET2"
    out = await joined(tmp_path / "a", game(10, change, **secret))
    assert set(read_settings_note(out)["settings"]) == {"video_size", "exposure_mode"}
    with open(out, "rb") as f:
        assert b"SECRET" not in f.read()


@pytest.mark.asyncio
async def test_a_note_that_cannot_be_written_leaves_the_game_whole(
    tmp_path, monkeypatch
):
    class Full:
        """A drive that fills up halfway through the note."""

        def __init__(self, file):
            self.file = file

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.file.close()

        def __getattr__(self, name):
            return getattr(self.file, name)

        def write(self, data):
            return self.file.write(data[:100])

    def opened(path, mode, **options):
        file = open(path, mode, **options)
        return Full(file) if mode == "r+b" else file

    monkeypatch.setattr(settings_note, "open", opened, raising=False)
    out = await joined(tmp_path / "a", game(10))
    monkeypatch.undo()
    plain = await joined(tmp_path / "b", b"")
    with open(out, "rb") as one, open(plain, "rb") as other:
        assert one.read() == other.read()


def test_the_note_is_not_added_twice_or_to_something_else(tmp_path):
    source = film(tmp_path / "a.mp4", game(10))
    size = os.stat(source).st_size
    copy_note(source, source)
    assert os.stat(source).st_size == size
    other = tmp_path / "b.mp4"
    other.write_bytes(b"not a film at all" * 10)
    copy_note(source, str(other))
    copy_note(source, str(tmp_path / "missing.mp4"))
    add_joined_note([source], [], str(other))
    assert other.read_bytes() == b"not a film at all" * 10


@pytest.mark.asyncio
@pytest.mark.skipif(not shutil.which("ffprobe"), reason="needs ffprobe")
async def test_ffprobe_reads_the_note_and_the_whole_game(tmp_path):
    out = await joined(tmp_path / "a", *GAME)
    asked = ["ffprobe", "-v", "warning", "-export_xmp", "1", "-count_packets"]
    asked += ["-show_entries", "format_tags=xmp:stream=nb_read_packets"]
    said = subprocess.run(
        [*asked, "-of", "json", out], capture_output=True, encoding="utf-8", check=True
    )
    told = json.loads(said.stdout)
    assert "exposure_mode Auto to Manual" in told["format"]["tags"]["xmp"]
    assert told["streams"][0]["nb_read_packets"] == "90"
    assert not said.stderr
