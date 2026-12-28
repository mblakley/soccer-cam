"""The settings a recording carries itself, read right after its download."""

import os
import struct
import zlib
from datetime import datetime
from unittest.mock import AsyncMock, Mock

import pytest

from video_grouper.models import DirectoryState, RecordingFile
from video_grouper.task_processors.download_processor import DownloadProcessor
from video_grouper.utils.settings_note import XMP_BOX, read_settings_note

# conftest.py stubs these for every test; the ones here need the real files.
_REAL = {n: getattr(os.path, n) for n in ("exists", "getsize")} | {
    n: getattr(os, n) for n in ("makedirs", "access")
}

ATTRIBUTES = {
    "format": "1",
    "checksum": "00000000",
    "read_at": "2026-05-31T09:42:44-04:00",
    "read_every_s": "30",
    "video_size": "7680x2160",
    "video_kbps_real": "20480",
    "exposure_mode": "Auto",
}
CHANGE = "2026-05-31T09:43:10-04:00 exposure_mode Auto to Manual"
READ = {
    "version": 1,
    "firmware": "v3",
    "settings": {"video_size": "7680x2160", "exposure_mode": "Auto"},
    "changes": [CHANGE],
}


@pytest.fixture(autouse=True)
def real_files(mock_file_system):
    for name, function in _REAL.items():
        mock_file_system[name].side_effect = function


def box(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", 8 + len(body)) + kind + body


def packet(
    checksum: bool = True, changes: tuple[str, ...] = (CHANGE,), start="", **attributes
) -> bytes:
    cam = "".join(f' cam:{k}="{v}"' for k, v in (ATTRIBUTES | attributes).items())
    rows = "".join(f"<rdf:li>{change}</rdf:li>" for change in changes)
    core = f"""<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/"
 xmlns:cam="https://github.com/mblakley/soccer-cam/ns/camera-settings/1.0/"
 xmp:CreateDate="{start}" xmp:CreatorTool="v3"{cam}>
<cam:changes><rdf:Seq>{rows}</rdf:Seq></cam:changes>
</rdf:Description></rdf:RDF>
</x:xmpmeta>
""".encode()
    if checksum:
        core = core.replace(b'"00000000"', b'"%08x"' % zlib.crc32(core))
    return core + b" " * 500 + b'<?xpacket end="w"?>'


def recording(*extra: bytes) -> bytes:
    start = box(b"ftyp", b"isom" + bytes(4)) + box(b"moov", bytes(100))
    return start + b"".join(extra) + box(b"mdat", bytes(5000))


def with_note(**attributes) -> bytes:
    return recording(box(b"uuid", XMP_BOX + packet(**attributes)))


def test_the_settings_in_the_recording_are_read(tmp_path):
    path = tmp_path / "a.mp4"
    path.write_bytes(with_note())
    assert read_settings_note(path) == READ


def test_a_box_with_a_long_size_before_it_is_stepped_over(tmp_path):
    path = tmp_path / "a.mp4"
    long_box = struct.pack(">I4sQ", 1, b"free", 116) + bytes(100)
    path.write_bytes(recording(long_box, box(b"uuid", XMP_BOX + packet())))
    assert read_settings_note(path) == READ


@pytest.mark.parametrize(
    "data",
    [
        b"",
        bytes(100_000),
        recording(),
        recording(box(b"uuid", bytes(16) + packet())),
        recording(box(b"uuid", XMP_BOX)),
        with_note(checksum=False),
        with_note(format="2"),
        with_note()[:300],
        b"DHAV" + bytes(5000),
    ],
    ids=[
        "empty",
        "zeros",
        "no note",
        "another uuid box",
        "nothing in it",
        "damaged",
        "a later format",
        "cut off",
        "not mp4",
    ],
)
def test_a_recording_without_a_sound_note_gives_none(tmp_path, data):
    path = tmp_path / "a.mp4"
    path.write_bytes(data)
    assert read_settings_note(path) is None


FETCHED = {"version": 1, "source": "read_when_fetched", "blocks": {"Enc": {}}}


@pytest.mark.asyncio
@pytest.mark.parametrize("on_disk", [False, True])
@pytest.mark.parametrize(
    ("data", "before", "after"),
    [
        (with_note(), FETCHED, FETCHED | {"recorded": READ}),
        (with_note(), None, {"version": 1, "recorded": READ}),
        (recording(), FETCHED, FETCHED),
        (recording(), None, None),
        (with_note(video_size="<"), FETCHED, FETCHED),
    ],
    ids=["note", "only the note", "no note", "nothing", "unreadable note"],
)
async def test_a_download_keeps_the_note_with_the_settings(
    tmp_path, data, before, after, on_disk
):
    path = tmp_path / "2026.05.31-09.42.44" / "a.mp4"
    path.parent.mkdir()
    metadata = {"path": "/a.mp4", "size": len(data)}
    if before:
        metadata["camera_settings"] = before
    item = RecordingFile(
        datetime(2026, 5, 31, 9, 42, 44),
        datetime(2026, 5, 31, 9, 43, 44),
        str(path),
        metadata=metadata,
    )
    await DirectoryState(str(path.parent)).add_file(str(path), item)

    async def download(file_path, local_path):
        path.write_bytes(data)
        return True

    if on_disk:
        path.write_bytes(data)
    camera = Mock(check_availability=Mock(return_value=True), download_file=download)
    config = Mock()
    config.storage.min_free_gb = 0
    joining = Mock(add_work=AsyncMock())
    await DownloadProcessor(str(tmp_path), config, camera, joining).process_item(item)

    kept = DirectoryState(str(path.parent)).get_file_by_path(str(path))
    assert kept.status == "downloaded"
    assert kept.metadata.get("camera_settings") == after
    assert kept.metadata["size"] == len(data)
    joining.add_work.assert_awaited_once()
