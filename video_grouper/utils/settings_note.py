"""The camera's settings that a recording carries itself.

A camera can write its picture and sound settings into the MP4 file it records,
as XMP: a top-level ``uuid`` box, the place Adobe's XMP specification (part 3)
gives it. Joining or trimming a recording drops the box, so it is read right
after the download. Most cameras write none.
"""

import struct
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from typing import Any

XMP_BOX = bytes.fromhex("BE7ACFCB97A942E89C71999491E3AFAC")
CAM = "{https://github.com/mblakley/soccer-cam/ns/camera-settings/1.0/}"
RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
XMP = "{http://ns.adobe.com/xap/1.0/}"
LONGEST = 64 * 1024
END = b"</x:xmpmeta>\n"
CHECKSUM = b'cam:checksum="'
# About the note, or measured from this one file: not a setting.
NOT_SETTINGS = {"format", "checksum", "read_at", "read_every_s"}


def _xmp_packet(path: Path) -> bytes | None:
    with open(path, "rb") as f:
        end = f.seek(0, 2)
        at = 0
        while at + 8 <= end:
            f.seek(at)
            head = f.read(32)
            size, kind = struct.unpack(">I4s", head[:8])
            start = 8
            if size == 1 and len(head) >= 16:
                size, start = struct.unpack(">Q", head[8:16])[0], 16
            if size < start or at + size > end:
                return None
            if kind == b"uuid" and head[start : start + 16] == XMP_BOX:
                f.seek(at + start + 16)
                length = size - start - 16
                return f.read(length) if 0 < length <= LONGEST else None
            at += size
    return None


def read_settings_note(path: str | Path) -> dict[str, Any] | None:
    """``{version, firmware, settings, changes}``, or None without a sound note.

    ``settings`` are the ones at the recording's start; ``changes`` lists what
    was changed while it ran, each a time and a sentence.
    """
    packet = _xmp_packet(Path(path))
    if not packet or END not in packet or CHECKSUM not in packet or b"<!" in packet:
        return None
    core = packet[: packet.index(END) + len(END)]
    before, _, after = core.partition(CHECKSUM)
    if zlib.crc32(before + CHECKSUM + b"00000000" + after[8:]) != int(after[:8], 16):
        return None
    about = ET.fromstring(core[core.index(b"<x:xmpmeta") :]).find(
        f".//{RDF}Description"
    )
    if about is None or about.get(f"{CAM}format") != "1":
        return None
    settings = {
        name.removeprefix(CAM): value
        for name, value in about.attrib.items()
        if name.startswith(CAM) and not name.endswith("_real")
    }
    return {
        "version": 1,
        "firmware": about.get(f"{XMP}CreatorTool", ""),
        "settings": {k: v for k, v in settings.items() if k not in NOT_SETTINGS},
        "changes": [
            li.text or "" for li in about.iterfind(f"{CAM}changes/{RDF}Seq/{RDF}li")
        ],
    }
