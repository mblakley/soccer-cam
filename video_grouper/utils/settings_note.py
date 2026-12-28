"""The camera's settings that a recording carries itself.

A camera can write its picture and sound settings into the MP4 file it records,
as XMP: a top-level ``uuid`` box, the place Adobe's XMP specification (part 3)
gives it. It is read right after the download. Most cameras write none.

Joining and trimming copy only picture and sound, so the game video gets a note of
its own: one for the whole game, in the same format, as the last box in the file.
Nothing before it moves. ``cam:changes_at`` says for each change how many seconds
into the video it is.
"""

import logging
import re
import struct
import xml.etree.ElementTree as ET
import zlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO
from xml.sax.saxutils import escape, quoteattr

from video_grouper.utils.recording_timeline import MediaSpan

logger = logging.getLogger(__name__)

XMP_BOX = bytes.fromhex("BE7ACFCB97A942E89C71999491E3AFAC")
CAM = "{https://github.com/mblakley/soccer-cam/ns/camera-settings/1.0/}"
RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
XMP = "{http://ns.adobe.com/xap/1.0/}"
TIFF = "{http://ns.adobe.com/tiff/1.0/}"
LONGEST = 64 * 1024
END = b"</x:xmpmeta>\n"
CHECKSUM = b'cam:checksum="'
# About the note, or measured from this one file: not a setting.
NOT_SETTINGS = {"format", "checksum", "read_at", "read_every_s"}
# What a game video may say, as it can be shared: the picture, the sound and the
# lining up, and nothing that says whose camera it is or how to reach it.
SHARED = re.compile(r"(video|sound|image|exposure|lining_up)_[a-z0-9_]+")
PRIVATE = re.compile(
    r"pass|wifi|ssid|serial|address|(^|_)(ip|mac|host|name|uid|user|key|token)(_|$)"
)
BOX = 8 * 1024


def _boxes(f: BinaryIO) -> Iterator[tuple[int, int, bytes]]:
    """The top-level boxes: where the content starts and ends, and the first bytes
    of the box. ValueError when they don't add up to the file."""
    end = f.seek(0, 2)
    at = 0
    while at < end:
        f.seek(at)
        head = f.read(32)
        size, start = (
            (struct.unpack(">I", head[:4])[0], 8) if len(head) >= 8 else (0, 8)
        )
        if size == 1 and len(head) >= 16:
            size, start = struct.unpack(">Q", head[8:16])[0], 16
        if size < start or at + size > end:
            raise ValueError("not a whole MP4 file")
        yield at + start, at + size, head[4:8] + head[start : start + 16]
        at += size


def _xmp_packet(path: Path) -> bytes | None:
    with open(path, "rb") as f:
        try:
            for start, end, head in _boxes(f):
                if head == b"uuid" + XMP_BOX:
                    f.seek(start + 16)
                    length = end - start - 16
                    return f.read(length) if 0 < length <= LONGEST else None
        except ValueError:
            return None
    return None


def _description(path: str | Path) -> ET.Element | None:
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
    return about if about is not None and about.get(f"{CAM}format") == "1" else None


def _settings(about: ET.Element) -> dict[str, str]:
    settings = {
        name.removeprefix(CAM): value
        for name, value in about.attrib.items()
        if name.startswith(CAM) and not name.endswith("_real")
    }
    return {k: v for k, v in settings.items() if k not in NOT_SETTINGS}


def _list(about: ET.Element, name: str) -> list[str]:
    return [li.text or "" for li in about.iterfind(f"{CAM}{name}/{RDF}Seq/{RDF}li")]


def read_settings_note(path: str | Path) -> dict[str, Any] | None:
    """``{version, firmware, settings, changes}``, or None without a sound note.

    ``settings`` are the ones at the recording's start; ``changes`` lists what
    was changed while it ran, each a time and a sentence.
    """
    about = _description(path)
    if about is None:
        return None
    return {
        "version": 1,
        "firmware": about.get(f"{XMP}CreatorTool", ""),
        "settings": _settings(about),
        "changes": _list(about, "changes"),
    }


# ---- The note of a game video ----------------------------------------------------


@dataclass(frozen=True)
class _Change:
    at: float  # seconds into the video
    time: str  # by the camera's clock
    name: str
    old: str
    new: str


@dataclass(frozen=True)
class _Note:
    settings: dict[str, str]
    changes: list[_Change] = field(default_factory=list)
    camera: dict[str, str] = field(default_factory=dict)  # attributes about it
    started: str = ""


def add_joined_note(
    recordings: Sequence[str], spans: Sequence[MediaSpan], video: str
) -> None:
    """Give *video*, joined from *recordings*, one note from all of theirs. *spans*
    says where each is in it. Never raises, and without a note *video* stays as it
    is; so do the two below."""
    _add(video, lambda: _joined(recordings, spans))


def add_trimmed_note(source: str, video: str, start: float, end: float) -> None:
    """Give *video*, the seconds *start* to *end* of *source*, its note."""

    def trimmed() -> _Note | None:
        note = _read(source)
        return _trimmed(note, start, end) if note else None

    _add(video, trimmed)


def copy_note(source: str, video: str) -> None:
    """Give *video*, which shows all of *source*, the same note."""
    _add(video, lambda: _read(source))


def _add(video: str, make: Callable[[], _Note | None]) -> None:
    try:
        note = make()
        if note:
            _append(Path(video), _packet(note))
    except Exception as exc:
        # Not the message: it could quote what is in the note.
        logger.warning(
            "Could not keep the camera's settings in %s: %s",
            Path(video).name,
            type(exc).__name__,
        )


def _append(video: Path, packet: bytes) -> None:
    box = struct.pack(">I4s", 24 + len(packet), b"uuid") + XMP_BOX + packet
    # Unbuffered: on a full drive, cutting back would first try to write the rest.
    with open(video, "r+b", buffering=0) as f:
        if any(head == b"uuid" + XMP_BOX for *_, head in _boxes(f)):
            return
        end = f.seek(0, 2)
        try:
            if f.write(box) != len(box):
                raise OSError("the drive is full")
        except BaseException:
            f.truncate(end)
            raise


def _shared(name: str) -> bool:
    return bool(SHARED.fullmatch(name)) and not PRIVATE.search(name)


def _read(path: str | Path) -> _Note | None:
    about = _description(path)
    if about is None:
        return None
    settings = {k: v for k, v in _settings(about).items() if _shared(k)}
    started = about.get(f"{XMP}CreateDate") or about.get(f"{CAM}read_at") or ""
    lines, places = _list(about, "changes"), _list(about, "changes_at")
    if len(places) != len(lines):  # a recording's own note: go by the clock
        places = [str(_seconds(started, line.partition(" ")[0])) for line in lines]
    changes: list[_Change] = []
    now = dict(settings)
    for line, at in sorted(zip(lines, places, strict=True), key=lambda c: float(c[1])):
        time, _, what = line.partition(" ")
        name, _, values = what.partition(" ")
        known = now.get(name, "") + " to "
        if values.startswith(known):
            old, new = now[name], values.removeprefix(known)
        else:
            old, found, new = values.partition(" to ")
            if not found:
                continue
        if _shared(name) and not name.endswith("_real"):
            changes.append(_Change(float(at), time, name, old, new))
            now[name] = new
    camera = {
        "xmp:CreatorTool": about.get(f"{XMP}CreatorTool", ""),
        "tiff:Make": about.get(f"{TIFF}Make", ""),
        "tiff:Model": about.get(f"{TIFF}Model", ""),
    }
    return _Note(settings, changes, {k: v for k, v in camera.items() if v}, started)


def _seconds(start: str, end: str) -> float:
    try:
        gone = datetime.fromisoformat(end) - datetime.fromisoformat(start)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, gone.total_seconds())


def _joined(recordings: Sequence[str], spans: Sequence[MediaSpan]) -> _Note | None:
    paths = {Path(p).name: p for p in recordings}
    game: _Note | None = None
    now: dict[str, str] = {}
    for span in spans:
        try:
            note = _read(paths[span["file_name"]])
        except Exception as exc:  # one broken note leaves the others
            logger.info(
                "No settings from %s: %s", span["file_name"], type(exc).__name__
            )
            continue
        if note is None:
            continue
        begin, longest = span["video_start"], span["duration"]
        if game is None:
            game, now = replace(note, changes=[]), dict(note.settings)
        # Changed since the recording before: known only from the difference.
        game.changes.extend(
            _Change(begin, note.started, name, now.get(name, "unknown"), new)
            for name, new in note.settings.items()
            if now.get(name) != new
        )
        now |= note.settings
        for change in note.changes:
            game.changes.append(replace(change, at=begin + min(change.at, longest)))
            now[change.name] = change.new
    return game


def _trimmed(note: _Note, start: float, end: float) -> _Note:
    settings = dict(note.settings)
    kept = []
    for change in note.changes:
        if change.at <= start:
            settings[change.name] = change.new
        elif change.at < end:
            kept.append(replace(change, at=change.at - start))
    return replace(note, settings=settings, changes=kept)


def _packet(note: _Note) -> bytes:
    about = note.camera | {"xmp:CreateDate": note.started}
    attributes = {k: v for k, v in about.items() if v}
    attributes |= {"cam:format": "1", "cam:checksum": "00000000"}
    attributes |= {f"cam:{name}": value for name, value in note.settings.items()}

    def listed(name: str, lines: list[str]) -> str:
        rows = "".join(f"\n     <rdf:li>{escape(line)}</rdf:li>" for line in lines)
        return (
            f"\n   <cam:{name}>\n    <rdf:Seq>{rows}\n    </rdf:Seq>\n   </cam:{name}>"
        )

    lists = ""
    if note.changes:
        lists = listed(
            "changes", [f"{c.time} {c.name} {c.old} to {c.new}" for c in note.changes]
        ) + listed("changes_at", [f"{c.at:.3f}" for c in note.changes])
    core = f"""<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="{RDF[1:-1]}">
  <rdf:Description rdf:about=""
   xmlns:dc="http://purl.org/dc/elements/1.1/"
   xmlns:xmp="{XMP[1:-1]}"
   xmlns:tiff="{TIFF[1:-1]}"
   xmlns:cam="{CAM[1:-1]}"
   {"\n   ".join(f"{k}={quoteattr(v)}" for k, v in attributes.items())}>
   <dc:description>
    <rdf:Alt>
     <rdf:li xml:lang="x-default">The camera's settings at the start of this video, and what was changed while it was recorded.</rdf:li>
    </rdf:Alt>
   </dc:description>{lists}
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
""".encode()
    core = core.replace(
        CHECKSUM + b"00000000", CHECKSUM + b"%08x" % zlib.crc32(core), 1
    )
    last = b'<?xpacket end="w"?>'
    packet = core.ljust(BOX - 24 - len(last)) + last
    if len(packet) > LONGEST:
        raise ValueError("more changes than a note holds")
    return packet
