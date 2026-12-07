"""Persist the packet-derived timeline alongside a combined or trimmed MP4."""

import json
import logging
from datetime import datetime, timedelta
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

if TYPE_CHECKING:
    from video_grouper.models import RecordingFile

logger = logging.getLogger(__name__)


class MediaSpan(TypedDict):
    file_name: str
    source_offset: float
    video_start: float
    duration: float
    # Starts exactly where the previous span ends: the combine cut the previous
    # segment at this segment's first packet (the camera overlaps them).
    continues: NotRequired[bool]


class CameraSpan(TypedDict):
    file_name: NotRequired[str]
    file_start: str
    source_offset: float
    video_start: float
    duration: float


class PlaybackSpan(TypedDict):
    wall_start: str
    video_start: float
    duration: float


class UploadSpans(TypedDict, total=False):
    tracked: list[CameraSpan]
    full_field: list[CameraSpan]


def _fingerprint(video: Path) -> list[int]:
    stat = video.stat()
    return [stat.st_size, stat.st_mtime_ns]


def save_media_spans(video_path: str, spans: list[MediaSpan]) -> None:
    """On failure the video still works. An old sidecar cannot match its replacement."""
    if not spans:
        return
    video = Path(video_path)
    sidecar = video.with_suffix(video.suffix + ".timeline.json")
    temporary = sidecar.with_suffix(".tmp")
    try:
        temporary.write_text(
            json.dumps({"video": _fingerprint(video), "spans": spans}, allow_nan=False),
            encoding="utf-8",
        )
        temporary.replace(sidecar)
    except (OSError, ValueError) as exc:
        logger.warning("Could not save recording timing for %s: %s", video.name, exc)


def read_media_spans(video_path: str) -> list[MediaSpan]:
    video = Path(video_path)
    try:
        obj = json.loads(
            video.with_suffix(video.suffix + ".timeline.json").read_text("utf-8")
        )
        if obj["video"] != _fingerprint(video):
            return []
        spans = []
        for span in obj["spans"]:
            media = MediaSpan(
                file_name=str(span["file_name"]),
                source_offset=float(span["source_offset"]),
                video_start=float(span["video_start"]),
                duration=float(span["duration"]),
            )
            if span.get("continues") is True:
                media["continues"] = True
            spans.append(media)
        return spans
    except (OSError, KeyError, TypeError, ValueError):
        return []


def trim_media_spans(
    spans: list[MediaSpan], origin: float, start: float, end: float
) -> list[MediaSpan]:
    """Intersect combined spans with the packets actually copied into the trim."""
    clipped = []
    for span in spans:
        lo = max(start, span["video_start"])
        hi = min(end, span["video_start"] + span["duration"])
        if hi > lo:
            media = MediaSpan(
                file_name=span["file_name"],
                source_offset=span["source_offset"] + lo - span["video_start"],
                video_start=lo - origin,
                duration=hi - lo,
            )
            if span.get("continues"):
                media["continues"] = True
            clipped.append(media)
    return clipped


def camera_spans(video_path: str, files: list["RecordingFile"]) -> list[CameraSpan]:
    """Resolve the exact trim to camera timestamps, leaving timezone conversion to the sink.

    A span that continues the one before it starts at that span's end, not at its own
    file's start time: camera file names are whole seconds and can be off by several,
    while the join is exact. Only the first span of a run of joined segments uses its
    file's start time, so a tag maps the same way across every join."""
    by_name = {}
    for recording in files:
        name = recording.file_path.replace("\\", "/").rsplit("/", 1)[-1].casefold()
        if name in by_name:
            return []
        by_name[name] = recording
    result: list[CameraSpan] = []
    for span in read_media_spans(video_path):
        file = by_name.get(span["file_name"].casefold())
        if not file or not file.start_time:
            return []
        file_start = file.start_time.isoformat()
        if span.get("continues") and result:
            previous = result[-1]
            previous_end = datetime.fromisoformat(previous["file_start"]) + timedelta(
                seconds=previous["source_offset"] + previous["duration"]
            )
            file_start = (
                previous_end - timedelta(seconds=span["source_offset"])
            ).isoformat()
        offset, position, duration = (
            span["source_offset"],
            span["video_start"],
            span["duration"],
        )
        if not all(isfinite(value) for value in (offset, position, duration)):
            return []
        if offset < 0 or position < 0 or duration <= 0:
            return []
        result.append(
            CameraSpan(
                file_name=span["file_name"],
                file_start=file_start,
                source_offset=offset,
                video_start=position,
                duration=duration,
            )
        )
    return result


def match_playback_span(
    tagged_at: datetime, spans: list[PlaybackSpan]
) -> tuple[int, float] | None:
    """Resolve a tag only when it falls in exactly one camera span."""
    offsets = []
    for index, span in enumerate(spans):
        delta = (tagged_at - datetime.fromisoformat(span["wall_start"])).total_seconds()
        if 0 <= delta < span["duration"]:
            offsets.append((index, span["video_start"] + delta))
    return offsets[0] if len(offsets) == 1 else None
