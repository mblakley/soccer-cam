"""Serialize camera clock times for TTT recording reports."""

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from video_grouper.utils.recording_timeline import CameraSpan, PlaybackSpan


def recording_time_iso(
    value: datetime | str | None, timezone: str | None
) -> str | None:
    """Use the offset before a clock change for repeated or skipped wall times.

    A blank or unavailable zone uses the PC's clock rules on the recording date.
    """
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None  # Older state files can contain an invalid start time.
    if value.utcoffset() is not None:
        return value.isoformat()

    value = value.replace(fold=0)
    if timezone:
        try:
            camera_zone = ZoneInfo(timezone)
        except (ZoneInfoNotFoundError, ValueError):
            pass  # Use the PC's zone if the camera zone cannot be loaded.
        else:
            return value.replace(tzinfo=camera_zone).isoformat()

    # timestamp() interprets a naive wall time in the system local zone.
    return datetime.fromtimestamp(value.timestamp(), UTC).isoformat()


def playback_spans(spans: list[CameraSpan], timezone: str | None) -> list[PlaybackSpan]:
    """Convert saved camera times to the UTC timeline used by TTT."""
    if not spans or len(spans) > 4096:
        return []
    result = []
    try:
        for span in spans:
            stamp = recording_time_iso(span["file_start"], timezone)
            if stamp is None:
                return []
            wall_start = datetime.fromisoformat(stamp).astimezone(UTC) + timedelta(
                seconds=span["source_offset"]
            )
            result.append(
                PlaybackSpan(
                    wall_start=wall_start.isoformat(),
                    video_start=span["video_start"],
                    duration=span["duration"],
                )
            )
    except (OverflowError, ValueError, KeyError, TypeError):
        return []
    return result
