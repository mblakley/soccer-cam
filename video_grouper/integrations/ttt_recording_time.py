"""Serialize camera clock times for TTT recording reports."""

from datetime import UTC, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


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
