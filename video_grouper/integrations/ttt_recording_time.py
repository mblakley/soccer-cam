"""Serialize camera clock times for TTT recording reports."""

from datetime import UTC, datetime
from zoneinfo import ZoneInfo


def recording_time_iso(
    value: datetime | str | None, timezone: str | None
) -> str | None:
    """Use the offset before a clock change for repeated or skipped wall times.

    An empty zone uses the PC's local clock rules on the recording date.
    """
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None  # Older state files can contain an invalid start time.
    if value.utcoffset() is None:
        value = value.replace(fold=0)
        if timezone:
            value = value.replace(tzinfo=ZoneInfo(timezone))
        else:
            # timestamp() interprets a naive wall time in the system local zone.
            value = datetime.fromtimestamp(value.timestamp(), UTC)
    return value.isoformat()
