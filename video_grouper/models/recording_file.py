"""
Recording file model for camera file tracking.
"""

import logging
import os
from datetime import datetime
from typing import Any, TypedDict

logger = logging.getLogger(__name__)


class Metadata(TypedDict, total=False):
    """Represents metadata for a recording file."""

    # Camera-specific metadata
    channel: str
    stream_type: str  # "Main" or "Sub"
    file_size: int
    duration: str
    frame_rate: str
    resolution: str

    # The camera's settings when the recording was fetched, as the poller read
    # them: {version, source, read_at, model, firmware, blocks}. "recorded" is
    # added when the recording carries its own (utils/settings_note.py).
    camera_settings: dict[str, Any]

    # Custom metadata fields
    custom_fields: dict[str, str | int | float | bool]


class RecordingFile:
    """Represents a recording file from a camera."""

    def __init__(
        self,
        start_time: datetime,
        end_time: datetime,
        file_path: str,
        status: str = "pending",
        metadata: Metadata | None = None,
        skip: bool = False,
    ):
        """Initialize a recording file.

        Args:
            start_time: The start time of the recording
            end_time: The end time of the recording
            file_path: The path to the file on the camera
            status: The status of the recording
            metadata: Optional additional metadata about the file
            skip: Whether the recording should be skipped
        """
        self.start_time = start_time
        self.end_time = end_time
        self.file_path = file_path
        self.status = status
        self.metadata = metadata or {}
        self.screenshot_path = None
        self.skip = skip
        self.group_dir = None
        self.last_updated = datetime.now()
        # The most recent download error, and when it happened (ISO 8601).
        self.error_message: str | None = None
        self.last_failed_at: str | None = None
        # Retry rounds this download has exhausted. The queue retries a few
        # times in quick succession and then drops the item; each such round
        # counts once here, so a file the StateAuditor keeps re-queuing shows
        # how long it has been failing.
        self.failed_attempts: int = 0
        # Set only when a person chose to give up on this file (status
        # "skipped"); see directory_state.skip_download.
        self.skipped_at: str | None = None
        self.skipped_by: str | None = None
        self.skip_reason: str | None = None

    def __str__(self) -> str:
        """Return a human-readable string representation."""
        filename = (
            self.file_path.split("/")[-1] if "/" in self.file_path else self.file_path
        )
        time_range = f"{self.start_time.strftime('%H:%M:%S')}-{self.end_time.strftime('%H:%M:%S')}"
        return f"RecordingFile({filename}, {time_range}, {self.status})"

    def __repr__(self) -> str:
        """Return a detailed string representation."""
        return self.__str__()

    @property
    def mp4_path(self) -> str:
        """Returns the expected path for the MP4 file."""
        base, ext = os.path.splitext(self.file_path)
        if ext.lower() == ".mp4":
            return self.file_path
        return base + ".mp4" if ext.lower() == ".dav" else self.file_path + ".mp4"

    def to_dict(self) -> dict[str, str | int | bool | Metadata | None]:
        """Convert the recording file to a dictionary for serialization."""
        return {
            "task_type": "recording_file",
            "file_path": self.file_path,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "status": self.status,
            "metadata": self.metadata,
            "skip": self.skip,
            "screenshot_path": self.screenshot_path,
            "group_dir": self.group_dir,
            "last_updated": self.last_updated.isoformat(),
            "error_message": self.error_message,
            "last_failed_at": self.last_failed_at,
            "failed_attempts": self.failed_attempts,
            "skipped_at": self.skipped_at,
            "skipped_by": self.skipped_by,
            "skip_reason": self.skip_reason,
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, str | int | bool | Metadata | None]
    ) -> "RecordingFile":
        """Create a RecordingFile from a dictionary."""
        start_time = (
            datetime.fromisoformat(data["start_time"])
            if data.get("start_time")
            else None
        )
        end_time = (
            datetime.fromisoformat(data["end_time"]) if data.get("end_time") else None
        )

        file = cls(
            start_time=start_time,
            end_time=end_time,
            file_path=data["file_path"],
            status=data.get("status", "pending"),
            metadata=data.get("metadata", {}),
            skip=data.get("skip", False),
        )

        file.screenshot_path = data.get("screenshot_path")
        file.group_dir = data.get("group_dir")
        if "last_updated" in data and data["last_updated"]:
            file.last_updated = datetime.fromisoformat(data["last_updated"])
        file.error_message = data.get("error_message")
        file.last_failed_at = data.get("last_failed_at")
        try:
            file.failed_attempts = int(data.get("failed_attempts") or 0)
        except (TypeError, ValueError):
            file.failed_attempts = 0
        file.skipped_at = data.get("skipped_at")
        file.skipped_by = data.get("skipped_by")
        file.skip_reason = data.get("skip_reason")

        return file

    @classmethod
    def from_response(cls, response_text: str) -> list["RecordingFile"]:
        """Create a list of RecordingFile objects from a camera response.

        Args:
            response_text: The response text from the camera

        Returns:
            A list of RecordingFile objects
        """
        files = []
        for line in response_text.strip().split("\n"):
            if not line.strip():
                continue
            try:
                # Parse the line format: "path=xxx.dav&startTime=HH:MM:SS&endTime=HH:MM:SS"
                parts = {}
                for part in line.split("&"):
                    if "=" in part:
                        key, value = part.split("=", 1)
                        parts[key] = value

                path = parts.get("path", "")
                if not path.endswith((".dav", ".mp4")):
                    continue

                start_time = datetime.strptime(
                    parts.get("startTime", ""), "%Y-%m-%d %H:%M:%S"
                )
                end_time = datetime.strptime(
                    parts.get("endTime", ""), "%Y-%m-%d %H:%M:%S"
                )

                # Extract any other metadata from the parts
                metadata = {
                    k: v
                    for k, v in parts.items()
                    if k not in ["path", "startTime", "endTime"]
                }

                files.append(cls(start_time, end_time, path, metadata=metadata))
            except Exception as e:
                logger.error(f"Error parsing recording file: {e}")
                continue
        return files
