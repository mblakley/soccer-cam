"""
Trim task for trimming combined videos based on match information.
"""

import logging
import os
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from video_grouper.models import DirectoryState
from video_grouper.utils.ffmpeg_utils import trim_video
from video_grouper.utils.paths import get_combined_video_path, get_trimmed_video_path

from .base_ffmpeg_task import BaseFfmpegTask

logger = logging.getLogger(__name__)


@dataclass(unsafe_hash=True)
class TrimTask(BaseFfmpegTask):
    """
    Task for trimming a combined video based on match information.

    Uses FFmpeg to trim the video to the specified start and end times.
    """

    group_dir: str
    start_time: str  # Format: "HH:MM:SS"
    end_time: str | None = field(default=None)  # Format: "HH:MM:SS", None = no end trim

    @property
    def task_type(self) -> str:
        """Return the specific task type identifier."""
        return "trim"

    async def execute(self) -> bool:
        """
        Execute the trim task and handle post-actions.

        Returns:
            True if command succeeded, False otherwise
        """
        from video_grouper.models import MatchInfo
        from video_grouper.task_processors.full_field_lock import replacing_full_field

        # Get match info to extract team names and location
        match_info, _ = MatchInfo.get_or_create(self.group_dir)

        input_path = get_combined_video_path(self.group_dir, self.storage_path)
        output_path = get_trimmed_video_path(
            self.group_dir, match_info, self.storage_path
        )

        # Execute the FFmpeg command using the utility function
        # When end_time is None, trim_video omits the -t flag (no end trim)
        success = await trim_video(
            input_path,
            output_path,
            self.start_time,
            self.end_time,
            replacing=partial(replacing_full_field, self.group_dir, self.storage_path),
        )

        if success:
            await self._handle_post_trim_actions()
        else:
            await self._handle_task_failure()

        return success

    async def _handle_post_trim_actions(self) -> None:
        """Handle post-trim actions like updating status."""
        try:
            dir_state = DirectoryState(self.group_dir)
            logger.info(f"TRIM: Successfully trimmed video in {self.group_dir}")
            await dir_state.update_group_status("trimmed")

        except Exception as e:
            logger.error(f"TRIM: Error in post-trim actions for {self}: {e}")

    async def _handle_task_failure(self) -> None:
        """Handle task failure by updating directory state."""
        try:
            dir_state = DirectoryState(self.group_dir)
            await dir_state.update_group_status(
                "trim_failed", error_message="Task execution failed"
            )
        except Exception as e:
            logger.error(f"TRIM: Error handling task failure for {self}: {e}")

    def get_item_path(self) -> str:
        """Return the group directory path."""
        return self.group_dir

    def serialize(self) -> dict[str, Any]:
        """
        Serialize the task for state persistence.

        Returns:
            Dictionary containing task data
        """
        data = {
            "task_type": self.task_type,
            "group_dir": self.group_dir,
            "start_time": self.start_time,
        }
        if self.end_time is not None:
            data["end_time"] = self.end_time
        return data

    def get_output_path(self) -> str:
        """
        Get the expected output path for the trimmed file.

        Returns:
            Path where the trimmed file will be created
        """
        from video_grouper.models import MatchInfo

        match_info, _ = MatchInfo.get_or_create(self.group_dir)
        return get_trimmed_video_path(self.group_dir, match_info, self.storage_path)

    def __str__(self) -> str:
        """String representation of the task."""
        end = self.end_time or "end"
        return f"TrimTask({os.path.basename(self.group_dir)}, {self.start_time}-{end})"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrimTask":
        """
        Create a TrimTask from serialized data.

        Args:
            data: Dictionary containing task data

        Returns:
            TrimTask instance
        """
        # Handle both 'group_dir' and 'item_path' for backward compatibility
        group_dir = data.get("group_dir") or data.get("item_path")
        return cls(
            group_dir=group_dir,
            start_time=data["start_time"],
            end_time=data.get("end_time"),
        )

    @classmethod
    def deserialize(cls, data: dict[str, object]) -> "TrimTask":
        """
        Deserialize a TrimTask from its serialized data.

        Args:
            data: Dictionary containing serialized task data

        Returns:
            Deserialized TrimTask instance
        """
        return cls.from_dict(data)

    @classmethod
    def from_match_info(
        cls, group_dir: str, match_info, trim_end_enabled: bool = True
    ) -> "TrimTask":
        """
        Create a TrimTask from match information.

        Args:
            group_dir: Directory containing the combined video
            match_info: MatchInfo object with timing information
            trim_end_enabled: Whether to include end time trimming. An end a
                person set is always used.

        Returns:
            TrimTask instance
        """
        # Get start time from match_info (start_time_offset)
        start_time = match_info.get_start_offset()  # This returns HH:MM:SS format

        end_time = None
        if getattr(match_info, "end_entered", False) is True or (
            trim_end_enabled
            and getattr(match_info, "full_capture", False) is not True
            and getattr(match_info, "entered", False) is not True
        ):
            # Pass the game duration (not the absolute end position) so
            # _trim_video_sync can compute end_pts = start + duration without
            # double-counting the start offset.  The absolute end position in
            # the combined video is: start_offset + total_duration.
            total_duration_seconds = match_info.get_total_duration_seconds()
            end_time = cls._seconds_to_time(total_duration_seconds)

        return cls(group_dir=group_dir, start_time=start_time, end_time=end_time)

    @staticmethod
    def _time_to_seconds(time_str: str) -> int:
        """Convert HH:MM:SS time string to seconds."""
        try:
            parts = time_str.split(":")
            if len(parts) == 3:
                hours, minutes, seconds = map(int, parts)
                return hours * 3600 + minutes * 60 + seconds
            elif len(parts) == 2:
                minutes, seconds = map(int, parts)
                return minutes * 60 + seconds
            else:
                return 0
        except (ValueError, IndexError):
            return 0

    @staticmethod
    def _seconds_to_time(seconds: int) -> str:
        """Convert seconds to HH:MM:SS time string."""
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        secs = seconds % 60
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
