"""
Combine task for combining multiple DAV files into a single MP4 video.
"""

import logging
import os
from dataclasses import dataclass
from typing import Any

from video_grouper.models import DirectoryState
from video_grouper.models.directory_state import skipped_file_names
from video_grouper.utils.ffmpeg_utils import (
    combine_videos,
    detect_audio_video_gaps,
    segment_overlap_cuts,
)
from video_grouper.utils.paths import (
    get_combined_video_path,
    resolve_path,
)

from .base_ffmpeg_task import BaseFfmpegTask

logger = logging.getLogger(__name__)


@dataclass(unsafe_hash=True)
class CombineTask(BaseFfmpegTask):
    """
    Task for combining multiple DAV files in a directory into a single combined MP4 video.

    Uses PyAV to concatenate files and convert to MP4 in one step.
    """

    group_dir: str

    @property
    def task_type(self) -> str:
        """Return the specific task type identifier."""
        return "combine"

    def get_item_path(self) -> str:
        """Return the group directory path."""
        return self.group_dir

    def serialize(self) -> dict[str, Any]:
        """
        Serialize the task for state persistence.

        Returns:
            Dictionary containing task data
        """
        return {"task_type": self.task_type, "group_dir": self.group_dir}

    def get_output_path(self) -> str:
        """
        Get the expected output path for the combined file.

        Returns:
            Path where the combined.mp4 file will be created
        """
        return get_combined_video_path(self.group_dir, self.storage_path)

    # File extensions that contain raw camera recordings to combine
    VIDEO_EXTENSIONS = (".dav", ".mp4")
    # Files produced by the pipeline itself that should not be combined
    EXCLUDE_PREFIXES = ("combined",)

    def get_dav_files(self) -> list[str]:
        """
        Get the list of video files to combine from the group directory.

        Supports .dav (Dahua) and .mp4 (Reolink) input files.
        Excludes pipeline-produced files like combined.mp4.

        Returns:
            Sorted list of video file paths
        """
        video_files = []
        group_dir_abs = resolve_path(self.group_dir, self.storage_path)
        skipped = skipped_file_names(group_dir_abs, self.storage_path)
        try:
            for filename in sorted(os.listdir(group_dir_abs)):
                if not filename.lower().endswith(self.VIDEO_EXTENSIONS):
                    continue
                if filename.lower().startswith(self.EXCLUDE_PREFIXES):
                    continue
                if filename.lower() in skipped:
                    logger.info("COMBINE: leaving out %s -- it was skipped.", filename)
                    continue
                video_files.append(os.path.join(group_dir_abs, filename))
        except FileNotFoundError:
            pass
        return video_files

    async def execute(self) -> bool:
        """
        Execute the combine task with proper file list creation and handle post-actions.

        Returns:
            True if command succeeded, False otherwise
        """
        # Segments whose audio is materially shorter than their video, detected
        # before combining. The combine itself pads each gap with silence (see
        # _combine_copy); VideoProcessor reads this list to warn the user. This is
        # a CHEAP metadata-only probe (container durations), not a decode.
        self.audio_gaps: list[dict] = []

        dav_files = self.get_dav_files()
        if not dav_files:
            await self._handle_task_failure()
            return False

        self.audio_gaps = detect_audio_video_gaps(dav_files)
        if self.audio_gaps:
            logger.warning(
                "COMBINE: %d segment(s) in %s have audio/video length mismatch: %s",
                len(self.audio_gaps),
                os.path.basename(self.group_dir),
                ", ".join(
                    f"{os.path.basename(g['path'])} "
                    f"({g['gap_seconds']:.0f}s {g.get('kind', 'short')})"
                    for g in self.audio_gaps
                ),
            )

        # NOTE: combine is a fast stream-copy and deliberately does NOT decode the
        # video to hunt for in-file (byte-complete-but-corrupt) HEVC corruption.
        # A full decode-probe of every segment costs ~realtime (90-150 min on a
        # 90-min game) and clean games would pay it for nothing. Instead the
        # corruption rides through the stream-copy and is caught REACTIVELY when a
        # downstream pipeline step first actually decodes the video and fails —
        # see video_grouper.task_processors.corrupt_recovery, which only then
        # localizes (decode-probe) and re-combines this segment list with the
        # corrupt region keyframe-cut via combine_videos(corrupt_starts=...).

        output_path = self.get_output_path()

        # Extract camera metadata from the group's state.json
        camera_name = None
        camera_type = None
        keep_seconds: dict[str, float] = {}
        try:
            dir_state = DirectoryState(self.group_dir)
            first_file = dir_state.get_first_file()
            if first_file and first_file.metadata:
                camera_name = first_file.metadata.get("camera_name")
                camera_type = first_file.metadata.get("camera_type")
            # Each segment is kept up to where the next begins: the camera
            # overlaps them by a few seconds at every roll.
            keep_seconds = segment_overlap_cuts(dir_state.start_times_for(dav_files))
        except Exception:
            pass  # Non-critical: metadata is optional

        try:
            # Pass file paths directly to combine_videos (PyAV-based). No
            # corrupt_starts here: combine never decodes, so it can't (and
            # shouldn't) localize corruption — that's the reactive recovery's job
            # if a downstream decode step fails.
            success = await combine_videos(
                dav_files,
                output_path,
                camera_name=camera_name,
                camera_type=camera_type,
                keep_seconds=keep_seconds,
            )

            if success:
                await self._handle_post_combine_actions()
            else:
                await self._handle_task_failure()

            return success

        except Exception as e:
            logger.error(f"COMBINE: Error during combine task execution: {e}")
            await self._handle_task_failure()
            return False

    async def _handle_post_combine_actions(self) -> None:
        """Handle post-combine actions like updating status and checking for trim readiness."""
        try:
            dir_state = DirectoryState(self.group_dir)

            logger.info(f"COMBINE: Successfully combined videos in {self.group_dir}")
            await dir_state.update_group_status("combined")

            # Match info gathering is triggered by VideoProcessor._on_combine_complete()
            # which fires async API lookups and NTFY questions after this task completes.

        except Exception as e:
            logger.error(f"COMBINE: Error in post-combine actions for {self}: {e}")

    async def _handle_task_failure(self) -> None:
        """Handle task failure by updating directory state."""
        try:
            dir_state = DirectoryState(self.group_dir)
            await dir_state.update_group_status(
                "combine_failed", error_message="Task execution failed"
            )
        except Exception as e:
            logger.error(f"COMBINE: Error handling task failure for {self}: {e}")

    def __str__(self) -> str:
        """String representation of the task."""
        return f"CombineTask({os.path.basename(self.group_dir)})"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CombineTask":
        """
        Create a CombineTask from serialized data.

        Args:
            data: Dictionary containing task data

        Returns:
            CombineTask instance
        """
        return cls(group_dir=data["group_dir"])

    @classmethod
    def deserialize(cls, data: dict[str, object]) -> "CombineTask":
        """
        Deserialize a CombineTask from its serialized data.

        Args:
            data: Dictionary containing serialized task data

        Returns:
            Deserialized CombineTask instance
        """
        return cls.from_dict(data)
