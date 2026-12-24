"""
Task for extracting a single clip from a trimmed video using FFmpeg.
"""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from video_grouper.utils.ffmpeg_utils import extract_clip

from ...queue_type import QueueType
from ..base_task import BaseTask

logger = logging.getLogger(__name__)


def source_version(path: str) -> tuple[int, int, int] | None:
    try:
        stat = os.stat(path)
        return stat.st_size, stat.st_mtime_ns, stat.st_ino
    except OSError:
        return None


@dataclass(unsafe_hash=True)
class ClipExtractionTask(BaseTask):
    """Extract a short clip from a trimmed video centered on a tagged moment."""

    tag_id: str
    clip_id: str
    game_session_id: str
    group_dir: str
    trimmed_video_path: str
    clip_start: float
    clip_end: float
    clip_output_path: str
    status_to_report: str | None = None
    youtube_video_id: str | None = None
    source_stamp: tuple[int, ...] | None = None
    render_plan: dict[str, Any] | None = field(default=None, hash=False)
    # YouTube privacy the server asked for this clip; None uses the configured default.
    privacy_status: str | None = None
    # Cuts of this attempt that began and never returned: the program stopped.
    interrupted_cuts: int = field(default=0, hash=False)

    def source_is_current(self) -> bool:
        from ...recording_locator import ready_broadcast_for, trimmed_raw_for

        raw = trimmed_raw_for(self.group_dir)
        return (
            self.source_stamp is not None
            and raw is not None
            and ready_broadcast_for(raw, self.group_dir) == self.trimmed_video_path
            and source_version(self.trimmed_video_path) == self.source_stamp
        )

    @classmethod
    def queue_type(cls) -> QueueType:
        return QueueType.CLIPS

    @property
    def task_type(self) -> str:
        return "clip_extraction"

    def get_item_path(self) -> str:
        return self.clip_output_path

    async def execute(self) -> bool:
        """Extract the requested frame window and publish the file atomically."""
        output = Path(self.clip_output_path)

        logger.info(
            "CLIP: Extracting %s → %s (%.1fs–%.1fs)",
            Path(self.trimmed_video_path).name,
            output.name,
            self.clip_start,
            self.clip_end,
        )

        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=output.parent, prefix=".moment-") as scratch:
                staged = Path(scratch) / output.name
                await extract_clip(
                    self.trimmed_video_path, self.clip_start, self.clip_end, str(staged)
                )
                staged.replace(output)
        except (OSError, RuntimeError) as exc:
            logger.error("CLIP: Failed to extract %s: %s", output, exc)
            return False

        logger.info("CLIP: Extracted clip %s", output)
        return True

    def serialize(self) -> dict[str, Any]:
        return {
            "task_type": self.task_type,
            "tag_id": self.tag_id,
            "clip_id": self.clip_id,
            "game_session_id": self.game_session_id,
            "group_dir": self.group_dir,
            "trimmed_video_path": self.trimmed_video_path,
            "clip_start": self.clip_start,
            "clip_end": self.clip_end,
            "clip_output_path": self.clip_output_path,
            "status_to_report": self.status_to_report,
            "youtube_video_id": self.youtube_video_id,
            "source_stamp": self.source_stamp,
            "render_plan": self.render_plan,
            "privacy_status": self.privacy_status,
            "interrupted_cuts": self.interrupted_cuts,
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> "ClipExtractionTask":
        return cls(
            tag_id=data["tag_id"],
            clip_id=data["clip_id"],
            game_session_id=data["game_session_id"],
            group_dir=data["group_dir"],
            trimmed_video_path=data["trimmed_video_path"],
            clip_start=float(data["clip_start"]),
            clip_end=float(data["clip_end"]),
            clip_output_path=data["clip_output_path"],
            status_to_report=data.get("status_to_report"),
            youtube_video_id=data.get("youtube_video_id"),
            source_stamp=tuple(data["source_stamp"])
            if data.get("source_stamp")
            else None,
            render_plan=data.get("render_plan"),
            privacy_status=data.get("privacy_status"),
            interrupted_cuts=int(data.get("interrupted_cuts") or 0),
        )

    def __str__(self) -> str:
        return (
            f"ClipExtractionTask(tag={self.tag_id[:8]}, "
            f"{self.clip_start:.1f}–{self.clip_end:.1f}s)"
        )
