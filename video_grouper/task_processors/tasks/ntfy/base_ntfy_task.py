"""
Base class for NTFY tasks.

This provides the common interface and functionality for all NTFY tasks.
"""

import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, TypedDict

from video_grouper.models import MatchInfo
from video_grouper.task_processors.ntfy_answers import is_answered, tag_answer
from video_grouper.task_processors.queue_type import QueueType
from video_grouper.task_processors.services.ntfy_service import NtfyService
from video_grouper.task_processors.tasks.base_task import BaseTask
from video_grouper.utils.config import Config

logger = logging.getLogger(__name__)


class TaskMetadata(TypedDict, total=False):
    """Represents metadata for NTFY tasks."""

    # Task-specific metadata
    task_id: str
    created_at: str
    expires_at: str
    priority: str

    # Question-specific metadata
    question_type: str  # "team_info", "game_start", "game_end", etc.
    required_fields: list[str]

    # Response metadata
    response_count: int
    last_response: str

    # Custom metadata fields
    custom_fields: dict[str, str | int | float | bool]


@dataclass
class NtfyTaskResult:
    """Result of processing an NTFY task."""

    success: bool
    should_continue: bool = False
    message: str = ""
    metadata: TaskMetadata = field(default_factory=dict)


class BaseNtfyTask(BaseTask, ABC):
    """
    Base class for all NTFY tasks.

    This provides the common interface and functionality that all NTFY tasks
    should implement.
    """

    def __init__(
        self,
        group_dir: str,
        config: Config,
        ntfy_service: NtfyService,
        metadata: TaskMetadata | None = None,
    ):
        """
        Initialize the base NTFY task.

        Args:
            group_dir: Directory associated with the task
            config: Configuration object
            ntfy_service: NTFY service for sending notifications and managing state
            metadata: Additional metadata for the task
        """
        self.group_dir = group_dir
        self.config = config
        self.ntfy_service = ntfy_service
        self.metadata = metadata or {}
        self.created_at = datetime.now()

    @classmethod
    def queue_type(cls) -> QueueType:
        """Return the queue type for routing this task."""
        return QueueType.NTFY

    @property
    def task_type(self) -> str:
        """Return the specific task type identifier."""
        return self.get_task_type()

    def get_item_path(self) -> str:
        """Return the path of the item being processed."""
        return self.group_dir

    @staticmethod
    def _placeholder_config():
        """Build a minimal valid Config for a deserialized task.

        ``Config()`` cannot be called bare -- nine sections are required and
        it raises ValidationError. Both NTFY deserializers did exactly that,
        so restoring a persisted task threw before it could return. The real
        config is injected when the task is executed; this only has to be
        structurally valid.
        """
        from video_grouper.utils.config import (
            AppConfig,
            Config,
            LoggingConfig,
            NtfyConfig,
            PlayMetricsConfig,
            ProcessingConfig,
            RecordingConfig,
            StorageConfig,
            TeamSnapConfig,
            YouTubeConfig,
        )

        return Config(
            STORAGE=StorageConfig(path="."),
            RECORDING=RecordingConfig(),
            PROCESSING=ProcessingConfig(),
            LOGGING=LoggingConfig(),
            APP=AppConfig(),
            TEAMSNAP=TeamSnapConfig(),
            PLAYMETRICS=PlayMetricsConfig(),
            NTFY=NtfyConfig(),
            YOUTUBE=YouTubeConfig(),
        )

    def serialize(self) -> dict[str, object]:
        """Serialize the task for state persistence."""
        return {
            "task_type": self.get_task_type(),
            "group_dir": self.group_dir,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
        }

    async def execute(self) -> bool:
        """
        Execute the NTFY task.

        This method:
        1. Creates the question data
        2. Sends the notification via NTFY
        3. Marks the task as waiting for input
        4. Returns True if the notification was sent successfully

        Returns:
            True if the notification was sent successfully, False otherwise
        """
        try:
            logger.info(f"NTFY: Executing task: {self}")

            # Create the question data from the task
            question_data = await self.create_question()

            if not question_data:
                logger.warning(f"Task {self} returned empty question data")
                return False

            if is_answered(self.group_dir, self.get_task_type()):
                logger.info(f"NTFY: {self} was answered on the status page")
                return False

            # Send the notification via NTFY service (which ensures API is initialized)
            success = await self.ntfy_service.send_notification(
                message=question_data["message"],
                title=question_data["title"],
                tags=question_data["tags"],
                priority=question_data["priority"],
                image_path=question_data.get("image_path"),
                actions=[
                    {**action, "body": tag_answer(action["body"], self.group_dir)}
                    if action.get("body")
                    else action
                    for action in question_data.get("actions") or []
                ],
            )

            if success:
                # Mark as waiting for input in the NTFY service (this saves state to file)

                self.ntfy_service.mark_waiting_for_input(
                    self.group_dir,
                    self.get_task_type(),
                    self.metadata,  # Pass metadata directly as task_metadata
                )

                logger.info(f"NTFY: Successfully sent notification for task: {self}")
                return True
            else:
                logger.error(f"NTFY: Failed to send notification for task: {self}")
                return False

        except Exception as e:
            logger.error(f"NTFY: Error executing task {self}: {e}")
            return False

    @abstractmethod
    async def create_question(self) -> dict[str, Any]:
        """
        Create the question data for this task.

        Returns:
            Dictionary containing question data (message, title, tags, actions, etc.)
        """
        pass

    @abstractmethod
    async def process_response(self, response: str) -> NtfyTaskResult:
        """
        Process a response to this task.

        Args:
            response: The user's response

        Returns:
            NtfyTaskResult indicating success and whether to continue
        """
        pass

    @abstractmethod
    def get_task_type(self) -> str:
        """
        Get the type identifier for this task.

        Returns:
            String identifier for the task type
        """
        pass

    async def generate_screenshot(
        self, video_path: str, time_seconds: int
    ) -> str | None:
        """
        Generate a screenshot at the specified time.

        Args:
            video_path: Path to the video file
            time_seconds: Time offset in seconds

        Returns:
            Path to the generated screenshot, or None if failed
        """
        try:
            from datetime import timedelta

            from video_grouper.utils.ffmpeg_utils import create_screenshot

            # Convert seconds to time string
            time_str = str(timedelta(seconds=time_seconds)).split(".")[0]

            # Create temporary screenshot path
            formatted_datetime = datetime.now().strftime("%Y%m%d_%H%M%S")
            screenshot_path = os.path.join(
                os.path.dirname(video_path),
                f"temp_screenshot_{time_seconds}_{formatted_datetime}.jpg",
            )

            # Create screenshot
            screenshot_created = await create_screenshot(
                video_path, screenshot_path, time_offset=time_str
            )

            if screenshot_created:
                # Compress the screenshot to reduce file size
                compressed_path = await self._compress_image(
                    screenshot_path,
                    quality=60,  # Medium quality (0-100)
                    max_width=800,  # Reasonable width for mobile devices
                )

                # Clean up the original screenshot if compression created a new file
                if compressed_path != screenshot_path and os.path.exists(
                    screenshot_path
                ):
                    try:
                        os.remove(screenshot_path)
                    except Exception as e:
                        logger.warning(
                            f"Failed to remove original screenshot {screenshot_path}: {e}"
                        )

                return compressed_path
            else:
                logger.warning(
                    f"Failed to create screenshot at {time_str} for {video_path}"
                )
                return None

        except Exception as e:
            logger.error(
                f"Error generating screenshot for {video_path} at {time_seconds}s: {e}"
            )
            return None

    async def _compress_image(
        self,
        input_path: str,
        output_path: str | None = None,
        quality: int = 60,
        max_width: int = 800,
    ) -> str:
        """
        Compress an image to reduce file size using Pillow.

        Args:
            input_path: Path to the input image
            output_path: Path to save the compressed image (if None, will overwrite the input)
            quality: JPEG quality (0-100, lower means more compression)
            max_width: Maximum width of the output image

        Returns:
            Path to the compressed image
        """
        if not os.path.exists(input_path):
            logger.error(f"Input image not found: {input_path}")
            return input_path

        if output_path is None:
            from pathlib import Path

            path_obj = Path(input_path)
            output_path = str(path_obj.with_stem(f"{path_obj.stem}_compressed"))

        try:
            from PIL import Image

            img = Image.open(input_path)
            if img.width > max_width:
                ratio = max_width / img.width
                img = img.resize((max_width, int(img.height * ratio)), Image.LANCZOS)
            img.save(output_path, "JPEG", quality=quality)

            # Check if compression actually reduced the file size
            original_size = os.path.getsize(input_path)
            compressed_size = os.path.getsize(output_path)

            if compressed_size >= original_size:
                logger.info(
                    f"Compression did not reduce file size: {original_size} -> {compressed_size} bytes"
                )
                os.remove(output_path)
                return input_path

            logger.info(
                f"Successfully compressed image: {original_size} -> {compressed_size} bytes ({int(100 - compressed_size / original_size * 100)}% reduction)"
            )
            return output_path

        except Exception as e:
            logger.error(f"Error during image compression: {e}")
            return input_path

    async def get_video_duration(self, video_path: str) -> int | None:
        """
        Get video duration in seconds.

        Args:
            video_path: Path to the video file

        Returns:
            Duration in seconds, or None if failed
        """
        try:
            from video_grouper.utils.ffmpeg_utils import get_video_duration

            duration = await get_video_duration(video_path)

            # Convert duration to seconds if it's a string
            if isinstance(duration, str):
                try:
                    parts = list(map(int, duration.split(":")))
                    if len(parts) == 3:
                        return parts[0] * 3600 + parts[1] * 60 + parts[2]
                    elif len(parts) == 2:
                        return parts[0] * 60 + parts[1]
                    else:
                        return int(duration)
                except Exception:
                    logger.error(f"Could not parse duration string: {duration}")
                    return None

            return duration
        except Exception as e:
            logger.error(f"Error getting video duration for {video_path}: {e}")
            return None

    def get_match_info(self) -> MatchInfo:
        """
        Get or create the MatchInfo object for this task's directory.

        Returns:
            MatchInfo object
        """
        match_info = MatchInfo.get_or_create(self.group_dir)[0]
        if match_info:
            # Add group_dir to the match_info object so it can be saved
            match_info.group_dir = self.group_dir
        return match_info
