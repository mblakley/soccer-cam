"""
Game start time NTFY task.

This task handles asking users about when a game starts in a video.
"""

import logging
import os
from typing import Any

from video_grouper.task_processors.services.ntfy_service import NtfyService
from video_grouper.utils.config import Config

from .base_ntfy_task import BaseNtfyTask, NtfyTaskResult

logger = logging.getLogger(__name__)

# When the user confirms "Yes, game started at T", the actual start is
# somewhere between the previous "No" (T-5min) and T.  We back up by this
# buffer so the trim doesn't cut into the real start.  4 minutes works well
# with the 5-minute question interval — this value is INTRINSIC to the NTFY
# poll cadence, so do NOT tighten it here.  The phase-detection path resolves
# the kickoff far more precisely and uses its own, much smaller backup
# (PHASE_KO_TRIM_BACKUP_SECONDS in task_processors/phase_game_start.py).
GAME_START_BACKUP_SECONDS = 240  # 4 minutes


class GameStartTask(BaseNtfyTask):
    """
    Task for determining game start time.

    This task asks users about when a game starts in a video, starting from
    the beginning and moving forward in 5-minute intervals until the user
    identifies the start time.
    """

    def __init__(
        self,
        group_dir: str,
        config: Config,
        ntfy_service: NtfyService,
        combined_video_path: str,
        time_offset: str = "00:00",
        time_seconds: int = 0,
        storage_path: str | None = None,
    ):
        """
        Initialize the game start task.

        Args:
            group_dir: Directory associated with the task
            config: Configuration object
            ntfy_service: NTFY service for sending notifications
            combined_video_path: Path to the combined video file
            time_offset: Current time offset to ask about (e.g., "05:00")
            time_seconds: Current time in seconds
            storage_path: The storage folder. Kept in the metadata: a question
                answered after a restart is rebuilt with only the NTFY config.
        """
        if storage_path is None:
            storage = getattr(config, "storage", None)
            storage_path = getattr(storage, "path", None)
        if storage_path is None:
            # Recordings sit directly in the storage folder.
            storage_path = os.path.dirname(os.path.abspath(group_dir))
        metadata = {
            "combined_video_path": combined_video_path,
            "time_offset": time_offset,
            "time_seconds": time_seconds,
            "storage_path": storage_path,
            "config": {
                "ntfy": {
                    "topic": config.ntfy.topic,
                    "server_url": config.ntfy.server_url,
                    "enabled": config.ntfy.enabled,
                }
            },
        }
        super().__init__(group_dir, config, ntfy_service, metadata)
        self.combined_video_path = combined_video_path
        self.time_offset = time_offset
        self.time_seconds = time_seconds
        self.storage_path = storage_path

    def get_task_type(self) -> str:
        """Get the task type identifier."""
        from .enums import NtfyInputType

        return NtfyInputType.GAME_START_TIME.value

    async def create_question(self) -> dict[str, Any]:
        """
        Create the question data for asking about game start time.

        Returns:
            Dictionary containing question data
        """
        # Generate screenshot for the current time
        image_path = None
        if os.path.exists(self.combined_video_path):
            image_path = await self.generate_screenshot(
                self.combined_video_path, self.time_seconds
            )

        # Get NTFY config from metadata
        ntfy_config = self.metadata.get("config", {}).get("ntfy", {})
        topic = ntfy_config.get("topic", "")

        # On the very first (00:00) question, "Yes" means the game was ALREADY in
        # progress at the recording head -> truncated start (arrived late / start not
        # recorded). NTFY caps actions at 3 (already Yes/No/Not-a-Game), so we overload
        # the 0:00 "Yes" instead of adding a 4th button.
        first_frame = self.time_seconds == 0
        actions = [
            {
                "action": "http",
                "label": "Already started" if first_frame else "Yes",
                "url": f"https://ntfy.sh/{topic}",
                "method": "POST",
                "headers": {"Content-Type": "text/plain"},
                "body": (
                    f"Yes, already in progress at {self.time_offset}"
                    if first_frame
                    else f"Yes, game started at {self.time_offset}"
                ),
                "clear": True,
            },
            {
                "action": "http",
                "label": "No",
                "url": f"https://ntfy.sh/{topic}",
                "method": "POST",
                "headers": {"Content-Type": "text/plain"},
                "body": f"No, not yet at {self.time_offset}",
                "clear": True,
            },
            {
                "action": "http",
                "label": "Not a Game",
                "url": f"https://ntfy.sh/{topic}",
                "method": "POST",
                "headers": {"Content-Type": "text/plain"},
                "body": f"Not a game at {self.time_offset}",
                "clear": True,
            },
        ]

        message = (
            "Is the game already in progress at the very start of the recording? "
            "Tap 'Already started' if you arrived after kickoff / the start wasn't "
            "recorded; otherwise 'No'."
            if first_frame
            else f"Does the game start at {self.time_offset}? (Screenshot at {self.time_offset})"
        )
        return {
            "message": message,
            "title": f"Game Start Time - {self.time_offset}",
            "tags": ["game_start", "screenshot", self.time_offset],
            "priority": 4,
            "image_path": image_path,
            "actions": actions,
            "metadata": {
                "time_offset": self.time_offset,
                "time_seconds": self.time_seconds,
                "combined_video_path": self.combined_video_path,
            },
        }

    async def process_response(self, response: str) -> NtfyTaskResult:
        """
        Process a response to the game start time question.

        Args:
            response: The user's response

        Returns:
            NtfyTaskResult indicating success and whether to continue
        """
        response_lower = response.lower()

        if (
            "yes" in response_lower
            or "already in progress" in response_lower
            or "game started" in response_lower
        ):
            if self.time_seconds == 0:
                # "Yes" on the 00:00 frame = the game was already underway at the
                # recording head = truncated start. Trim at 0 and re-run the detector
                # with truncated_start=True so KO is pinned to 0 and HT/2H/END are
                # re-detected correctly (a mid-first-half whistle is NOT the kickoff).
                logger.info(
                    f"Truncated start (already in progress) for {self.group_dir}"
                )
                from video_grouper.task_processors.phase_game_start import (
                    PENDING,
                    RERUN,
                    resolve_truncated_start,
                )

                phases = await resolve_truncated_start(
                    self.group_dir,
                    self.combined_video_path,
                    self.config,
                    self.storage_path,
                    ntfy_service=self.ntfy_service,
                )
                return NtfyTaskResult(
                    success=True,
                    should_continue=False,
                    message={
                        RERUN: "Truncated start: trimmed at 00:00, phases re-run",
                        PENDING: "Truncated start: trimmed at 00:00; another "
                        "detection of this recording was running, so the phases "
                        "re-run is pending (the next phase detection applies it)",
                    }.get(
                        phases,
                        "Truncated start: trimmed at 00:00; phases NOT re-run (no "
                        "combined video, or the re-run failed or found nothing: see "
                        "the log)",
                    ),
                    metadata={"start_time_offset": "00:00", "truncated_start": True},
                )

            logger.info(f"Game started at {self.time_offset} for {self.group_dir}")

            # Back up from the confirmed time so the trim doesn't cut into
            # the real start (see GAME_START_BACKUP_SECONDS).
            actual_start_seconds = max(0, self.time_seconds - GAME_START_BACKUP_SECONDS)

            actual_start_offset = (
                f"{actual_start_seconds // 60:02d}:{actual_start_seconds % 60:02d}"
            )

            logger.info(
                f"Calculated actual start time: {actual_start_offset} (from {self.time_offset} minus 4 minutes)"
            )

            # Update match info with the calculated start time
            match_info = self.get_match_info()
            match_info.start_time_offset = actual_start_offset
            match_info.save()

            return NtfyTaskResult(
                success=True,
                should_continue=False,
                message=f"Game start time set to {actual_start_offset}",
                metadata={"start_time_offset": actual_start_offset},
            )

        elif "not a game" in response_lower:
            logger.info(f"Video is not a game for {self.group_dir}")
            # Persist the user's verdict to state.json. Without this, the
            # task gets cleared from pending_tasks but the group's
            # state.status stays at "combined" — so state_auditor's next
            # boot scan re-queues team_info / game_start_time questions
            # for the same group, and the user sees the question they
            # just answered. Recurring class of bug; we hit it on
            # 2026-05-09 with a 90-second test clip that asked for
            # team info four times across an afternoon.
            try:
                from video_grouper.models import DirectoryState

                dir_state = DirectoryState(self.group_dir)
                await dir_state.update_group_status("not_a_game")
                logger.info(f"GameStartTask: marked {self.group_dir} state=not_a_game")
            except Exception as exc:
                logger.error(
                    f"GameStartTask: failed to mark {self.group_dir} not_a_game: {exc}"
                )
            return NtfyTaskResult(
                success=True,
                should_continue=False,
                message="Video marked as not a game",
            )

        elif "no" in response_lower or "not yet" in response_lower:
            logger.info(
                f"Game has not started yet at {self.time_offset} for {self.group_dir}"
            )

            # Calculate next time offset (+5 minutes)
            next_time_seconds = self.time_seconds + 300  # Add 5 minutes (300 seconds)
            next_time_offset = (
                f"{next_time_seconds // 60:02d}:{next_time_seconds % 60:02d}"
            )

            logger.info(
                f"Will ask about next time: {next_time_offset} (+5 minutes from {self.time_offset})"
            )

            # Update our metadata for the next iteration
            self.time_offset = next_time_offset
            self.time_seconds = next_time_seconds
            self.metadata["time_offset"] = next_time_offset
            self.metadata["time_seconds"] = next_time_seconds
            self.metadata["previous_time"] = self.time_offset

            return NtfyTaskResult(
                success=True,
                should_continue=True,
                message=f"Will ask about {next_time_offset}",
                metadata={
                    "next_time_offset": next_time_offset,
                    "next_time_seconds": next_time_seconds,
                },
            )

        else:
            logger.info(f"Unhandled response for game start time: {response}")
            return NtfyTaskResult(
                success=False,
                should_continue=True,
                message=f"Unhandled response: {response}",
            )

    @classmethod
    def deserialize(cls, data: dict[str, object]) -> "GameStartTask":
        """
        Deserialize a GameStartTask from its serialized data.

        Args:
            data: Serialized task data

        Returns:
            Deserialized GameStartTask instance
        """
        # Extract required fields
        group_dir = data.get("group_dir", "")
        combined_video_path = data.get("combined_video_path", "")
        time_offset = data.get("time_offset", "00:00")
        time_seconds = data.get("time_seconds", 0)

        # Create a minimal config and ntfy_service for deserialization
        # These will be properly initialized when the task is executed
        from video_grouper.task_processors.services.ntfy_service import NtfyService

        # Create minimal config with required fields
        config = cls._placeholder_config()
        ntfy_service = NtfyService(config.ntfy, group_dir)

        return cls(
            group_dir=group_dir,
            config=config,
            ntfy_service=ntfy_service,
            combined_video_path=combined_video_path,
            time_offset=time_offset,
            time_seconds=time_seconds,
        )

    @classmethod
    def create_next_task(
        cls,
        current_task: "GameStartTask",
        next_time_offset: str,
        next_time_seconds: int,
    ) -> "GameStartTask":
        """
        Create the next task in the sequence.

        Args:
            current_task: The current task
            next_time_offset: The next time offset to ask about
            next_time_seconds: The next time in seconds

        Returns:
            New GameStartTask for the next time
        """
        return cls(
            group_dir=current_task.group_dir,
            config=current_task.config,
            ntfy_service=current_task.ntfy_service,
            combined_video_path=current_task.combined_video_path,
            time_offset=next_time_offset,
            time_seconds=next_time_seconds,
        )
