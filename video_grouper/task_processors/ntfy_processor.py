"""
NTFY Queue Processor for handling NTFY questions and responses.

This processor acts as the central coordinator for NTFY interactions:
1. Maintains a queue of tasks to ask users
2. Sends questions through NTFY and waits for responses
3. Processes responses using task-specific logic
4. Handles startup processing of existing pending requests
5. Listens for responses via NTFY subscription API
"""

import asyncio
import logging
import os
from typing import Any

from video_grouper.models import MatchInfo
from video_grouper.models.match_info import details_entered
from video_grouper.task_processors.services.match_info_service import MatchInfoService
from video_grouper.task_processors.services.split_recording import held
from video_grouper.utils.config import Config
from video_grouper.utils.paths import get_combined_video_path, resolve_path

from .base_queue_processor import QueueProcessor
from .ntfy_answers import is_answered
from .queue_type import QueueType
from .services.ntfy_service import NtfyService
from .tasks.ntfy import BaseNtfyTask, NtfyTaskFactory

logger = logging.getLogger(__name__)


class NtfyProcessor(QueueProcessor):
    """
    Central coordinator for NTFY questions and responses.

    This processor:
    1. Maintains a queue of questions to ask users
    2. Sends questions through NTFY and waits for responses
    3. Processes responses and queues follow-up tasks
    4. Handles startup processing of existing pending requests
    """

    def __init__(
        self,
        storage_path: str,
        config: Config,
        ntfy_service: NtfyService,
        match_info_service: MatchInfoService,
        poll_interval: int = 30,
        video_processor: Any | None = None,
    ):
        """
        Initialize the NTFY queue processor.

        Args:
            storage_path: Path to storage directory
            config: Configuration object
            ntfy_service: NTFY service instance
            match_info_service: MatchInfo service instance
            poll_interval: How often to check for responses (in seconds)
            video_processor: Reference to video processor (default None)
        """
        super().__init__(storage_path, config)
        self.ntfy_service = ntfy_service
        self.match_info_service = match_info_service
        self.poll_interval = poll_interval
        self.video_processor = video_processor
        self._stopping = False
        self._response_events: dict[str, asyncio.Event] = {}
        # How often process_item wakes while waiting for a response, to notice
        # shutdown. An attribute (not a literal) so tests can shorten it.
        self._response_poll_timeout = 30.0

    @property
    def queue_type(self) -> QueueType:
        """Return the queue type for this processor."""
        return QueueType.NTFY

    def get_state_file_name(self) -> str:
        """Get the name of the unified NTFY state file."""
        return "ntfy_service_state.json"

    async def start(self) -> None:
        """Start the NTFY queue processor."""
        logger.info("Starting NTFY Queue Processor")
        await self._process_pending_requests_on_startup()
        await super().start()

    async def process_item(self, item: BaseNtfyTask) -> None:
        """
        Process a single NTFY task.

        Sends the notification, then blocks until the user responds. This
        ensures one video's questions are fully resolved before the next
        video's questions start.

        Note: task_done() is called by the base class _run() loop — do NOT
        call it here to avoid driving the internal counter negative.

        Args:
            item: BaseNtfyTask to process
        """
        logger.info(f"NTFY: Processing task: {item}")

        # Store the config in the task metadata for response processing
        if not item.metadata.get("config"):
            item.metadata["config"] = self.config

        if self._answered_on_the_page(item) or self._game_is_gone(item):
            return

        # Execute the task using its own execute method
        success = await item.execute()

        # Answered while the question was being made or sent.
        if self._answered_on_the_page(item):
            return

        if success:
            logger.info(
                f"NTFY: Successfully sent notification for task: {item}, waiting for response"
            )

            # Block indefinitely until user responds to this task.
            # NTFY responses should be very forgiving -- the user may not
            # respond for hours or days and that is fine.
            event = asyncio.Event()
            self._response_events[item.group_dir] = event

            try:
                while not event.is_set():
                    if self._stopping:
                        logger.info(
                            f"NTFY: Shutdown during wait for response to {item}"
                        )
                        return
                    try:
                        await asyncio.wait_for(
                            event.wait(), timeout=self._response_poll_timeout
                        )
                    except TimeoutError:
                        if self._game_is_gone(item):
                            return
                        logger.debug(f"NTFY: Still waiting for response to {item}")
                        continue
            finally:
                self._response_events.pop(item.group_dir, None)

            logger.info(f"NTFY: Response received and processed for task: {item}")
        else:
            logger.error(f"NTFY: Failed to send notification for task: {item}")
            # Mark as failed to send to prevent duplicate tasks and enable retry
            self.ntfy_service.mark_failed_to_send(
                item.group_dir, item.get_task_type(), item.metadata
            )
            # Raise so the base class retry logic handles re-queuing or removal
            raise RuntimeError(f"Failed to send NTFY notification for {item}")

    def _answered_on_the_page(self, item: BaseNtfyTask) -> bool:
        if not is_answered(item.group_dir, item.get_task_type()):
            return False
        logger.info(f"NTFY: {item} was answered on the status page; not asking")
        self.ntfy_service.mark_as_processed(item.group_dir)
        return True

    def _game_is_gone(self, item: BaseNtfyTask) -> bool:
        """Its folder was deleted or renamed: the question is dropped, or it would
        hold up every later game's. A drive that is unplugged comes back."""
        if os.path.isdir(resolve_path(item.group_dir, self.storage_path)):
            return False
        if not os.path.isdir(self.storage_path):
            return False
        logger.info(f"NTFY: The folder of {item} is gone; not asking about it")
        self.ntfy_service.clear_pending_task(item.group_dir)
        return True

    def cancel_questions(self, group_dir: str) -> None:
        """The recording's details were given on the status page: drop its open
        question, and go on with the next recording's."""
        wanted = os.path.normcase(os.path.abspath(group_dir))
        open_dirs = {*self.ntfy_service.get_pending_tasks(), *self._response_events}
        for known in {
            d for d in open_dirs if os.path.normcase(os.path.abspath(d)) == wanted
        } | {group_dir}:
            self.ntfy_service.mark_as_processed(known)
            self._signal_response_event(known)

    def allow_questions(self, group_dir: str) -> None:
        """The phone may be asked about this recording again."""
        wanted = os.path.normcase(os.path.abspath(group_dir))
        for known in self.ntfy_service.get_processed_directories():
            if os.path.normcase(os.path.abspath(known)) == wanted:
                self.ntfy_service.forget_processed(known)

    async def tell(self, title: str, message: str) -> bool:
        """A message without a question. False when it could not be sent."""
        return bool(
            await self.ntfy_service.send_notification(
                message=message, title=title, priority=4
            )
        )

    def get_item_key(self, item: BaseNtfyTask) -> str:
        """Get a stable dedup key for a BaseNtfyTask.

        Keyed on task_type + group_dir only — NOT hash(item). A per-instance
        hash made two equivalent enqueues (e.g. a fresh game_start_time task
        queued twice by racing startup-recovery and state-auditor passes)
        look distinct, so both ran and the user got two identical phone
        notifications for one game. There is never more than one in-flight
        question of a given type for a given directory: the iterative
        game-start / team-info follow-ups are executed inline, not re-queued.
        """
        return f"{item.get_task_type()}:{item.group_dir}"

    async def _process_pending_requests_on_startup(self) -> None:
        """Process any pending NTFY requests on startup."""
        from .tasks.ntfy.enums import NtfyStatus

        pending_tasks = self.ntfy_service.get_pending_tasks()
        if not pending_tasks:
            logger.info("No pending NTFY requests found on startup")
            return
        logger.info(f"Found {len(pending_tasks)} pending NTFY requests on startup")
        for group_dir, task_data in pending_tasks.items():
            task_type = task_data.get("task_type")
            status = task_data.get("status", "unknown")
            task_metadata = task_data.get("task_metadata", {})
            logger.info(
                f"Processing pending {task_type} request for {group_dir} (status: {status})"
            )
            if status == NtfyStatus.QUEUED.value:
                await self._recreate_queued_task(group_dir, task_type, task_metadata)
            elif (
                status == NtfyStatus.IN_PROGRESS.value or status == "waiting_for_input"
            ):
                logger.info(
                    f"Task {task_type} is in progress for {group_dir}, waiting for response"
                )
            else:
                logger.error(
                    f"Invalid pending task format for {group_dir}: status={status}, task_type={task_type}"
                )
                logger.error(
                    f"Expected status to be '{NtfyStatus.QUEUED.value}' or '{NtfyStatus.IN_PROGRESS.value}' or 'waiting_for_input', got '{status}'"
                )
                self.ntfy_service.clear_pending_task(group_dir)

    async def _recreate_queued_task(
        self, group_dir: str, task_type: str, metadata: dict[str, Any]
    ) -> None:
        """Recreate a task that was queued but not sent."""
        logger.info(f"Recreating queued task for {group_dir}: {task_type}")

        # Reconstruct the full metadata structure that the task factory expects
        full_metadata = {
            "combined_video_path": metadata.get("combined_video_path"),
            "config": {
                "ntfy": {
                    "topic": self.config.ntfy.topic,
                    "server_url": self.config.ntfy.server_url,
                    "enabled": self.config.ntfy.enabled,
                }
            },
        }

        # Add any additional metadata fields
        for key, value in metadata.items():
            if key not in ["combined_video_path"]:
                full_metadata[key] = value

        # Recreate the task using the task factory
        task = NtfyTaskFactory.create_task(
            task_type, group_dir, self.config, self.ntfy_service, full_metadata
        )
        if task:
            await self.add_work(task)
            logger.info(
                f"Successfully recreated task of type: {task_type} for {group_dir}"
            )
        else:
            logger.warning(
                f"Could not recreate task of type: {task_type} for {group_dir}"
            )

    async def _check_match_info_completion(
        self, group_dir: str, task_type: str = None, task_completed: bool = False
    ) -> None:
        """
        Check if match info has been populated for a directory or handle task completion.

        Args:
            group_dir: Directory to check
            task_type: Type of task that was completed (if task_completed=True)
            task_completed: Whether this is a task completion callback
        """
        if task_completed:
            # Handle task completion - remove from queue
            await self.remove_completed_task_from_queue(group_dir, task_type)
            return

        # Handle match info completion (original behavior)
        logger.info(f"NTFY_QUEUE: Checking match info completion for {group_dir}")

        # Safety check for services
        if not self.match_info_service:
            logger.warning(
                f"NTFY_QUEUE: Match info service not available for {group_dir}"
            )
            self._signal_response_event(group_dir)
            return

        if held(group_dir):
            logger.info(f"NTFY_QUEUE: {group_dir} waits for its games; not cutting it")
            self._signal_response_event(group_dir)
            return

        if await self.match_info_service.is_match_info_complete(group_dir):
            logger.info(f"NTFY_QUEUE: Match info is populated for {group_dir}")
            # Mark as processed in the NTFY service
            if self.ntfy_service:
                self.ntfy_service.mark_as_processed(group_dir)
            # Queue trim task if we have a combined video
            combined_path = get_combined_video_path(group_dir, self.storage_path)
            logger.info(f"NTFY_QUEUE: Checking for combined video at {combined_path}")
            logger.info(
                f"NTFY_QUEUE: Combined video exists: {os.path.exists(combined_path)}"
            )
            logger.info(
                f"NTFY_QUEUE: Video processor available: {self.video_processor is not None}"
            )

            if os.path.exists(combined_path) and self.video_processor:
                from .tasks.video import TrimTask

                match_info, _ = MatchInfo.get_or_create(group_dir, self.storage_path)
                trim_end = getattr(self.config.processing, "trim_end_enabled", False)
                trim_task = TrimTask.from_match_info(
                    group_dir, match_info, trim_end_enabled=trim_end
                )
                logger.info(f"NTFY_QUEUE: Created trim task: {trim_task}")

                await self.video_processor.add_work(trim_task)
                logger.info(f"Queued trim task for {group_dir}")
            else:
                logger.warning(
                    f"NTFY_QUEUE: Cannot queue trim task - combined video exists: {os.path.exists(combined_path)}, video processor available: {self.video_processor is not None}"
                )
        else:
            logger.info(f"NTFY_QUEUE: Match info is not populated for {group_dir}")
            # Get match info for logging purposes
            match_info, _ = MatchInfo.get_or_create(group_dir, self.storage_path)
            if match_info:
                logger.info(
                    f"NTFY_QUEUE: Match info fields - my_team_name: '{match_info.my_team_name}', opponent_team_name: '{match_info.opponent_team_name}', location: '{match_info.location}', start_time_offset: '{match_info.start_time_offset}'"
                )

        # Signal that the task response has been fully processed.
        # This unblocks process_item() which is waiting for the response.
        self._signal_response_event(group_dir)

    def _signal_response_event(self, group_dir: str) -> None:
        """Signal that a response has been fully processed for a group directory.

        This unblocks process_item() which is awaiting the response event.
        """
        event = self._response_events.get(group_dir)
        if event:
            event.set()
            logger.info(f"NTFY: Signaled response event for {group_dir}")

    async def save_state(self) -> None:
        # No-op: state is managed by NtfyService
        pass

    async def load_state(self) -> None:
        # No-op: state is managed by NtfyService
        pass

    async def stop(self) -> None:
        """Stop the NTFY queue processor."""
        logger.info("Stopping NTFY Queue Processor")
        self._stopping = True

        # Stop the main queue processing loop
        await super().stop()

    async def request_match_info_for_directory(
        self, group_dir: str, combined_video_path: str, force: bool = False
    ) -> bool:
        """
        Request match info for a combined directory.

        Args:
            group_dir: Directory path
            combined_video_path: Path to combined video
            force: Force request even if already processed

        Returns:
            True if tasks were added to queue, False otherwise
        """
        logger.info(f"NTFY_QUEUE: Requesting match info for {group_dir}")

        # Skip NTFY flow for short clips that aren't real games
        if not force and os.path.exists(combined_video_path):
            from video_grouper.utils.ffmpeg_utils import get_video_duration

            min_duration = getattr(
                getattr(self.config, "recording", None), "min_duration", None
            )
            duration = await get_video_duration(combined_video_path)
            if (
                duration is not None
                and min_duration is not None
                and duration < min_duration
            ):
                logger.info(
                    f"NTFY_QUEUE: Combined video too short "
                    f"({duration:.0f}s < {min_duration}s) for {group_dir}, "
                    f"skipping NTFY flow"
                )
                return False

        # Check if already processed or waiting
        if not force:
            if self.ntfy_service.has_been_processed(group_dir):
                logger.info(
                    f"NTFY_QUEUE: Directory {group_dir} already processed, skipping"
                )
                return False

            if self.ntfy_service.is_waiting_for_input(group_dir):
                logger.info(
                    f"NTFY_QUEUE: Already waiting for input for {group_dir}, skipping"
                )
                return False

            # Check if task failed to send and should be retried
            if self.ntfy_service.is_failed_to_send(group_dir):
                pending_task = self.ntfy_service.get_pending_tasks().get(group_dir, {})
                retry_count = pending_task.get("retry_count", 0)
                failed_at = pending_task.get("failed_at")

                # Retry after 30 seconds (for testing - could be configurable)
                if failed_at:
                    from datetime import datetime, timedelta

                    failed_time = datetime.fromisoformat(failed_at)
                    retry_after = failed_time + timedelta(seconds=30)

                    if datetime.now() < retry_after:
                        logger.info(
                            f"NTFY_QUEUE: Task failed to send for {group_dir}, retry in {retry_after - datetime.now()}"
                        )
                        return False
                    elif retry_count >= 5:  # Max 5 retries
                        logger.error(
                            f"NTFY_QUEUE: Task failed to send for {group_dir} after {retry_count} attempts, giving up"
                        )
                        self.ntfy_service.clear_pending_task(group_dir)
                        return False
                    else:
                        logger.info(
                            f"NTFY_QUEUE: Retrying failed task for {group_dir} (attempt {retry_count + 1})"
                        )
                        # Clear the failed status so we can recreate the task
                        self.ntfy_service.clear_pending_task(group_dir)

        # Check if match info is already populated
        match_info, _ = MatchInfo.get_or_create(group_dir)

        if not force and match_info and match_info.is_populated():
            logger.info(f"NTFY_QUEUE: Match info already populated for {group_dir}")
            self.ntfy_service.mark_as_processed(group_dir)
            return False

        # Get existing team info
        existing_info = {}
        if match_info:
            existing_info = match_info.get_team_info()

        tasks_added = False

        # Determine what team information is missing (check for empty values too)
        missing_fields = []
        if not existing_info.get("team_name") and not existing_info.get("my_team_name"):
            missing_fields.append("team name")
        if not existing_info.get("opponent_name") and not existing_info.get(
            "opponent_team_name"
        ):
            missing_fields.append("opponent team name")
        if not existing_info.get("location"):
            missing_fields.append("game location")

        # Add team info task if needed
        if missing_fields:
            from .tasks.ntfy import TeamInfoTask

            task = TeamInfoTask(
                group_dir,
                self.config,
                self.ntfy_service,
                combined_video_path,
                existing_info,
            )
            await self.add_work(task)
            tasks_added = True
            logger.info(f"Added team info task for {group_dir}")

        # Game start: phase detection is the default. For a whistle-capable
        # Reolink camera it sets match_info.start_time_offset from the detected
        # kickoff and we SKIP the NTFY "did the game start?" walk. It falls back
        # to the walk (returns False) for ntfy mode, a Dahua camera, or a
        # rejected / absent fit (decisions 1, 7, 8) — so the fallback path is
        # exactly today's behavior.
        from .phase_game_start import maybe_resolve_phase_game_start

        start_handled = await maybe_resolve_phase_game_start(
            group_dir, combined_video_path, self.config, self.storage_path
        )
        if details_entered(group_dir) or held(group_dir):
            # Given on the status page or in Team Tech Tools while the detector ran.
            self.ntfy_service.mark_as_processed(group_dir)
            return False
        if start_handled:
            logger.info(
                f"NTFY_QUEUE: phase detection set game start for {group_dir}; "
                f"skipping the NTFY game-start walk"
            )
            # Re-read so the end-time / direct-trim checks below see the offset
            # phase detection just wrote.
            match_info, _ = MatchInfo.get_or_create(group_dir, self.storage_path)
        else:
            from .tasks.ntfy import GameStartTask

            start_task = GameStartTask(
                group_dir,
                self.config,
                self.ntfy_service,
                combined_video_path,
                "00:00",
                0,
            )
            await self.add_work(start_task)
            tasks_added = True

        # Check if we should also ask for end time (only when trim_end_enabled)
        trim_end_enabled = getattr(self.config.processing, "trim_end_enabled", False)
        if trim_end_enabled and match_info and match_info.start_time_offset:
            from .tasks.ntfy import GameEndTask

            end_task = GameEndTask(
                group_dir,
                self.config,
                self.ntfy_service,
                combined_video_path,
                match_info.start_time_offset,
            )
            await self.add_work(end_task)
            tasks_added = True

        # Phase detection supplied the start time and no NTFY task remains to
        # drive trim queueing (team info was already present and end-trim is
        # off) — queue the trim directly so the game isn't stranded waiting for
        # a question that will never be asked. Mirrors the API-populated path.
        if start_handled and not tasks_added:
            await self._queue_trim_after_phase_start(group_dir, combined_video_path)
            tasks_added = True

        return tasks_added

    async def _queue_trim_after_phase_start(
        self, group_dir: str, combined_video_path: str
    ) -> None:
        """Queue a trim once phase detection has filled the only missing field.

        Reuses the same TrimTask path as ``_check_match_info_completion``; only
        runs when match info is now fully populated and the combined video and a
        video processor are both available.
        """
        if not (self.video_processor and os.path.exists(combined_video_path)):
            logger.warning(
                f"NTFY_QUEUE: cannot queue trim for {group_dir} after phase "
                f"start (combined exists: {os.path.exists(combined_video_path)}, "
                f"video processor: {self.video_processor is not None})"
            )
            return
        match_info, _ = MatchInfo.get_or_create(group_dir, self.storage_path)
        if not (match_info and match_info.is_populated()):
            return
        from .tasks.video import TrimTask

        trim_end = getattr(self.config.processing, "trim_end_enabled", False)
        trim_task = TrimTask.from_match_info(
            group_dir, match_info, trim_end_enabled=trim_end
        )
        await self.video_processor.add_work(trim_task)
        if self.ntfy_service:
            self.ntfy_service.mark_as_processed(group_dir)
        logger.info(
            f"NTFY_QUEUE: queued trim for {group_dir} after phase-detection game start"
        )

    async def request_phase_verify(self, group_dir: str) -> bool:
        """S3: start the phase verify-loop for a recording.

        Reads the detected boundaries from state.json, then queues a
        ``PhaseVerifyTask`` that walks each one (Correct / Not-Correct via NTFY,
        screenshot at the transition in trimmed-video time) and writes the verdict
        to the TTT ``phase_*_verified`` columns. Invoked from the reprocess
        consumer when TTT enqueues a ``verify_phases`` request. Returns False (no
        task queued) when there are no detected phases to verify."""
        import os
        from pathlib import Path

        from video_grouper.models import DirectoryState
        from video_grouper.task_processors.tasks.ntfy.phase_verify_task import (
            PhaseVerifyTask,
            sanitize_ttt_conn,
        )

        phases = DirectoryState(group_dir).get_game_phases() or {}
        times = phases.get("times") or {} if isinstance(phases, dict) else {}
        order = ("kickoff", "halftime", "second_half", "end")
        remaining = [[k, float(times[k])] for k in order if times.get(k) is not None]
        if not remaining:
            logger.info(
                "phase_verify: no detected phases for %s; nothing to verify", group_dir
            )
            return False

        video_path = None
        try:
            from video_grouper.task_processors.tasks.pipeline.utils import (
                get_ball_tracking_io_paths,
            )

            video_path, _ = get_ball_tracking_io_paths(Path(group_dir))
        except Exception as e:  # noqa: BLE001 — screenshots are optional
            logger.info(
                "phase_verify: no trimmed video for screenshots (%s); "
                "sending questions without images",
                e,
            )

        ttt_conn: dict = {}
        ttt_cfg = getattr(self.config, "ttt", None)
        if ttt_cfg is not None and getattr(ttt_cfg, "enabled", False):
            ttt_conn = sanitize_ttt_conn(ttt_cfg.model_dump())

        task = PhaseVerifyTask(
            group_dir=group_dir,
            config=self.config,
            ntfy_service=self.ntfy_service,
            video_path=video_path,
            remaining=remaining,
            recording_group_dir=os.path.basename(group_dir.rstrip("/\\")),
            storage_path=str(self.storage_path),
            ttt_conn=ttt_conn,
        )
        await self.add_work(task)
        logger.info(
            "phase_verify: queued verification of %d boundaries for %s",
            len(remaining),
            group_dir,
        )
        return True

    async def remove_completed_task_from_queue(
        self, group_dir: str, task_type: str
    ) -> None:
        """
        Remove a completed task from the queue when a response is received.

        This method is called by the NTFY service when a task response is processed.

        Args:
            group_dir: Directory associated with the task
            task_type: Type of task that was completed
        """
        # Item keys are stable (task_type:group_dir, see get_item_key), so
        # rebuild the key directly rather than scanning.
        item_key_to_remove = f"{task_type}:{group_dir}"
        if item_key_to_remove in self._queued_items:
            # Remove from _queued_items set
            self._queued_items.discard(item_key_to_remove)
            logger.info(
                f"NTFY: Removed completed task from queue: {item_key_to_remove}"
            )
        else:
            logger.warning(
                f"NTFY: Could not find task to remove from queue: {task_type} for {group_dir}"
            )
            logger.debug(f"NTFY: Current queued items: {self._queued_items}")

        # Save state to persist the queue change
        await self.save_state()
