"""
Queue processor that executes clip extraction and highlight compilation tasks.

Handles ClipExtractionTask (FFmpeg trim) and HighlightCompilationTask (FFmpeg concat),
then uploads results to YouTube and updates the API.
"""

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from video_grouper.api_integrations.moment_api_client import MomentApiClient
from video_grouper.utils.config import Config

from .base_queue_processor import QueueProcessor
from .queue_type import QueueType
from .tasks.base_task import BaseTask
from .tasks.clips.clip_extraction_task import ClipExtractionTask
from .tasks.clips.highlight_compilation_task import HighlightCompilationTask

logger = logging.getLogger(__name__)


class ClipProcessor(QueueProcessor):
    """Processes clip extraction and highlight compilation tasks."""

    ttt_retry_seconds = 15.0
    lease_renewal_seconds = 60.0

    def __init__(
        self,
        storage_path: str,
        config: Config,
        api_client: MomentApiClient,
        youtube_uploader=None,
    ):
        super().__init__(storage_path, config)
        self.api_client = api_client
        self.youtube_uploader = youtube_uploader

    @property
    def queue_type(self) -> QueueType:
        return QueueType.CLIPS

    def get_item_key(self, item: BaseTask) -> str:
        if isinstance(item, ClipExtractionTask):
            return item.clip_id
        return super().get_item_key(item)

    async def process_item(self, item: BaseTask) -> None:
        """Route to the appropriate handler based on task type."""
        if isinstance(item, ClipExtractionTask):
            await self._process_clip(item)
        elif isinstance(item, HighlightCompilationTask):
            await self._process_highlight(item)
        else:
            logger.warning("CLIP_PROC: Unknown task type: %s", type(item).__name__)

    async def _process_clip(self, task: ClipExtractionTask) -> None:
        """Finish or resume a clip, keeping its result until TTT acknowledges it."""
        if task.render_plan is not None:
            await self._process_leased_clip(task, task.render_plan)
            return

        clip = await self._retry_clip_api(
            lambda: self.api_client.get_clip(task.clip_id)
        )
        if clip is None or clip["status"] in {"ready", "failed"}:
            return

        if task.status_to_report is None:
            generating = await self._retry_clip_api(
                lambda: self.api_client.update_clip(
                    task.clip_id, status="generating", strict=True
                )
            )
            if generating is None:
                return

            success = await task.execute()
            if success:
                task.youtube_video_id = await self._upload_clip(task)
            task.status_to_report = "ready" if success else "failed"

        # Checkpoint the result before calling TTT. A restart can resume the
        # acknowledgement with the same YouTube ID.
        await self._checkpoint_clip()

        updated = await self._retry_clip_api(
            lambda: self.api_client.update_clip(
                task.clip_id,
                status=task.status_to_report,
                file_path=task.clip_output_path
                if task.status_to_report == "ready"
                else None,
                youtube_video_id=task.youtube_video_id,
                strict=True,
            )
        )
        if updated:
            logger.info(
                "CLIP_PROC: Clip %s %s", task.clip_id[:8], task.status_to_report
            )

    async def _process_leased_clip(
        self, task: ClipExtractionTask, plan: dict[str, Any]
    ) -> None:
        attempt_id = plan["attempt_id"]
        if task.status_to_report == "pending" or not task.source_is_current():
            # If we stopped after claiming earlier, let discovery submit the new cut.
            await self._retry_clip_api(
                lambda: self.api_client.finish_clip(
                    task.clip_id, attempt_id, "pending", None
                )
            )
            return

        async def claim() -> dict[str, Any] | None:
            return await self.api_client.claim_clip(task.clip_id, plan)

        owned = await self._retry_clip_api(claim)
        if owned is None:
            return

        lost = asyncio.Event()
        heartbeat = asyncio.create_task(self._renew_clip_lease(claim, lost))
        try:
            if task.status_to_report is None:
                task.clip_start = owned["clip_start_offset"]
                task.clip_end = owned["clip_end_offset"]
                if task.source_is_current():
                    success = await task.execute()
                    if lost.is_set():
                        return
                    if success and task.source_is_current():
                        if await self._retry_clip_api(claim) is None or lost.is_set():
                            return
                        if task.source_is_current():
                            task.youtube_video_id = await self._upload_clip(task)
                            task.status_to_report = "ready"
                    elif not success and task.source_is_current():
                        task.status_to_report = "failed"
                if task.status_to_report is None:
                    # The trim changed before the render could be uploaded.
                    task.status_to_report = "pending"

            async def finish() -> dict[str, Any] | None:
                if task.status_to_report != "pending" and not task.source_is_current():
                    if task.youtube_video_id:
                        logger.warning(
                            "CLIP_PROC: The source changed during publication. "
                            "The uploaded clip will not be attached."
                        )
                    task.status_to_report = "pending"
                    task.youtube_video_id = None
                await self._checkpoint_clip()
                if task.status_to_report != "pending" and not task.source_is_current():
                    task.status_to_report = "pending"
                    task.youtube_video_id = None
                    await self._checkpoint_clip()
                status = task.status_to_report
                assert status is not None
                return await self.api_client.finish_clip(
                    task.clip_id, attempt_id, status, task.youtube_video_id
                )

            await self._retry_clip_api(finish)
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)

    async def _renew_clip_lease(
        self, claim: Callable[[], Awaitable[dict[str, Any] | None]], lost: asyncio.Event
    ) -> None:
        while True:
            await asyncio.sleep(self.lease_renewal_seconds)
            try:
                if await self._retry_clip_api(claim) is not None:
                    continue
            except httpx.HTTPError:
                logger.warning("CLIP_PROC: Could not renew clip ownership")
            lost.set()
            return

    async def _checkpoint_clip(self) -> None:
        while not await self.save_state():
            await asyncio.sleep(self.ttt_retry_seconds)

    async def _upload_clip(self, task: ClipExtractionTask) -> str | None:
        return await self._upload_to_youtube(
            task.clip_output_path,
            title=f"Clip {task.tag_id[:8]}",
            description=f"Moment clip from game session {task.game_session_id[:8]}",
        )

    async def _retry_clip_api(
        self, request: Callable[[], Awaitable[dict[str, Any] | None]]
    ) -> dict[str, Any] | None:
        """Wait through transient TTT outages while the task remains on disk."""
        while True:
            try:
                return await request()
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status not in (408, 429) and status < 500:
                    raise
            except httpx.RequestError:
                pass
            await asyncio.sleep(self.ttt_retry_seconds)

    async def _process_highlight(self, task: HighlightCompilationTask) -> None:
        """Compile a highlight reel, upload to YouTube, and update the API."""
        success = await task.execute()

        if not success:
            await self.api_client.update_highlight(task.highlight_id, status="failed")
            return

        # Upload to YouTube if configured
        youtube_video_id = await self._upload_to_youtube(
            task.output_path,
            title=task.title,
            description=f"Highlight reel for {task.player_name}"
            if task.player_name
            else "",
        )

        # Update highlight record
        await self.api_client.update_highlight(
            task.highlight_id,
            status="ready",
            file_path=task.output_path,
            youtube_video_id=youtube_video_id,
        )
        logger.info("CLIP_PROC: Highlight %s ready", task.highlight_id[:8])

    async def _upload_to_youtube(
        self, video_path: str, title: str, description: str
    ) -> str | None:
        """Upload a video to YouTube if the uploader is configured.

        Returns the YouTube video ID, or None.
        """
        if not self.youtube_uploader:
            return None

        if not os.path.isfile(video_path):
            logger.warning("CLIP_PROC: Video file not found for upload: %s", video_path)
            return None

        try:
            # googleapiclient is sync; without asyncio.to_thread the upload
            # blocks the event loop shared by the auth server, tray status
            # poller, and other queue processors.
            video_id = await asyncio.to_thread(
                self.youtube_uploader.upload_video,
                video_path,
                title=title,
                description=description,
                privacy_status=self.config.youtube.privacy_status,
            )
            if video_id:
                logger.info("CLIP_PROC: Uploaded to YouTube: %s", video_id)
            return video_id
        except Exception as exc:
            logger.error("CLIP_PROC: YouTube upload failed for %s: %s", video_path, exc)
            return None
