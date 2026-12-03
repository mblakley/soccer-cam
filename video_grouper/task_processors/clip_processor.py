"""
Queue processor that executes clip extraction and highlight compilation tasks.

Handles ClipExtractionTask (FFmpeg trim) and HighlightCompilationTask (FFmpeg concat),
then uploads results to YouTube and updates the API.
"""

import asyncio
import json
import logging
import os
import threading
import time

from video_grouper.api_integrations.moment_api_client import MomentApiClient
from video_grouper.utils.config import Config
from video_grouper.utils.youtube_upload import YouTubeUploadRejectedError

from .base_queue_processor import QueueProcessor
from .queue_type import QueueType
from .tasks.base_task import BaseTask
from .tasks.clips.clip_extraction_task import ClipExtractionTask
from .tasks.clips.highlight_compilation_task import HighlightCompilationTask

logger = logging.getLogger(__name__)

# Clips and highlights uploaded to YouTube whose id the server has not yet
# accepted, keyed "clip:<clip_id>" / "highlight:<highlight_id>".
UPLOAD_LEDGER_FILE = "clip_youtube_uploads.json"


# One ClipProcessor per install works its queue one item at a time, so the
# ledger is only shared between the event loop and the upload thread. A
# process-local lock is enough, and unlike a lock file it cannot be left
# behind by a crash.
_LEDGER_LOCK = threading.Lock()


class ServerUpdateFailedError(Exception):
    """The server did not confirm the update. Retryable: the queue runs the
    task again, and the saved YouTube id is reused rather than re-uploaded."""


class UploadLedger:
    """Remembers a YouTube id from the moment the upload is accepted until the
    server has recorded it, so a restart in between reuses the id instead of
    uploading the same clip again. Entries are removed once the server has
    the id, so the file only holds uploads in flight."""

    def __init__(self, storage_path: str):
        self.path = os.path.join(storage_path, UPLOAD_LEDGER_FILE)

    def _read(self) -> dict[str, str]:
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError(f"expected an object, got {type(data).__name__}")
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            # Writes are atomic, so this is outside damage. Keep the file for
            # recovery rather than overwrite the ids it may still hold.
            aside = f"{self.path}.unreadable-{int(time.time())}"
            logger.error(
                "CLIP_PROC: Could not read %s (%s); moved it to %s",
                self.path,
                exc,
                aside,
            )
            try:
                os.replace(self.path, aside)
            except OSError:
                pass
            return {}
        return data

    def _write(self, data: dict[str, str]) -> None:
        tmp = f"{self.path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def get(self, key: str) -> str | None:
        with _LEDGER_LOCK:
            value = self._read().get(key)
        return value if isinstance(value, str) and value else None

    def record(self, key: str, video_id: str) -> None:
        with _LEDGER_LOCK:
            data = self._read()
            data[key] = video_id
            self._write(data)

    def forget(self, key: str) -> None:
        with _LEDGER_LOCK:
            data = self._read()
            if data.pop(key, None) is not None:
                self._write(data)


class ClipProcessor(QueueProcessor):
    """Processes clip extraction and highlight compilation tasks."""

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
        self.upload_ledger = UploadLedger(storage_path)

    @property
    def queue_type(self) -> QueueType:
        return QueueType.CLIPS

    async def process_item(self, item: BaseTask) -> None:
        """Route to the appropriate handler based on task type."""
        if isinstance(item, ClipExtractionTask):
            await self._process_clip(item)
        elif isinstance(item, HighlightCompilationTask):
            await self._process_highlight(item)
        else:
            logger.warning("CLIP_PROC: Unknown task type: %s", type(item).__name__)

    async def _process_clip(self, task: ClipExtractionTask) -> None:
        """Extract a clip, optionally upload to YouTube, and update the API."""
        ledger_key = f"clip:{task.clip_id}"
        youtube_video_id = await self._already_uploaded(ledger_key)

        if youtube_video_id is None:
            # Mark as generating
            await self.api_client.update_clip(task.clip_id, status="generating")

            success = await task.execute()

            if not success:
                await self.api_client.update_clip(task.clip_id, status="failed")
                return

            # Upload to YouTube if configured
            youtube_video_id = await self._upload_to_youtube(
                ledger_key,
                task.clip_output_path,
                title=f"Clip {task.tag_id[:8]}",
                description=f"Moment clip from game session {task.game_session_id[:8]}",
            )

        # Update clip record
        recorded = await self.api_client.update_clip(
            task.clip_id,
            status="ready",
            file_path=task.clip_output_path,
            youtube_video_id=youtube_video_id,
        )
        if recorded is None:
            raise ServerUpdateFailedError(f"server did not record clip {task.clip_id}")
        self.upload_ledger.forget(ledger_key)
        logger.info("CLIP_PROC: Clip %s ready", task.clip_id[:8])

    async def _process_highlight(self, task: HighlightCompilationTask) -> None:
        """Compile a highlight reel, upload to YouTube, and update the API."""
        ledger_key = f"highlight:{task.highlight_id}"
        youtube_video_id = await self._already_uploaded(ledger_key)

        if youtube_video_id is None:
            success = await task.execute()

            if not success:
                await self.api_client.update_highlight(
                    task.highlight_id, status="failed"
                )
                return

            # Upload to YouTube if configured
            youtube_video_id = await self._upload_to_youtube(
                ledger_key,
                task.output_path,
                title=task.title,
                description=f"Highlight reel for {task.player_name}"
                if task.player_name
                else "",
            )

        # Update highlight record
        recorded = await self.api_client.update_highlight(
            task.highlight_id,
            status="ready",
            file_path=task.output_path,
            youtube_video_id=youtube_video_id,
        )
        if recorded is None:
            raise ServerUpdateFailedError(
                f"server did not record highlight {task.highlight_id}"
            )
        self.upload_ledger.forget(ledger_key)
        logger.info("CLIP_PROC: Highlight %s ready", task.highlight_id[:8])

    async def _already_uploaded(self, ledger_key: str) -> str | None:
        """The YouTube id of an earlier upload of this item, if it survived.

        Set when an earlier attempt's upload was accepted but the server did
        not record the id (a restart, a failed server update, or an error
        after acceptance). The video goes through the uploader's own
        processing check, which waits out YouTube's indexing delay: a video
        YouTube discarded or rejected is forgotten (and uploaded again by the
        caller), and if the check gets no answer the id is kept, because
        uploading again would most likely make a duplicate.
        """
        video_id = self.upload_ledger.get(ledger_key)
        if video_id is None or not self.youtube_uploader:
            return None
        if getattr(self.youtube_uploader, "skip_upload", False) is True:
            # Smoke-test mode: never call YouTube.
            return None
        try:
            settled = await asyncio.to_thread(
                self.youtube_uploader.confirm_upload_settled, video_id
            )
        except YouTubeUploadRejectedError as exc:
            logger.warning(
                "CLIP_PROC: %s upload %s rejected: %s", ledger_key, video_id, exc
            )
            settled = "discarded"
        if settled == "discarded":
            logger.warning(
                "CLIP_PROC: %s was uploaded as %s, which YouTube no longer has",
                ledger_key,
                video_id,
            )
            self.upload_ledger.forget(ledger_key)
            return None
        logger.info(
            "CLIP_PROC: %s is already on YouTube as %s; not uploading again",
            ledger_key,
            video_id,
        )
        return video_id

    async def _upload_to_youtube(
        self, ledger_key: str, video_path: str, title: str, description: str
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
                on_video_id=lambda vid: self.upload_ledger.record(ledger_key, vid),
            )
            if video_id:
                logger.info("CLIP_PROC: Uploaded to YouTube: %s", video_id)
                return video_id
        except Exception as exc:
            logger.error("CLIP_PROC: YouTube upload failed for %s: %s", video_path, exc)
        # No id came back, but YouTube may already have accepted the upload
        # (an error or a discard after acceptance). Decide from what it has.
        return await self._already_uploaded(ledger_key)
