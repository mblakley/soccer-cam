"""Poll for missed YouTube uploads and pending recording publications.

Scans the storage tree on an interval for groups at a completion status —
``ball_tracking_complete`` (legacy path) or ``pipeline_complete`` (the
config-driven pipeline) — or at ``pipeline_failed`` whose full-field video
is not yet uploaded and confirmed playable — and enqueues a
``YoutubeUploadTask`` to the
shared ``UploadProcessor``. This is the cross-app handoff point for
tray-driven setups (autocam), where processing runs in the tray (which has
no ``UploadProcessor``) and only flips state.json.

For in-process service setups the processor already queues uploads
directly; this processor's per-cycle dedupe set + the upload queue's own
dedupe make double-enqueue a no-op there.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path

from video_grouper.utils.config import Config

from .base_polling_processor import PollingProcessor
from .upload_processor import UploadProcessor

logger = logging.getLogger(__name__)


class UploadRecoveryProcessor(PollingProcessor):
    #: How long before a failed-processing group this processor queued, whose
    #: full-field video is still not up, is queued again (an upload that fails
    #: without raising leaves the group as it was).
    RETRY_AFTER_SEC = 30 * 60

    def __init__(
        self,
        storage_path: str,
        config: Config,
        upload_processor: UploadProcessor,
        poll_interval: int = 60,
    ):
        super().__init__(storage_path, config, poll_interval)
        self.upload_processor = upload_processor
        # key -> when this processor last queued it (time.monotonic()).
        self._recovered: dict[str, float] = {}

    async def discover_work(self) -> None:
        await self._discover_uploads()
        await self.upload_processor.recordings.retry_publications()

    async def _discover_uploads(self) -> None:
        groups_dir = Path(self.storage_path)
        for group_dir in groups_dir.iterdir():
            if not group_dir.is_dir():
                continue
            state_file = group_dir / "state.json"
            if not state_file.exists():
                continue
            try:
                with open(state_file) as f:
                    status = json.load(f).get("status")
            except (json.JSONDecodeError, OSError) as e:
                logger.error(
                    "UPLOAD_RECOVERY: error reading state.json for %s: %s",
                    group_dir.name,
                    e,
                )
                continue
            # Accept BOTH completion statuses: ``ball_tracking_complete``
            # (legacy path) and ``pipeline_complete`` (config-driven pipeline).
            if status in ("ball_tracking_complete", "pipeline_complete"):
                await self._recover_upload(group_dir, status)
            elif (
                status == "pipeline_failed"
                and self.config.youtube.enabled
                and _full_field_pending(group_dir, self.storage_path)
            ):
                # Processing failed, but the full-field video still uploads.
                await self._recover_upload(group_dir, status, retry=True)

    async def _recover_upload(
        self, group_dir: Path, status: str, *, retry: bool = False
    ) -> None:
        # Keyed by status too: a group recovered while ``pipeline_failed``
        # (full-field only) is queued again once a retry completes it.
        key = f"{group_dir}|{status}"
        from .tasks.upload import YoutubeUploadTask

        relative = os.path.relpath(str(group_dir), self.storage_path)
        task = YoutubeUploadTask(group_dir=relative)
        if self.upload_processor.get_item_key(task) in getattr(
            self.upload_processor, "_queued_items", ()
        ):
            # Queued or uploading already. add_work would drop this request,
            # so don't count it: look again next poll.
            return
        last = self._recovered.get(key)
        if (
            retry
            and last is not None
            and time.monotonic() - last >= self.RETRY_AFTER_SEC
        ):
            last = None
        if last is not None or not self.config.youtube.enabled:
            # A saved YouTube upload can be picked up again after a local
            # publication save error without re-running the provider upload.
            try:
                if not await asyncio.to_thread(
                    task.restore_completed_upload, self.storage_path
                ):
                    return
            except (OSError, ValueError) as e:
                logger.warning(
                    "UPLOAD_RECOVERY: could not restore %s: %s", group_dir, e
                )
                return
        await self.upload_processor.add_work(task)
        self._recovered[key] = time.monotonic()
        logger.info("UPLOAD_RECOVERY: queued YouTube upload for %s", group_dir.name)


def _full_field_pending(group_dir: Path, storage_path: str) -> bool:
    """Whether a failed group's full-field video still needs uploading or a
    YouTube answer (not yet confirmed playable)."""
    from video_grouper.models import DirectoryState

    try:
        state = DirectoryState(str(group_dir), storage_path)
        raw = state.get_uploaded_videos().get("raw")
        # Until it is published: a stop between YouTube's "it plays" and the
        # publication must not leave the game page without it.
        return not raw or state.get_full_field_published() != raw
    except Exception:  # noqa: BLE001 -- unreadable state: let the upload decide
        return True
