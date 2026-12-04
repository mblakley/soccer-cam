"""Poll for missed YouTube uploads and pending recording publications.

Scans the storage tree on an interval for groups at a completion status —
``ball_tracking_complete`` (legacy path) or ``pipeline_complete`` (the
config-driven pipeline) — and enqueues a ``YoutubeUploadTask`` to the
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
from pathlib import Path

from video_grouper.utils.config import Config

from .base_polling_processor import PollingProcessor
from .upload_processor import UploadProcessor

logger = logging.getLogger(__name__)


class UploadRecoveryProcessor(PollingProcessor):
    def __init__(
        self,
        storage_path: str,
        config: Config,
        upload_processor: UploadProcessor,
        poll_interval: int = 60,
    ):
        super().__init__(storage_path, config, poll_interval)
        self.upload_processor = upload_processor
        self._recovered: set[str] = set()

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
                await self._recover_upload(group_dir)

    async def _recover_upload(self, group_dir: Path) -> None:
        key = str(group_dir)
        from .tasks.upload import YoutubeUploadTask

        relative = os.path.relpath(str(group_dir), self.storage_path)
        task = YoutubeUploadTask(group_dir=relative)
        if key in self._recovered or not self.config.youtube.enabled:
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
        self._recovered.add(key)
        logger.info("UPLOAD_RECOVERY: queued YouTube upload for %s", group_dir.name)
