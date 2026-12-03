"""Polling discovery processor that recovers missed YouTube uploads.

Scans the storage tree on an interval for groups at a completion status —
``ball_tracking_complete`` (legacy path) or ``pipeline_complete`` (the
config-driven pipeline) — or at ``pipeline_failed`` with the full-field video
not yet uploaded, and enqueues a ``YoutubeUploadTask`` to the
shared ``UploadProcessor``. This is the cross-app handoff point for
tray-driven setups (autocam), where processing runs in the tray (which has
no ``UploadProcessor``) and only flips state.json.

For in-process service setups the processor already queues uploads
directly; this processor's per-cycle dedupe set + the upload queue's own
dedupe make double-enqueue a no-op there.
"""

from __future__ import annotations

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
    #: How long before a group this processor queued, still unfinished, is
    #: queued again.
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
        if not self.config.youtube.enabled:
            return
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
            elif status == "pipeline_failed" and not _full_field_uploaded(
                group_dir, self.storage_path
            ):
                # Processing failed, but the full-field video still uploads.
                await self._recover_upload(group_dir, status)

    async def _recover_upload(self, group_dir: Path, status: str) -> None:
        # Keyed by status too: a group recovered while ``pipeline_failed``
        # (full-field only) must be queued again once a retry completes it.
        key = f"{group_dir}|{status}"
        last = self._recovered.get(key)
        # An upload that fails without raising is dropped from the queue and
        # the group keeps its status, so it is queued again -- not at once
        # (a broken upload would repeat every poll), after RETRY_AFTER_SEC.
        if last is not None and time.monotonic() - last < self.RETRY_AFTER_SEC:
            return
        from .tasks.upload import YoutubeUploadTask

        relative = os.path.relpath(str(group_dir), self.storage_path)
        task = YoutubeUploadTask(group_dir=relative)
        if self.upload_processor.get_item_key(task) in getattr(
            self.upload_processor, "_queued_items", ()
        ):
            # Queued or uploading already (e.g. the full-field upload of a
            # group whose retry just completed). add_work would drop this
            # request, so don't count it: look again next poll. The running
            # task also re-checks the status when it finishes.
            return
        await self.upload_processor.add_work(task)
        self._recovered[key] = time.monotonic()
        logger.info("UPLOAD_RECOVERY: queued YouTube upload for %s", group_dir.name)


def _full_field_uploaded(group_dir: Path, storage_path: str) -> bool:
    """Whether the group's full-field video is already on YouTube."""
    from video_grouper.models import DirectoryState

    try:
        return bool(
            DirectoryState(str(group_dir), storage_path)
            .get_uploaded_videos()
            .get("raw")
        )
    except Exception:  # noqa: BLE001 -- unreadable state: let the upload decide
        return False
