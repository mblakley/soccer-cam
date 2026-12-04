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
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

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


class ClipUploadFailedError(RuntimeError):
    """A cut clip's YouTube upload failed; the queue retries the task."""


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

    def forget_prefix(self, prefix: str) -> None:
        """Forget every saved upload whose key starts with *prefix*."""
        with _LEDGER_LOCK:
            data = self._read()
            gone = [k for k in data if k.startswith(prefix)]
            if gone:
                for k in gone:
                    del data[k]
                self._write(data)

    def forget_clip(self, clip_id: str, *, keep: str | None = None) -> dict[str, str]:
        """Forget every saved upload of *clip_id* (any render attempt) except
        *keep*; returns what was forgotten."""
        base = f"clip:{clip_id}"
        with _LEDGER_LOCK:
            data = self._read()
            gone = {
                k: v
                for k, v in data.items()
                if (k == base or k.startswith(base + ":")) and k != keep
            }
            if gone:
                for k in gone:
                    del data[k]
                self._write(data)
        return gone


class ClipProcessor(QueueProcessor):
    """Processes clip extraction and highlight compilation tasks."""

    ttt_retry_seconds = 15.0
    # Tries at reporting a reel "failed" before the task goes back to the queue
    # (with ttt_retry_seconds between them: about 5 minutes).
    highlight_report_attempts = 20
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
        self.upload_ledger = UploadLedger(storage_path)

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
            # Settled on the server (perhaps acknowledged just before a restart):
            # there is no upload left to reuse.
            self.upload_ledger.forget(f"clip:{task.clip_id}")
            return

        if task.status_to_report is None:
            generating = await self._retry_clip_api(
                lambda: self.api_client.update_clip(
                    task.clip_id, status="generating", strict=True
                )
            )
            if generating is None:
                return

            # An earlier attempt's upload YouTube accepted but TTT never
            # recorded: reuse it instead of cutting and uploading again.
            uploaded = await self._already_uploaded(f"clip:{task.clip_id}")
            if uploaded is not None:
                task.youtube_video_id = uploaded
                success = True
            else:
                success = await task.execute()
                if success:
                    task.youtube_video_id = await self._upload_clip(task)
            # A clip is watched on YouTube: without a video it is not ready.
            ready = success and bool(task.youtube_video_id)
            if success and not ready:
                self._retry_upload_or_give_up(task)
            task.status_to_report = "ready" if ready else "failed"

        if task.status_to_report == "ready" and not task.youtube_video_id:
            # A checkpoint from before 2026-12-04 can hold "ready" with no video.
            task.status_to_report = "failed"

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
        if updated is not None:
            self.upload_ledger.forget(f"clip:{task.clip_id}")
            logger.info(
                "CLIP_PROC: Clip %s %s", task.clip_id[:8], task.status_to_report
            )

    async def _process_leased_clip(
        self, task: ClipExtractionTask, plan: dict[str, Any]
    ) -> None:
        attempt_id = plan["attempt_id"]
        current_key = self._clip_ledger_key(task)

        def publishable() -> bool:
            # The footage this render was cut from is still the current source,
            # or the archive step removed it after the render was uploaded: that
            # upload is of the right footage and is still attached.
            return task.source_is_current() or (
                bool(task.youtube_video_id or self.upload_ledger.get(current_key))
                and _source_archived(task)
            )

        if task.status_to_report == "pending" or not publishable():
            # If we stopped after claiming earlier, let discovery submit the new cut.
            # An upload of the old cut must never be attached to the new one.
            self._forget_stale_upload(task)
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
            # This attempt is no longer ours (or the clip is settled): an upload
            # saved for it can never be attached.
            self.upload_ledger.forget(current_key)
            return
        # Uploads saved under an earlier attempt are of another render. So is one
        # saved by a version before 2026-12-04 under the bare clip id: it can't be
        # told apart from an older cut's, so it is dropped too. In the rare
        # upgrade-during-a-crash case that costs one duplicate upload, never a
        # wrong video.
        self._forget_stale_upload(task, keep=current_key)

        lost = asyncio.Event()
        heartbeat = asyncio.create_task(self._renew_clip_lease(claim, lost))
        try:
            if task.status_to_report is None:
                task.clip_start = owned["clip_start_offset"]
                task.clip_end = owned["clip_end_offset"]
                # This same render may already be on YouTube (accepted just before a
                # restart): reuse it rather than cut, and risk failing, again.
                uploaded = (
                    await self._already_uploaded(current_key) if publishable() else None
                )
                if uploaded is not None:
                    task.youtube_video_id = uploaded
                    task.status_to_report = "ready"
                elif task.source_is_current():
                    success = await task.execute()
                    if lost.is_set():
                        return
                    if success and task.source_is_current():
                        if await self._retry_clip_api(claim) is None or lost.is_set():
                            return
                        if task.source_is_current():
                            task.youtube_video_id = await self._upload_clip(task)
                            if not task.youtube_video_id:
                                self._retry_upload_or_give_up(task)
                            task.status_to_report = (
                                "ready" if task.youtube_video_id else "failed"
                            )
                    elif not success and task.source_is_current():
                        task.status_to_report = "failed"
                if task.status_to_report is None:
                    # The trim changed before the render could be uploaded.
                    task.status_to_report = "pending"

            async def finish() -> dict[str, Any] | None:
                if task.status_to_report != "pending" and not publishable():
                    if task.youtube_video_id:
                        logger.warning(
                            "CLIP_PROC: The source changed during publication. "
                            "The uploaded clip will not be attached."
                        )
                    task.status_to_report = "pending"
                    task.youtube_video_id = None
                await self._checkpoint_clip()
                if task.status_to_report != "pending" and not publishable():
                    task.status_to_report = "pending"
                    task.youtube_video_id = None
                    await self._checkpoint_clip()
                if task.status_to_report == "ready" and not task.youtube_video_id:
                    # A checkpoint from before 2026-12-04 can hold "ready" with no
                    # video.
                    task.status_to_report = "failed"
                    await self._checkpoint_clip()
                status = task.status_to_report
                assert status is not None
                if status == "pending":
                    self._forget_stale_upload(task)
                return await self.api_client.finish_clip(
                    task.clip_id, attempt_id, status, task.youtube_video_id
                )

            if await self._retry_clip_api(finish) is not None:
                self.upload_ledger.forget(current_key)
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

    @staticmethod
    def _clip_ledger_key(task: ClipExtractionTask) -> str:
        """Where an accepted upload of *task* is saved until TTT records it.

        A leased render is keyed by its lease attempt: only the same render
        (resumed after a restart) may reuse it. A new cut of the clip gets a new
        attempt, so an upload of replaced footage is never attached to it."""
        plan = task.render_plan
        if plan is not None:
            return f"clip:{task.clip_id}:{plan['attempt_id']}"
        return f"clip:{task.clip_id}"

    def _forget_stale_upload(
        self, task: ClipExtractionTask, *, keep: str | None = None
    ) -> None:
        """Drop saved uploads of this clip's other renders (or all, without *keep*)."""
        for key, stale in self.upload_ledger.forget_clip(
            task.clip_id, keep=keep
        ).items():
            logger.warning(
                "CLIP_PROC: Clip %s: discarding upload %s (%s) of another render; "
                "this cut is uploaded on its own",
                task.clip_id[:8],
                stale,
                key,
            )

    def _retry_upload_or_give_up(self, task: ClipExtractionTask) -> None:
        """The clip was cut but YouTube gave no video (often a passing failure:
        network, a server error). Raise so the queue tries again, until its
        retries run out; then the clip is reported failed."""
        if self.youtube_uploader is None:
            return  # nothing to upload to: failing is final
        if self._retry_counts.get(self.get_item_key(task), 0) < self._max_retries:
            raise ClipUploadFailedError(
                f"YouTube did not take clip {task.clip_id}; trying again"
            )

    async def _upload_clip(self, task: ClipExtractionTask) -> str | None:
        ledger_key = self._clip_ledger_key(task)
        uploaded = await self._already_uploaded(ledger_key)
        if uploaded is not None:
            return uploaded
        return await self._upload_to_youtube(
            ledger_key,
            task.clip_output_path,
            title=f"Clip {task.tag_id[:8]}",
            description=f"Moment clip from game session {task.game_session_id[:8]}",
            privacy_status=task.privacy_status,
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

    async def _fail_highlight(self, task: HighlightCompilationTask) -> None:
        """Report a reel failed; raise (so the task is retried) if the server didn't
        record it, rather than leave the reel "generating" forever."""
        # update_highlight returns None on any failure; wait out a short outage
        # (the reel's footage work is not redone) before handing it to the queue's
        # retries.
        for attempt in range(self.highlight_report_attempts):
            if attempt:
                await asyncio.sleep(self.ttt_retry_seconds)
            if (
                await self.api_client.update_highlight(
                    task.highlight_id, status="failed"
                )
                is not None
            ):
                return
        raise ServerUpdateFailedError(
            f"server did not record highlight {task.highlight_id} as failed"
        )

    async def _highlight_settled(self, task: HighlightCompilationTask) -> bool:
        """True when TTT already has a final result for this reel."""
        get = getattr(self.api_client, "get_highlight", None)
        if get is None:
            return False
        try:
            reel = await get(task.highlight_id)
        except Exception as exc:  # noqa: BLE001 -- unknown: build it as before
            logger.warning(
                "CLIP_PROC: could not check highlight %s: %s", task.highlight_id, exc
            )
            return False
        if reel is None:
            logger.info("CLIP_PROC: highlight %s no longer exists", task.highlight_id)
            return True
        return reel.get("status") in ("ready", "failed")

    async def _process_highlight(self, task: HighlightCompilationTask) -> None:
        """Compile a highlight reel, upload to YouTube, and update the API."""
        ledger_key = f"highlight:{task.highlight_id}"
        youtube_video_id = await self._already_uploaded(ledger_key)

        if youtube_video_id is None and await self._highlight_settled(task):
            # TTT already recorded this reel (a restart after it acknowledged
            # and the receipt was cleared, before the queue let go of the task):
            # don't compile and upload it again.
            return

        if youtube_video_id is None:
            success = await task.execute()

            if not success:
                await self._fail_highlight(task)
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
            if youtube_video_id is None:
                # A reel is watched on YouTube: without a video it is not ready.
                await self._fail_highlight(task)
                return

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
        self,
        ledger_key: str,
        video_path: str,
        title: str,
        description: str,
        privacy_status: str | None = None,
    ) -> str | None:
        """Upload a video to YouTube if the uploader is configured.

        ``privacy_status`` overrides ``[YOUTUBE] privacy_status`` for this upload.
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
                privacy_status=privacy_status or self.config.youtube.privacy_status,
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


def _source_archived(task: ClipExtractionTask) -> bool:
    """The clip's source file was removed by the archive step (the group is
    archived, or its folder is gone), not replaced by a new render."""
    if os.path.exists(task.trimmed_video_path):
        return False
    if not os.path.isdir(task.group_dir):
        return True
    from video_grouper.models import DirectoryState

    return DirectoryState(task.group_dir)._load_state().get("status") == "archived"
