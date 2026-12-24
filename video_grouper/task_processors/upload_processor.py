import asyncio
import logging
import time
from pathlib import Path
from typing import Any

from video_grouper.integrations.recordings import IRecordingSink, StepReport
from video_grouper.integrations.recordings.base import PublicationSaveError
from video_grouper.integrations.recordings.sources.null import NullRecordingSink
from video_grouper.models import DirectoryState
from video_grouper.models.directory_state import UPLOAD_BLOCKED_STATUS
from video_grouper.pipeline.reprocess import read_reprocess_request
from video_grouper.pipeline.stabilization_publication import (
    PAGE_RETRY_SECONDS,
    RENDERED,
    drop_untrusted_upload,
    hold_unsent_page,
    kept_video_resend_due,
    note_page_published,
    note_result_reported,
    page_retry_wait,
    read_publication,
    record_outcome,
    record_upload,
    render_identity,
    render_stat,
    reopen_for_recheck,
    start_local_upload,
)
from video_grouper.utils.config import Config

from .base_queue_processor import QueueProcessor
from .full_field_lock import full_field_lock
from .queue_type import QueueType
from .tasks.upload import BaseUploadTask, YoutubeUploadTask
from .tasks.upload.youtube_upload_task import (
    _KIND_LABELS,
    BEFORE_TRIM_STATUSES,
    TRACKED_FOLLOWS_STATUSES,
)

logger = logging.getLogger(__name__)

# The requested render's upload waits; nothing to do for this task now.
_HOLD = object()


class UploadProcessor(QueueProcessor):
    """
    Task processor for upload operations (YouTube, etc.).
    Processes upload tasks sequentially.

    Runs in the main pipeline (headless). Uses stored YouTube OAuth tokens
    for uploads. If the token is expired and cannot be refreshed, sends
    an NTFY notification asking the user to re-authenticate via the tray app.
    """

    def __init__(
        self,
        storage_path: str,
        config: Config,
        ntfy_service: Any | None = None,
        archive_processor: Any | None = None,
    ):
        """Initialize the upload processor.

        Args:
            storage_path: Base storage path
            config: Application configuration
            ntfy_service: Optional NtfyService for playlist requests and auth notifications
            archive_processor: Optional ArchiveProcessor. A group is handed to
                it the moment its upload completes — pushed downstream inline
                rather than waiting for a sweep to notice.
        """
        super().__init__(storage_path, config)
        self.config = config
        self.ntfy_service = ntfy_service
        self.archive_processor = archive_processor
        # Where upload progress is reported; the app wires the real sink.
        self.recordings: IRecordingSink = NullRecordingSink()
        # Holds already logged at info level (repeats are logged at debug).
        self._holds_logged: set[tuple] = set()

    @property
    def queue_type(self) -> QueueType:
        """Return the queue type for this processor."""
        return QueueType.UPLOAD

    async def process_item(self, item: BaseUploadTask) -> None:
        """
        Process an upload task.

        Validates YouTube token before attempting upload. If the token is
        invalid and cannot be refreshed (headless - no browser), sends an
        NTFY notification and raises an error to trigger retry.

        Args:
            item: BaseUploadTask to process
        """
        try:
            logger.info(f"UPLOAD: Processing task: {item}")
            # Upload tasks carry group_dir RELATIVE to the storage path; the
            # reports below need the group's real folder, not one under the
            # working directory (only the Windows service runs from storage).
            group_dir = str(_group_path(item.get_item_path(), self.storage_path))
            publication: dict | None = None
            if isinstance(item, YoutubeUploadTask):
                # A retried task is the same object: start from nothing.
                item.begin_pass()
                if DirectoryState(group_dir).status in BEFORE_TRIM_STATUSES:
                    logger.info(
                        "UPLOAD: %s waits to be trimmed again; that queues its upload",
                        item.get_item_path(),
                    )
                    return
                gate = await self._requested_publication(item, Path(group_dir))
                if gate is _HOLD:
                    return
                publication = gate if isinstance(gate, dict) else None
                if not item.quiet_pass:
                    item.quiet_pass = await asyncio.to_thread(
                        _rechecking_blocked, group_dir
                    )
                # Its receipts are bound to this attempt in the write that
                # saves them (as the attempt is now, not when they are saved).
                item.publication = publication

            if _youtube_recheck_not_due(item, group_dir):
                # Uploaded and waiting on YouTube; the state auditor re-queues
                # it every minute, but the next check isn't due. Nothing to
                # do and nothing new to report.
                logger.debug("UPLOAD: %s waits on YouTube; not due", group_dir)
                return

            if not await self.recordings.prepare_publication(group_dir):
                logger.info("UPLOAD: waiting for publication destination for %s", item)
                return
            if isinstance(item, YoutubeUploadTask):
                # Shared with the team: the full-game videos use the team's
                # visibility ([YOUTUBE] team_game_privacy).
                item.team_game = await self.recordings.team_game(group_dir)

            if not getattr(item, "quiet_pass", False):
                await self.recordings.progress(
                    group_dir,
                    StepReport(
                        step_id="upload",
                        step_type="upload",
                        label="YouTube Upload",
                        status="running",
                    ),
                )

            # In mock mode, simulate successful upload without actual YouTube API calls
            if self.config.youtube.use_mock:
                logger.info(f"UPLOAD: Mock mode enabled - simulating upload for {item}")
                logger.info(f"UPLOAD: Successfully completed task: {item}")
                return

            try:
                restored = isinstance(
                    item, YoutubeUploadTask
                ) and await asyncio.to_thread(
                    item.restore_completed_upload, self.storage_path
                )
            except (OSError, ValueError) as e:
                raise PublicationSaveError(
                    f"Could not read saved uploads for {group_dir}"
                ) from e
            if not restored and not self.config.youtube.enabled:
                return
            if restored:
                success = True
            else:
                # Held while the game's videos are read (see full_field_lock).
                async with full_field_lock(group_dir, self.storage_path):
                    success = await self._upload_to_youtube(item)
            uploaded_id = getattr(item, "youtube_video_id", None)
            if publication and uploaded_id:
                # Only this attempt's own upload (bound to it when its receipt
                # was saved) counts; anything else has its receipt removed and
                # reports nothing.
                if not await asyncio.to_thread(
                    record_upload, Path(group_dir), publication, uploaded_id
                ):
                    logger.warning(
                        "UPLOAD: %s: another request replaced this upload attempt; "
                        "not publishing YouTube video %s (remove it if unwanted)",
                        group_dir,
                        uploaded_id,
                    )
                    return
                publication = {**publication, "uploaded_id": uploaded_id}

            if success:
                logger.info(f"UPLOAD: Successfully completed task: {item}")
                # Phase 0b: a successful upload proves the YouTube token is
                # valid, so any "needs re-auth" flag is stale. Clear it.
                from video_grouper.web.auth_status import clear_auth_needed

                if not restored:
                    clear_auth_needed(self.storage_path, "youtube")
                # The sink is Null when TTT is off.
                # Both videos of the recording: the processed one and the
                # trimmed full-field one. A recording that wasn't processed
                # has only the full-field video, which is still reported.
                yt_video_id = getattr(item, "youtube_video_id", None)
                if publication and not await asyncio.to_thread(
                    record_outcome,
                    Path(group_dir),
                    publication,
                    status="published",
                    video_id=yt_video_id,
                ):
                    # Never point the recording at the previous video or at
                    # an upload another attempt owns.
                    logger.warning(
                        "UPLOAD: no new playable upload for this stabilization request"
                    )
                    return
                raw_video_id = getattr(item, "raw_youtube_video_id", None)
                # A pass that only sends the game's publication again does not
                # report the upload step's completion again (a re-check whose
                # upload now plays does: that is new).
                # The tracked video is still to come: a "complete" upload would
                # show the whole recording as finished.
                tracked_follows = (
                    getattr(item, "full_field_only", False)
                    and DirectoryState(group_dir, self.storage_path).status
                    in TRACKED_FOLLOWS_STATUSES
                )
                recorded_at, sent = await self._publish(
                    group_dir,
                    yt_video_id,
                    raw_video_id,
                    item.playback_spans,
                    report_step=not getattr(item, "resend_only", False),
                    step_status="pending" if tracked_follows else "complete",
                )
                if (
                    yt_video_id
                    and sent is False
                    and await asyncio.to_thread(
                        hold_unsent_page, Path(group_dir), yt_video_id, time.time()
                    )
                ):
                    # The destination did not take the game's publication of
                    # the requested render's new video (e.g. not signed in):
                    # keep the group open to send it again, not complete.
                    logger.warning(
                        "UPLOAD: %s: the game's publication of %s was not sent; "
                        "trying again in %d minutes",
                        item.get_item_path(),
                        yt_video_id,
                        PAGE_RETRY_SECONDS // 60,
                    )
                    return

                if not publication and getattr(item, "full_field_only", False):
                    # Processing has not finished: the full-field video is
                    # published on its own, and the group keeps its status so
                    # its processing still runs (or stays retryable) and its
                    # source is not archived.
                    if raw_video_id and recorded_at is not None:
                        state = DirectoryState(group_dir, self.storage_path)
                        if tracked_follows:
                            await asyncio.to_thread(
                                state.set_upload_step_waits, raw_video_id
                            )
                        await asyncio.to_thread(
                            state.mark_full_field_published, raw_video_id
                        )
                    await self._after_full_field_only(item, group_dir)
                    return
                # Keep the group eligible for recovery until publication has
                # been sent or saved for retry outside the recording folder
                # (a requested render's new video too: until then a failed
                # save leaves it for the state auditor to publish again).
                if isinstance(item, YoutubeUploadTask) and (
                    yt_video_id or raw_video_id
                ):
                    if not await asyncio.to_thread(
                        _complete_unless_retried, group_dir, self.storage_path
                    ):
                        # A retry or another run started while this upload
                        # ran: leave the group to it (not complete, not
                        # archived; that run's own upload completes it).
                        logger.info(
                            "UPLOAD: a retry of %s started during the upload; "
                            "not completing it",
                            item.get_item_path(),
                        )
                        return

                # Hand the finished group straight to the archive queue.
                # Pushed inline here rather than left for a periodic sweep to
                # discover, so reclaiming disk follows publication directly.
                # The archive step re-checks everything that matters
                # (verification, the watermark guard), so a duplicate or
                # premature enqueue is harmless.
                # Upload tasks carry group_dir RELATIVE to the storage path;
                # the archive task needs it absolute (it refuses otherwise),
                # or it would resolve against the working directory.
                if self.archive_processor is not None:
                    try:
                        from .tasks.archive import ArchiveTask

                        await self.archive_processor.add_work(
                            ArchiveTask(group_dir=group_dir)
                        )
                    except Exception as e:  # noqa: BLE001
                        logger.warning(
                            "UPLOAD: could not queue archive for %s: %s",
                            item.get_item_path(),
                            e,
                        )
            elif getattr(item, "youtube_outcome", None) in ("waiting", "blocked"):
                if publication:
                    await self._requested_not_playable(item, group_dir, publication)
                    return
                await self._report_not_playable(item, group_dir)
            elif getattr(item, "youtube_outcome", None) in ("not_due", "superseded"):
                # Not due: nothing new. Superseded: the attempt that replaced
                # this one uploads and reports.
                pass
            else:
                logger.error(f"UPLOAD: Task execution failed: {item}")
                await self.recordings.progress(
                    group_dir,
                    StepReport(
                        step_id="upload",
                        step_type="upload",
                        label="YouTube Upload",
                        status="failed",
                        error=getattr(item, "failure_reason", None) or None,
                    ),
                )

        except Exception as e:
            from video_grouper.utils.youtube_upload import YouTubeQuotaError

            if isinstance(e, YouTubeQuotaError | PublicationSaveError):
                raise  # Let the queue hold for quota or retry local persistence.
            logger.error(f"UPLOAD: Error processing task {item}: {e}")

    async def _requested_publication(
        self, item: YoutubeUploadTask, group_dir: Path
    ) -> dict | None | object:
        """The requested render's open publication this upload serves.

        ``None``: the ordinary upload applies (no request owns the recording, its
        publication finished, or processing failed and only the full-field video
        uploads). ``_HOLD``: nothing to upload now (the requested render has not
        reached the upload yet, or its attempt has settled). Otherwise the
        publication, after checking that its tracked receipt is this attempt's
        own and that the render on disk is still the requested one.
        """
        from .tasks.upload.youtube_upload_task import tracked_view_pending

        status = DirectoryState(str(group_dir)).status
        if tracked_view_pending(status, str(group_dir)):
            return None
        active = read_reprocess_request(group_dir)
        if not active or not active.request_id:
            return None
        publication = read_publication(group_dir)
        if not publication or publication["request_id"] != active.request_id:
            self._log_hold(
                group_dir,
                ("render", active.request_id),
                "the render for request %s has not finished; its upload waits",
                active.request_id,
            )
            return _HOLD
        if publication["status"] == "published":
            wait = page_retry_wait(publication, time.time())
            if wait:
                self._log_hold(
                    group_dir,
                    ("page", publication.get("attempt")),
                    "the game's publication of the new video was not sent; "
                    "trying again within %d minutes",
                    int(wait // 60) + 1,
                )
                return _HOLD
            # Due again (wait 0): only the game's publication is sent again.
            item.quiet_pass = item.resend_only = wait == 0
            return None
        if publication["status"] == "local" and self.config.youtube.enabled:
            # Rendered while uploads were off; they are on now.
            started = await asyncio.to_thread(
                start_local_upload, group_dir, publication
            )
            if started is None:
                logger.info(
                    "UPLOAD: %s: the requested render changed as its upload "
                    "started; looking again at the next pass",
                    group_dir.name,
                )
                return _HOLD
            publication = started
        if publication["status"] == "blocked":
            reopened = await asyncio.to_thread(
                reopen_for_recheck, group_dir, publication, time.time()
            )
            if reopened is None:
                if kept_video_resend_due(publication, time.time()):
                    # Nothing uploaded, so no re-check repeats its report (a
                    # render that changed on disk): send it again, at most
                    # every 15 minutes and for a day, until the destination
                    # takes it (the state auditor queues the group each minute).
                    await self._report_blocked_kept_video(
                        group_dir, publication, publication.get("error")
                    )
                self._log_hold(
                    group_dir,
                    ("blocked", publication.get("attempt")),
                    "the requested render's upload is blocked (%s); the recording "
                    "keeps its previous video. YouTube is asked again every few "
                    "hours; restart from Upload to upload it again",
                    publication.get("error"),
                )
                return _HOLD
            logger.info(
                "UPLOAD: %s: asking YouTube again about blocked upload %s",
                group_dir.name,
                reopened.get("uploaded_id"),
            )
            publication = reopened
            # Only YouTube is asked again: nothing new to report unless it
            # plays, once the destination took the last report.
            item.quiet_pass = reopened.get("result_reported") is not False
        if publication["status"] != RENDERED:
            self._log_hold(
                group_dir,
                ("local", publication.get("attempt")),
                "YouTube uploads are off; the requested render uploads once "
                "they are on",
            )
            return _HOLD
        if await asyncio.to_thread(drop_untrusted_upload, group_dir, publication):
            return publication  # This attempt's own upload, being checked.
        _, processed = item._video_paths(str(group_dir))
        if not await asyncio.to_thread(_is_requested_render, processed, publication):
            error = "The requested render is unavailable or has changed"
            if await asyncio.to_thread(
                record_outcome, group_dir, publication, status="blocked", error=error
            ):
                logger.error(
                    "UPLOAD: %s: %s; the recording keeps its previous video",
                    group_dir.name,
                    error,
                )
                await self._report_blocked_kept_video(group_dir, publication, error)
            return _HOLD
        return publication

    async def _report_blocked_kept_video(
        self, group_dir: Path, publication: dict, error: str | None
    ) -> None:
        """Report that the blocked attempt leaves the recording on its previous
        video, and record whether the destination took the report (until it
        has, the next pass sends it again)."""
        delivered = await self._report_kept_video(
            str(group_dir), {**publication, "error": error}
        )
        try:
            await asyncio.to_thread(
                note_result_reported, group_dir, publication, delivered is not False
            )
        except (OSError, ValueError, TimeoutError) as e:
            logger.warning(
                "UPLOAD: %s: could not record whether the blocked upload was "
                "reported: %s",
                group_dir.name,
                e,
            )

    def _log_hold(self, group_dir: Path, key: tuple, message: str, *args) -> None:
        """Say why a requested render's upload waits: at info level the first
        time (per group and reason), then at debug, since the state auditor
        queues the upload again every minute."""
        full = (str(group_dir), *key)
        log = logger.debug if full in self._holds_logged else logger.info
        self._holds_logged.add(full)
        log("UPLOAD: %s: " + message, group_dir.name, *args)

    async def _publish(
        self,
        group_dir: str,
        tracked_id: str | None,
        raw_id: str | None,
        spans: dict,
        *,
        report_step: bool = True,
        step_status: str = "complete",
    ) -> tuple[Any, bool | None]:
        """Report the playable videos: the upload step (linked to the processed
        video, else the full-field one; not with *report_step* False, when it
        was reported before) and the game's publication. Records that the
        game's publication was sent or saved for delivery. Returns when the
        recording began (None if neither video is given or the start is
        unknown) and what the sink answered (see IRecordingSink.published):
        True sent, False not sent but may be later, None nothing to send."""
        tracked_url = f"https://youtu.be/{tracked_id}" if tracked_id else None
        raw_url = f"https://youtu.be/{raw_id}" if raw_id else None
        link_id = tracked_id or raw_id
        if report_step:
            await self.recordings.progress(
                group_dir,
                StepReport(
                    step_id="upload",
                    step_type="upload",
                    label="YouTube Upload",
                    status=step_status,
                    artifacts=(
                        {
                            "youtube_url": tracked_url or raw_url,
                            "youtube_video_id": link_id,
                        }
                        if link_id
                        else None
                    ),
                ),
            )
        recorded_at = _first_recording_start(group_dir) if link_id else None
        if recorded_at is None:
            return None, None
        sent = await self.recordings.published(
            group_dir,
            tracked_url,
            recorded_at,
            full_field_video_url=raw_url,
            **({"playback_spans": spans} if spans else {}),
        )
        if sent and tracked_id:
            try:
                await asyncio.to_thread(
                    note_page_published, Path(group_dir), tracked_id
                )
            except (OSError, ValueError) as e:
                raise PublicationSaveError(
                    f"Could not record the publication of {group_dir}"
                ) from e
        await self._watch_published(
            group_dir, {"processed": tracked_id, "raw": raw_id}, recorded_at
        )
        return recorded_at, None if sent is None else bool(sent)

    async def _requested_not_playable(
        self, item: YoutubeUploadTask, group_dir: str, publication: dict
    ) -> None:
        """The requested render's attempt uploaded, but YouTube does not play
        all of it. It is judged on the stabilized video alone: if that plays and
        only the full-field video is blocked, the stabilized video is published
        (the full-field one is re-checked like any blocked game's). Otherwise
        the attempt is blocked and the recording keeps its previous video."""
        uploaded_id = item.youtube_video_id
        reason = item.youtube_reason
        if item.youtube_outcome != "blocked":
            logger.info(
                "UPLOAD: %s: the requested render's upload is not playable yet. %s",
                item.get_item_path(),
                reason,
            )
            return
        if uploaded_id and item.youtube_ready_ids.get("processed") == uploaded_id:
            if not await asyncio.to_thread(
                record_outcome,
                Path(group_dir),
                publication,
                status="published",
                video_id=uploaded_id,
            ):
                logger.warning(
                    "UPLOAD: no new playable upload for this stabilization request"
                )
                return
            logger.warning(
                "UPLOAD: %s: publishing the stabilized video; the full-field video "
                "will not play. %s",
                item.get_item_path(),
                reason,
            )
            spans = item.playback_spans or {}
            await self._publish(
                group_dir,
                uploaded_id,
                None,
                {"tracked": spans["tracked"]} if spans.get("tracked") else {},
            )
            if item.youtube_newly_blocked:
                await self._send_blocked_notice(item, reason)
            return
        if not await asyncio.to_thread(
            record_outcome,
            Path(group_dir),
            publication,
            status="blocked",
            error=reason,
        ):
            return
        logger.error(
            "UPLOAD: %s: the requested render will not play; the recording keeps "
            "its previous video. %s",
            item.get_item_path(),
            reason,
        )
        rechecking = bool(publication.get("rechecks"))
        if rechecking and publication.get("result_reported") is not False:
            # Reported and told once per attempt, not at every later re-check:
            # the upload step already shows the previous video, and TTT raises
            # an alert for each completion report it takes.
            return
        # The first time, or a re-check after the report did not reach the
        # destination (e.g. TTT was unreachable): report it (again).
        delivered = await self._report_kept_video(
            group_dir, {**publication, "error": reason}
        )
        if not rechecking:
            # The camera manager is told once per attempt.
            await self._send_blocked_notice(item, reason)
        try:
            await asyncio.to_thread(
                note_result_reported,
                Path(group_dir),
                publication,
                delivered is not False,
            )
        except (OSError, ValueError, TimeoutError) as e:
            logger.warning(
                "UPLOAD: %s: could not record whether the blocked upload was "
                "reported: %s",
                item.get_item_path(),
                e,
            )

    async def _send_blocked_notice(self, item: BaseUploadTask, reason: str) -> None:
        if not self.ntfy_service:
            return
        try:
            await self.ntfy_service.send_notification(
                title="YouTube video blocked",
                message=f"{item.get_item_path()}: {reason}",
            )
        except Exception as ntfy_err:  # noqa: BLE001
            logger.warning(
                "UPLOAD: could not send blocked-video notification: %s", ntfy_err
            )

    async def _report_kept_video(
        self, group_dir: str, publication: dict
    ) -> bool | None:
        """A blocked requested render leaves the recording on its previous
        video: say so on the upload step instead of leaving it running.
        Returns whether the destination took the report (see
        IRecordingSink.progress)."""
        previous = publication.get("previous_video_id")
        return await self.recordings.progress(
            group_dir,
            StepReport(
                step_id="upload",
                step_type="upload",
                label="YouTube Upload",
                status="complete" if previous else "failed",
                error=publication.get("error") if not previous else None,
                artifacts=(
                    {
                        "youtube_url": f"https://youtu.be/{previous}",
                        "youtube_video_id": previous,
                    }
                    if previous
                    else None
                ),
            ),
        )

    async def finish_full_field_step(self, group_dir: str, video_id: str) -> bool:
        """Report the upload step finished with the published full-field video:
        processing failed or was cancelled, so no tracked video follows.
        Returns False when the report did not reach the destination."""
        url = f"https://youtu.be/{video_id}"
        delivered = await self.recordings.progress(
            group_dir,
            StepReport(
                step_id="upload",
                step_type="upload",
                label="YouTube Upload",
                status="complete",
                artifacts={"youtube_url": url, "youtube_video_id": video_id},
            ),
        )
        if delivered is False:
            return False
        await asyncio.to_thread(
            DirectoryState(group_dir, self.storage_path).set_upload_step_waits, None
        )
        return True

    async def _after_full_field_only(
        self, item: YoutubeUploadTask, group_dir: str
    ) -> None:
        """Processing may have finished while the full-field video uploaded
        (that takes an hour or more). Its own upload request was dropped then,
        because this task held the group's queue slot: upload the processed
        video now, once."""
        from .tasks.upload.youtube_upload_task import tracked_view_pending

        try:
            status = DirectoryState(group_dir, self.storage_path).status
        except Exception as e:  # noqa: BLE001 -- recovery queues it later
            logger.warning("UPLOAD: could not re-read %s: %s", group_dir, e)
            return
        if tracked_view_pending(status, group_dir):
            logger.info(
                "UPLOAD: published the full-field video of %s; processing "
                "has not finished (status %s), so the group keeps its status",
                item.get_item_path(),
                status,
            )
            return
        logger.info(
            "UPLOAD: processing of %s finished during the full-field upload; "
            "uploading the processed video",
            item.get_item_path(),
        )
        await self.process_item(YoutubeUploadTask(group_dir=item.group_dir))

    async def _upload_to_youtube(self, item: BaseUploadTask) -> bool:
        from video_grouper.utils.youtube_upload import (
            ensure_valid_token,
            get_youtube_paths,
        )
        from video_grouper.web.auth_status import write_auth_needed

        credentials_file, token_file = get_youtube_paths(self.storage_path)
        token_valid, message = ensure_valid_token(credentials_file, token_file)
        if not token_valid:
            logger.error("UPLOAD: YouTube auth issue: %s", message)
            write_auth_needed(self.storage_path, "youtube", message)
            if self.ntfy_service:
                try:
                    await self.ntfy_service.send_notification(
                        title="YouTube Authentication Required", message=message
                    )
                except Exception as e:
                    logger.warning("UPLOAD: Failed to send auth notification: %s", e)
            raise RuntimeError(f"YouTube authentication failed: {message}")

        task_options = (
            {"finalize_group": False} if isinstance(item, YoutubeUploadTask) else {}
        )
        return await item.execute(
            youtube_config=self.config.youtube,
            ntfy_service=self.ntfy_service,
            storage_path=self.storage_path,
            teams=getattr(self.config, "teams", None),
            **task_options,
        )

    async def _report_not_playable(self, item: BaseUploadTask, group_dir: str) -> None:
        """The videos are uploaded but YouTube will not play (all of) them yet.

        Still processing: the upload step stays "running", with the reason.
        Blocked: the step "failed" with the reason, the camera manager is told
        once, and only the videos that do play are published -- never a link
        to a video that won't play.
        """
        outcome = item.youtube_outcome
        reason = item.youtube_reason
        ready = item.youtube_ready_ids or {}
        ids = {
            "processed": getattr(item, "youtube_video_id", None),
            "raw": getattr(item, "raw_youtube_video_id", None),
        }
        still_blocked = (
            getattr(item, "quiet_pass", False)
            and outcome == "blocked"
            and not item.youtube_newly_blocked
            and getattr(item, "youtube_unchanged", False)
        )
        if still_blocked:
            # A re-check that found exactly what the last one did: the upload
            # step already says so (TTT raises an alert for each "failed"
            # report). A change within "blocked" (one video plays now, or
            # another reason) is reported.
            logger.info(
                "UPLOAD: %s is still blocked on YouTube. %s",
                item.get_item_path(),
                reason,
            )
        else:
            delivered = await self.recordings.progress(
                group_dir,
                StepReport(
                    step_id="upload",
                    step_type="upload",
                    label="YouTube Upload",
                    status="running" if outcome == "waiting" else "failed",
                    error=reason,
                    # No youtube_url here: a sink treats that as the playable
                    # video. Ids only, with YouTube's state for each.
                    artifacts={
                        "youtube_status": "processing"
                        if outcome == "waiting"
                        else "blocked",
                        "youtube_video_ids": {k: v for k, v in ids.items() if v},
                    },
                ),
            )
            checked_at = getattr(item, "youtube_checked_at", None)
            if checked_at is not None:
                # A re-check that finds the same block again stays quiet only
                # once this report has reached the destination.
                await asyncio.to_thread(
                    DirectoryState(group_dir).note_youtube_reported,
                    checked_at,
                    delivered is not False,
                )
        if outcome != "blocked":
            return
        recorded_at = _first_recording_start(group_dir)
        tracked = ready.get("processed")
        full_field = ready.get("raw")
        if (tracked or full_field) and recorded_at is not None:
            spans = getattr(item, "playback_spans", None) or {}
            playable_spans = {
                view: spans[view]
                for view, vid in (("tracked", tracked), ("full_field", full_field))
                if vid and view in spans
            }
            sent = await self.recordings.published(
                group_dir,
                f"https://youtu.be/{tracked}" if tracked else None,
                recorded_at,
                full_field_video_url=(
                    f"https://youtu.be/{full_field}" if full_field else None
                ),
                **({"playback_spans": playable_spans} if playable_spans else {}),
            )
            if sent and tracked:
                try:
                    await asyncio.to_thread(
                        note_page_published, Path(group_dir), tracked
                    )
                except (OSError, ValueError) as e:
                    raise PublicationSaveError(
                        f"Could not record the publication of {group_dir}"
                    ) from e
            await self._watch_published(group_dir, ready, recorded_at)
        if item.youtube_newly_blocked:
            await self._send_blocked_notice(item, reason)

    async def _watch_published(self, group_dir: str, videos: dict, recorded_at) -> None:
        """Keep checking the published videos for a late block (see
        check_published_videos). Best-effort: never fails the upload."""
        from video_grouper.models.published_video_watch import PublishedVideoWatch

        def add() -> None:
            PublishedVideoWatch(self.storage_path).add(
                group_dir,
                {kind: vid for kind, vid in videos.items() if vid},
                recorded_at,
                self.recordings.recording_ref(group_dir),
                time.time(),
            )

        try:
            await asyncio.to_thread(add)
        except Exception as e:  # noqa: BLE001
            logger.warning("UPLOAD: could not watch %s on YouTube: %s", group_dir, e)

    async def check_published_videos(self, now: float | None = None) -> None:
        """Ask YouTube again about published videos whose check is due.

        A video YouTube now blocks (a late Content ID claim) is reported to
        the recording sink as unavailable, and the camera manager is told
        once; either is retried at the next check until it succeeds. One
        that plays again (a released claim) is reported available again.
        Called by the state auditor on every pass; costs nothing until a
        check is due (every 6 hours; 7 days after publication, 30 once
        blocked).
        """
        from video_grouper.models.published_video_watch import (
            PUBLISHED_RECHECK_SECONDS,
            UNREADABLE_RECHECK_SECONDS,
            PublishedVideoWatch,
        )
        from video_grouper.utils.youtube_upload import (
            VideoAvailability,
            YouTubeUploader,
            get_youtube_paths,
        )

        now = time.time() if now is None else now
        watch = PublishedVideoWatch(self.storage_path)
        try:
            due = await asyncio.to_thread(watch.due, now)
        except Exception as e:  # noqa: BLE001
            logger.warning("UPLOAD: could not read the YouTube watch list: %s", e)
            return
        if not due:
            return
        uploader = YouTubeUploader(*get_youtube_paths(self.storage_path))

        async def lookup(video_id: str) -> VideoAvailability:
            try:
                return await asyncio.to_thread(uploader.check_availability, video_id)
            except Exception as e:  # noqa: BLE001 -- e.g. a broken token file
                return VideoAvailability("unknown", str(e))

        for key, entry in due.items():
            group_dir = entry.get("group_dir") or key
            ref = entry.get("recording_ref")
            unreadable = False
            changes: dict[str, dict] = {}
            for kind, video in (entry.get("videos") or {}).items():
                vid = video.get("id")
                if not vid:
                    continue
                url = f"https://youtu.be/{vid}"
                result = await lookup(vid)
                stamp = {"id": vid, "published_at": video.get("published_at")}
                if result.playable:
                    # Undo even a report the sink may have taken without
                    # acknowledging it; local state clears once it confirms.
                    if video.get("blocked") and await self.recordings.video_available(
                        group_dir, url, recording_ref=ref
                    ):
                        logger.info("UPLOAD: %s plays on YouTube again", url)
                        changes[kind] = {
                            **stamp,
                            "blocked": None,
                            "reported": False,
                            "notified": False,
                        }
                    continue
                if not result.settled:
                    unreadable |= result.state == "unknown"
                    continue  # still processing, or the lookup failed
                reason = f"YouTube: {_KIND_LABELS.get(kind, kind)}: {result.reason}"
                change: dict = {**stamp, "blocked": reason}
                reported = bool(video.get("reported"))
                if not reported and not video.get("blocked"):
                    # Save the block before telling the sink: if the service
                    # stops after the sink takes the report, a later check
                    # still knows to undo it once the video plays again.
                    try:
                        await asyncio.to_thread(
                            watch.apply, key, {kind: {**stamp, "blocked": reason}}, now
                        )
                    except Exception as e:  # noqa: BLE001
                        logger.warning(
                            "UPLOAD: could not save the YouTube watch: %s", e
                        )
                        continue  # report it at the next check, once saved
                if not reported:
                    reported = await self.recordings.video_unavailable(
                        group_dir, url, reason, recording_ref=ref
                    )
                    change["reported"] = reported
                if not video.get("notified"):
                    change["notified"] = await self._notify_blocked(
                        key, reason, reported
                    )
                changes[kind] = change
            delay = (
                UNREADABLE_RECHECK_SECONDS if unreadable else PUBLISHED_RECHECK_SECONDS
            )
            try:
                await asyncio.to_thread(watch.apply, key, changes, now + delay)
            except Exception as e:  # noqa: BLE001
                logger.warning("UPLOAD: could not save the YouTube watch: %s", e)

    async def _notify_blocked(self, group: str, reason: str, reported: bool) -> bool:
        """Tell the camera manager; True once that is done (or there's no one
        to tell), so a failed send is tried again at the next check."""
        logger.error("UPLOAD: %s was blocked after publishing. %s", group, reason)
        if not self.ntfy_service:
            return True
        page = (
            "the game page now says it is unavailable"
            if reported
            else "the game page could not be told yet"
        )
        try:
            return bool(
                await self.ntfy_service.send_notification(
                    title="YouTube video blocked",
                    message=f"{group}: {reason} (it was already published; {page})",
                )
            )
        except Exception as ntfy_err:  # noqa: BLE001
            logger.warning(
                "UPLOAD: could not send blocked-video notification: %s", ntfy_err
            )
            return False

    def get_item_key(self, item: BaseUploadTask) -> str:
        """Get unique key for a BaseUploadTask."""
        return f"{item.task_type}:{item.get_item_path()}"


def _group_path(group_dir: str, storage_path: str):
    """The group's folder: absolute paths as-is, relative ones under storage."""
    from video_grouper.utils.paths import resolve_path

    return resolve_path(group_dir, storage_path)


def _youtube_recheck_not_due(item: BaseUploadTask, group_dir: str) -> bool:
    from .tasks.upload.youtube_upload_task import (
        YoutubeUploadTask,
        youtube_recheck_not_due,
    )

    if not isinstance(item, YoutubeUploadTask):
        return False
    try:
        return youtube_recheck_not_due(group_dir)
    except Exception:  # noqa: BLE001 -- unreadable state: just run the task
        return False


def _is_requested_render(processed: str | None, publication: dict) -> bool:
    """True when the render on disk is the requested one. Hashing a whole game
    is slow, so a render unchanged (same size and time) since it was hashed is
    not hashed again each time the upload is queued."""
    if not processed or not Path(processed).is_file():
        return False
    path = Path(processed)
    if str(path.resolve()) != publication.get("output_path"):
        return False
    if publication.get("output_stat") == render_stat(path):
        return True
    return render_identity(path).get("output_sha256") == publication["output_sha256"]


def _rechecking_blocked(group_dir: str) -> bool:
    """YouTube's last answer was "blocked" and the group still waits on it:
    ``upload_blocked``, or a failed run whose full-field video is blocked
    (it keeps its status). This pass only asks YouTube again. A restart from
    Upload of a finished run sets the group back to ``pipeline_complete``, so
    it is reported as usual."""
    from .tasks.upload.youtube_upload_task import tracked_view_pending

    try:
        state = DirectoryState(group_dir)
        record = state.get_youtube_availability()
        if not (isinstance(record, dict) and record.get("outcome") == "blocked"):
            return False
        if record.get("reported", True) is False:
            # The last report did not reach the destination, or a restart
            # from Upload asks for the result: this pass reports as usual.
            return False
        status = state.status
        return status == UPLOAD_BLOCKED_STATUS or (
            status != "pipeline_complete" and tracked_view_pending(status, group_dir)
        )
    except Exception:  # noqa: BLE001 -- unreadable: report as usual
        return False


def _complete_unless_retried(group_dir: str, storage_path: str) -> bool:
    """Mark the group complete, in one locked write that first checks no
    retry was started meanwhile. False (nothing written) if one was."""
    from .tasks.upload.youtube_upload_task import tracked_view_pending

    state = DirectoryState(group_dir, storage_path)
    status = state.status
    if tracked_view_pending(status, group_dir):
        return False
    return state.replace_status(status, "complete")


def _first_recording_start(group_dir: str):
    """When the game's recording began (earliest camera file), or None."""
    try:
        state = DirectoryState(group_dir, strict=True)
        starts = [
            f.start_time for f in state.files.values() if f.start_time is not None
        ]
    except Exception as e:
        raise PublicationSaveError(
            f"Could not read recording timing for {group_dir}"
        ) from e
    if state.ttt_recording_id and state.ttt_recording_scope and not starts:
        raise PublicationSaveError(f"Recording timing is missing for {group_dir}")
    return min(starts) if starts else None
