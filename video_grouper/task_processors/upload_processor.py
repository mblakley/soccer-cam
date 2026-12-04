import asyncio
import logging
from typing import Any

from video_grouper.integrations.recordings import IRecordingSink, StepReport
from video_grouper.integrations.recordings.base import PublicationSaveError
from video_grouper.integrations.recordings.sources.null import NullRecordingSink
from video_grouper.models import DirectoryState
from video_grouper.utils.config import Config

from .base_queue_processor import QueueProcessor
from .queue_type import QueueType
from .tasks.upload import BaseUploadTask, YoutubeUploadTask

logger = logging.getLogger(__name__)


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

            if not await self.recordings.prepare_publication(group_dir):
                logger.info("UPLOAD: waiting for publication destination for %s", item)
                return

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
            success = restored or await self._upload_to_youtube(item)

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
                yt_url = f"https://youtu.be/{yt_video_id}" if yt_video_id else None
                raw_video_id = getattr(item, "raw_youtube_video_id", None)
                raw_url = f"https://youtu.be/{raw_video_id}" if raw_video_id else None
                # The step's video link: the processed video, else the
                # full-field one.
                link_id = yt_video_id or raw_video_id
                link_url = yt_url or raw_url
                await self.recordings.progress(
                    group_dir,
                    StepReport(
                        step_id="upload",
                        step_type="upload",
                        label="YouTube Upload",
                        status="complete",
                        artifacts=(
                            {"youtube_url": link_url, "youtube_video_id": link_id}
                            if link_id
                            else None
                        ),
                    ),
                )
                recorded_at = (
                    _first_recording_start(group_dir) if yt_url or raw_url else None
                )
                if recorded_at is not None:
                    timeline = (
                        {"playback_spans": item.playback_spans}
                        if item.playback_spans
                        else {}
                    )
                    await self.recordings.published(
                        group_dir,
                        yt_url,
                        recorded_at,
                        full_field_video_url=raw_url,
                        **timeline,
                    )

                # Keep the group eligible for recovery until publication has
                # been sent or saved for retry outside the recording folder.
                if isinstance(item, YoutubeUploadTask) and (yt_url or raw_url):
                    state = DirectoryState(group_dir, self.storage_path)
                    await state.update_group_status("complete")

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
            else:
                logger.error(f"UPLOAD: Task execution failed: {item}")
                await self.recordings.progress(
                    group_dir,
                    StepReport(
                        step_id="upload",
                        step_type="upload",
                        label="YouTube Upload",
                        status="failed",
                    ),
                )

        except Exception as e:
            from video_grouper.utils.youtube_upload import YouTubeQuotaError

            if isinstance(e, YouTubeQuotaError | PublicationSaveError):
                raise  # Let the queue hold for quota or retry local persistence.
            logger.error(f"UPLOAD: Error processing task {item}: {e}")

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

    def get_item_key(self, item: BaseUploadTask) -> str:
        """Get unique key for a BaseUploadTask."""
        return f"{item.task_type}:{item.get_item_path()}"


def _group_path(group_dir: str, storage_path: str):
    """The group's folder: absolute paths as-is, relative ones under storage."""
    from video_grouper.utils.paths import resolve_path

    return resolve_path(group_dir, storage_path)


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
