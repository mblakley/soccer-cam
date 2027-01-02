import asyncio
import logging
import os
from typing import Any

from video_grouper.integrations.recordings import IRecordingSink, StepReport
from video_grouper.integrations.recordings.sources.null import NullRecordingSink
from video_grouper.task_processors.upload_processor import UploadProcessor
from video_grouper.utils.config import Config
from video_grouper.utils.paths import (
    get_combined_video_path,
    get_match_info_path,
    resolve_path,
)

from .base_queue_processor import QueueProcessor
from .full_field_lock import full_field_lock
from .queue_type import QueueType
from .services.confirmed_games import ConfirmedGamesService
from .tasks.video import BaseFfmpegTask

logger = logging.getLogger(__name__)

_VIDEO_STEP_LABELS: dict[str, str] = {
    "combine": "Combine",
    "trim": "Trim",
}


def _get_video_duration_seconds(path: str) -> float | None:
    """Return video duration in seconds via PyAV, or None on any failure.

    Tries the first video stream's declared duration first (most accurate),
    then falls back to the container-level duration (AV_TIME_BASE units).
    Never raises — callers treat a missing duration as a non-fatal omission.
    """
    try:
        import av  # lazy import: av is an optional heavy dep

        with av.open(path) as container:
            video_streams = container.streams.video
            if video_streams:
                stream = video_streams[0]
                if stream.duration is not None and stream.time_base is not None:
                    return float(stream.duration * stream.time_base)
            # Fall back to container duration (1 / AV_TIME_BASE = 1e-6 s per unit)
            if container.duration is not None:
                return float(container.duration) / 1_000_000
    except Exception:
        pass
    return None


class VideoProcessor(QueueProcessor):
    """
    Task processor for video operations (combine, trim).
    Processes FFmpeg tasks sequentially.
    """

    def __init__(
        self,
        storage_path: str,
        config: Config,
        upload_processor: UploadProcessor,
        match_info_service: Any | None = None,
        ntfy_processor: Any | None = None,
    ):
        super().__init__(storage_path, config)
        self.upload_processor = upload_processor
        self.match_info_service = match_info_service
        self.ntfy_processor = ntfy_processor
        # Where step progress is reported; the app wires the real sink.
        self.recordings: IRecordingSink = NullRecordingSink()
        # The games confirmed at Team Tech Tools, set by the app when signed up there.
        self.confirmed_games: ConfirmedGamesService | None = None

    @property
    def queue_type(self) -> QueueType:
        """Return the queue type for this processor."""
        return QueueType.VIDEO

    def _get_priority(self, item) -> int:
        """Trim tasks (final step) prioritize over combine tasks (intermediate)."""
        if hasattr(item, "task_type") and item.task_type == "trim":
            return 1
        return 2

    async def process_item(self, item: BaseFfmpegTask) -> None:
        """
        Process a video task (combine or trim).

        After successful completion, triggers event-driven transitions:
        - CombineTask → async match info gathering (APIs + NTFY)
        - TrimTask → the full-field video's upload; PipelineDiscoveryProcessor
          picks up "trimmed" status, or without a pipeline the group is done

        Args:
            item: BaseFfmpegTask to process
        """
        try:
            if item.task_type == "trim" and self._already_cut(item.get_item_path()):
                logger.info(f"VIDEO: {item} is done already; leaving it")
                return
            if (
                item.task_type == "trim"
                and full_field_lock(item.get_item_path(), self.storage_path).locked()
            ):
                # The game's current cut is uploading, which can take hours. Let
                # other games go on: the state auditor queues this again.
                logger.info(f"VIDEO: {item} waits until its game has uploaded")
                return
            logger.info(f"VIDEO: Processing task: {item}")

            # Report stage start to TTT (best-effort)
            if item.task_type in ("combine", "trim"):
                group_dir = item.get_item_path()
                try:
                    from video_grouper.models import DirectoryState

                    dir_state = DirectoryState(group_dir)
                    await self.recordings.progress(
                        dir_state.directory_path,
                        StepReport(
                            step_id=item.task_type,
                            step_type=item.task_type,
                            label=_VIDEO_STEP_LABELS.get(
                                item.task_type, item.task_type.title()
                            ),
                            status="running",
                        ),
                    )
                except Exception:
                    pass  # Never block video processing on TTT

            # Execute the task using its own execute method
            success = await item.execute()

            if success:
                logger.info(f"VIDEO: Successfully completed task: {item}")

                # Report stage completion to TTT (best-effort)
                if item.task_type in ("combine", "trim"):
                    group_dir = item.get_item_path()
                    try:
                        from video_grouper.models import DirectoryState

                        dir_state = DirectoryState(group_dir)
                        # Compute output duration; failure just omits the artifact
                        duration_artifacts: dict[str, float] | None = None
                        try:
                            output_path = item.get_output_path()
                            dur = _get_video_duration_seconds(output_path)
                            if dur is not None:
                                duration_artifacts = {"duration_seconds": dur}
                        except Exception:
                            pass
                        await self.recordings.progress(
                            dir_state.directory_path,
                            StepReport(
                                step_id=item.task_type,
                                step_type=item.task_type,
                                label=_VIDEO_STEP_LABELS.get(
                                    item.task_type, item.task_type.title()
                                ),
                                status="complete",
                                artifacts=duration_artifacts,
                            ),
                        )
                    except Exception:
                        pass  # Never block video processing on TTT

                # Trigger event-driven transitions based on task type
                if item.task_type == "combine":
                    # Warn the camera manager if any segment was missing audio
                    # (combine padded it with silence; this is the heads-up).
                    audio_gaps = getattr(item, "audio_gaps", None)
                    if audio_gaps:
                        await self._send_audio_gap_warning(
                            item.get_item_path(), audio_gaps
                        )
                    # NOTE: combine no longer hunts for undecodable video regions
                    # (that would mean decoding every clean game). In-file camera
                    # corruption is caught + surfaced REACTIVELY when a pipeline
                    # decode step first fails — see corrupt_recovery, which sends
                    # the video-corruption NTFY via _send_video_corruption_warning's
                    # shared notifier at that point.
                    asyncio.create_task(self._on_combine_complete(item.get_item_path()))
                elif item.task_type == "trim":
                    # With a processing stage (the config-driven pipeline) the
                    # group stays at ``trimmed`` for the pipeline discovery to
                    # pick up, and only its full-field video uploads now.
                    # Without one it skips straight to upload.
                    asyncio.create_task(self._on_trim_complete(item.get_item_path()))
            else:
                logger.error(f"VIDEO: Task execution failed: {item}")

                # Report stage failure to TTT (best-effort)
                if item.task_type in ("combine", "trim"):
                    group_dir = item.get_item_path()
                    try:
                        from video_grouper.models import DirectoryState

                        dir_state = DirectoryState(group_dir)
                        await self.recordings.progress(
                            dir_state.directory_path,
                            StepReport(
                                step_id=item.task_type,
                                step_type=item.task_type,
                                label=_VIDEO_STEP_LABELS.get(
                                    item.task_type, item.task_type.title()
                                ),
                                status="failed",
                            ),
                        )
                    except Exception:
                        pass  # Never block video processing on TTT

        except Exception as e:
            logger.error(f"VIDEO: Error processing task {item}: {e}")

    def is_cutting(self, group_dir: str) -> bool:
        """The video of this recording is being cut, or is next in line for it."""
        name = os.path.basename(group_dir)
        return any(
            key.startswith("trim:") and os.path.basename(key) == name
            for key in self._queued_items
        )

    def _already_cut(self, group_dir: str) -> bool:
        """A game whose details were entered on the status page is cut once: a
        schedule or phone answer that was on its way then can ask for it again.
        Restarting it from Trim sets it back to "combined" first."""
        from video_grouper.models import DirectoryState
        from video_grouper.models.match_info import details_entered

        group_dir = str(resolve_path(group_dir, self.storage_path))
        return details_entered(group_dir) and DirectoryState(
            group_dir, self.storage_path
        ).status not in ("combined", "trim_failed")

    async def _on_combine_complete(
        self, group_dir: str, *, periodic: bool = False
    ) -> None:
        """Trigger match info gathering and trim after a successful combine.

        If match_info.ini is already fully populated (team info + start time),
        queues the trim immediately. Otherwise falls back to API lookups and
        NTFY prompts. ``periodic`` marks the state audit's repeat calls.
        """
        try:
            group_dir = str(resolve_path(group_dir, self.storage_path))
            combined_path = get_combined_video_path(group_dir, self.storage_path)
            if self.confirmed_games and await self.confirmed_games.follow(group_dir):
                return

            # Check if match_info is already fully populated (e.g. pre-set by user)
            from video_grouper.models import MatchInfo

            shared_routing = (
                self.match_info_service is not None
                and self.match_info_service.requires_schedule_choice is True
            )
            if (
                shared_routing
                and not await self.match_info_service.populate_match_info_from_apis(
                    group_dir, periodic=periodic
                )
            ):
                return
            match_info_path = get_match_info_path(group_dir, self.storage_path)
            if os.path.exists(match_info_path):
                match_info = MatchInfo.from_file(match_info_path)
                if match_info and match_info.is_populated():
                    logger.info(
                        f"VIDEO: Match info already fully populated for {group_dir}, "
                        f"queuing trim directly"
                    )
                    from video_grouper.task_processors.tasks.video import TrimTask

                    trim_end = getattr(
                        self.config.processing, "trim_end_enabled", False
                    )
                    await self.add_work(
                        TrimTask.from_match_info(
                            group_dir, match_info, trim_end_enabled=trim_end
                        )
                    )
                    return

            # Try API-based population first (TeamSnap, PlayMetrics)
            if self.match_info_service and not shared_routing:
                logger.info(f"VIDEO: Triggering API-based match info for {group_dir}")
                await self.match_info_service.populate_match_info_from_apis(group_dir)

            # Check again after API population - APIs may have filled team info
            # but not start_time_offset, so we may still need NTFY for that
            if os.path.exists(match_info_path):
                match_info = MatchInfo.from_file(match_info_path)
                if match_info and match_info.is_populated():
                    logger.info(
                        f"VIDEO: Match info populated after API lookup for {group_dir}, "
                        f"queuing trim directly"
                    )
                    from video_grouper.task_processors.tasks.video import TrimTask

                    trim_end = getattr(
                        self.config.processing, "trim_end_enabled", False
                    )
                    await self.add_work(
                        TrimTask.from_match_info(
                            group_dir, match_info, trim_end_enabled=trim_end
                        )
                    )
                    return

            # Queue NTFY tasks for remaining info (game start time, team info
            # if APIs didn't find it). request_match_info_for_directory() skips
            # fields that are already populated.
            if self.ntfy_processor and not shared_routing:
                logger.info(
                    f"VIDEO: Triggering NTFY match info request for {group_dir}"
                )
                await self.ntfy_processor.request_match_info_for_directory(
                    group_dir, combined_path
                )

        except Exception as e:
            logger.error(
                f"VIDEO: Error in post-combine transition for {group_dir}: {e}"
            )

    async def _send_audio_gap_warning(self, group_dir: str, gaps: list[dict]) -> None:
        """Notify the camera manager (via NTFY) of audio/video length mismatches.

        The combine step has already auto-corrected each one (short audio padded
        with silence, long audio trimmed) so video and audio stay in sync; this
        is just the heads-up that a segment's audio didn't match its video —
        almost always a camera-side glitch, not a bug in the pipeline.
        Best-effort: never let a notification failure affect video processing.
        """
        try:
            ntfy_api = None
            ntfy_service = getattr(self.ntfy_processor, "ntfy_service", None)
            if ntfy_service is not None:
                ntfy_api = getattr(ntfy_service, "ntfy_api", None)
            if ntfy_api is None:
                return

            total_seconds = sum(g["gap_seconds"] for g in gaps)
            worst = max(gaps, key=lambda g: g["gap_seconds"])
            game = os.path.basename(group_dir.rstrip("/\\"))
            message = (
                f"{len(gaps)} segment(s) had audio out of sync with the video "
                f"(~{total_seconds:.0f}s total; worst "
                f"{os.path.basename(worst['path'])} {worst['gap_seconds']:.0f}s "
                f"{worst.get('kind', 'short')}). Auto-corrected (short audio "
                f"padded, long audio trimmed) to keep playback in sync — likely "
                f"a camera glitch."
            )
            await ntfy_api.send_notification(
                message=message,
                title=f"Audio gap in {game}",
                tags=["warning"],
                priority=4,
            )
            logger.warning(
                "VIDEO: audio gap(s) in %s — %.0fs missing across %d segment(s); "
                "padded with silence and notified user",
                group_dir,
                total_seconds,
                len(gaps),
            )
        except Exception as e:
            logger.error(f"VIDEO: Failed to send audio-gap NTFY for {group_dir}: {e}")

    async def _send_video_corruption_warning(
        self, group_dir: str, corruptions: list[dict]
    ) -> None:
        """Notify the camera manager (via NTFY) that footage was lost to camera
        recording corruption.

        Thin wrapper over the shared
        :func:`~video_grouper.task_processors.corrupt_recovery.notify_video_corruption`
        notifier, which the reactive recovery path also uses. Kept here so the
        same NTFY plumbing (``ntfy_processor.ntfy_service.ntfy_api``) has one
        home and one message format. Best-effort: never let a notification
        failure affect video processing.
        """
        from video_grouper.task_processors.corrupt_recovery import (
            notify_video_corruption,
        )

        await notify_video_corruption(self.ntfy_processor, group_dir, corruptions)

    async def _on_trim_complete(self, group_dir: str) -> None:
        """Queue the trimmed game's upload.

        With a post-trim processing stage (the config-driven pipeline) the
        group keeps its status and the upload takes only the full-field video
        (see ``tracked_view_pending``); the tracked one follows when processing
        finishes. Without one, the group first gets the existing
        ``ball_tracking_complete`` sentinel (kept for on-disk back-compat with
        in-flight groups).
        """
        try:
            from video_grouper.models import DirectoryState

            from .tasks.upload.youtube_upload_task import full_field_pending

            if self.config.post_trim_processing_active():
                if not full_field_pending(group_dir, self.storage_path):
                    # Trimmed again after its videos were published: publishing
                    # the full-field one alone would drop the tracked view.
                    return
            else:
                dir_state = DirectoryState(group_dir)
                await dir_state.update_group_status("ball_tracking_complete")
                logger.info(
                    f"VIDEO: No post-trim processing active, set {group_dir} to "
                    "ball_tracking_complete"
                )

            if self.config.youtube.enabled and self.upload_processor:
                from video_grouper.task_processors.tasks.upload import YoutubeUploadTask

                relative_group_dir = os.path.relpath(group_dir, self.storage_path)
                youtube_task = YoutubeUploadTask(group_dir=relative_group_dir)
                await self.upload_processor.add_work(youtube_task)
                logger.info(f"VIDEO: Queued YouTube upload for {group_dir}")
        except Exception as e:
            logger.error(f"VIDEO: Error in post-trim transition for {group_dir}: {e}")

    def get_item_key(self, item: BaseFfmpegTask) -> str:
        """Get unique key for a BaseFfmpegTask."""
        return f"{item.task_type}:{item.get_item_path()}"
