"""Processing-job processor -- runs a recording through download -> upload.

Jobs arrive from the work source (``IWorkSource``, kind ``process_recording``)
via the work poller; claim / progress / complete / fail go back through it."""

import asyncio
import logging
import os

from ..integrations.work import PROCESS_RECORDING, IWorkSource, WorkItem
from ..integrations.work.sources.null import NullWorkSource
from ..utils.config import Config
from .base_queue_processor import QueueProcessor
from .queue_type import QueueType
from .tasks.ttt.ttt_job_task import TTTJobTask

logger = logging.getLogger(__name__)

_VIDEO_SUFFIXES = (".dav", ".mp4")


def _has_footage(path: str) -> bool:
    """A recording folder of this install's pipeline that still holds video."""
    if not os.path.isfile(os.path.join(path, "state.json")):
        return False
    try:
        names = os.listdir(path)
    except OSError:
        return False
    return any(
        name.lower().endswith(_VIDEO_SUFFIXES)
        and os.path.isfile(os.path.join(path, name))
        for name in names
    )


class TTTJobProcessor(QueueProcessor):
    """Drains the processing-job queue.

    Announcing this install as a job-taking service, and its heartbeat, are
    the device link's (:class:`DeviceLinkProcessor`). This processor's job is
    purely the per-task pipeline: claim → download → combine → trim →
    upload. The entire flow runs under ``ram_heavy``.
    """

    def __init__(
        self,
        storage_path: str,
        config: Config,
        work: IWorkSource | None = None,
        camera=None,
        download_processor=None,
        video_processor=None,
        upload_processor=None,
        resource_manager=None,
    ):
        super().__init__(storage_path, config)
        self.work: IWorkSource = work or NullWorkSource()
        self.camera = camera
        self.download_processor = download_processor
        self.video_processor = video_processor
        self.upload_processor = upload_processor
        self.resource_manager = resource_manager

    @property
    def queue_type(self) -> QueueType:
        return QueueType.TTT_JOB

    def get_item_key(self, item: TTTJobTask) -> str:
        return item.ttt_id

    async def process_item(self, item: TTTJobTask) -> None:
        if self.resource_manager is not None:
            async with self.resource_manager.acquire(("ram_heavy",)):
                await self._process_job(item.payload)
        else:
            await self._process_job(item.payload)

    async def _process_job(self, job: dict) -> None:
        """Process a single job through the pipeline.

        The footage is looked for **before** the claim: a job TTT lists to
        several of the user's installs is left for the one that has it, never
        claimed and failed here. TTT refuses (409) a job meant for another
        install, which ``claim`` reports as ``None``.
        """
        job_id = job["id"]
        work_item = WorkItem(PROCESS_RECORDING, job_id, job)
        config = job.get("config", {})
        claimed = None
        try:
            group_dir = await self._resolve_or_create_group(job, config)
            if not group_dir:
                logger.info(
                    "TTT_JOBS: Job %s: footage not on this install, leaving it", job_id
                )
                return

            # Claim the job
            try:
                claimed = await self.work.claim(work_item)
            except Exception as e:
                logger.error("TTT_JOBS: Failed to claim job %s: %s", job_id, e)
                return
            if claimed is None:
                logger.info("TTT_JOBS: Job %s is for another install", job_id)
                return
            logger.info("TTT_JOBS: Claimed job %s", job_id)

            # Step 1: Report downloading status
            await self._update_progress(
                work_item, "downloading", 0, "Starting download from camera"
            )

            # Step 2: Wait for combine (or trigger it)
            await self._update_progress(
                work_item, "combining", 30, "Combining video files"
            )
            combined_path = await self._wait_for_combined(group_dir)
            if not combined_path:
                await self._fail_job(work_item, "Combined video not found")
                return

            # Step 3: Trim if config specifies trim times
            trim_start = config.get("trim_start")
            trim_end = config.get("trim_end")
            if trim_start is not None:
                await self._update_progress(work_item, "trimming", 50, "Trimming video")
                trimmed_path = await self._trim_video(
                    group_dir, combined_path, trim_start, trim_end
                )
                upload_path = trimmed_path or combined_path
            else:
                upload_path = combined_path

            # Step 4: Upload
            await self._update_progress(
                work_item, "uploading", 70, "Uploading to YouTube"
            )
            youtube_url = await self._upload_video(group_dir, upload_path, config)

            # Step 5: Complete
            result = {"youtube_url": youtube_url} if youtube_url else {}
            await self.work.complete(work_item, result)
            logger.info("TTT_JOBS: Completed job %s", job_id)

        except Exception as e:
            logger.error(
                "TTT_JOBS: Error processing job %s: %s", job_id, e, exc_info=True
            )
            if claimed is not None:  # only a job this install took is ours to fail
                await self._fail_job(work_item, str(e))

    async def _update_progress(
        self, job: WorkItem, status: str, percent: int, message: str
    ) -> None:
        """Report job progress. Failures are logged, not raised."""
        try:
            await self.work.progress(job, status, percent, {"message": message})
        except Exception as e:
            logger.warning("TTT_JOBS: Failed to update progress for %s: %s", job.id, e)

    async def _fail_job(self, job: WorkItem, error: str) -> None:
        """Report a job as failed. Failures to report are logged, not raised."""
        try:
            await self.work.fail(job, error)
            logger.warning("TTT_JOBS: Job %s failed: %s", job.id, error)
        except Exception as e:
            logger.error("TTT_JOBS: Failed to report failure for %s: %s", job.id, e)

    async def _resolve_or_create_group(self, job: dict, config: dict) -> str | None:
        """The job's recording folder, when its footage is on this install.

        A folder counts only if this install's pipeline made it (it holds the
        recording's ``state.json``) and its video is still there (a ``.dav`` or
        ``.mp4``): an empty, stray or cleaned-up folder of the same name is not
        footage, and claiming on it would take the job from the install that
        has it.
        """
        recording_dir = config.get("recording_group_dir")
        if recording_dir:
            candidates = [os.path.join(self.storage_path, recording_dir)]
            if os.path.isabs(recording_dir):
                candidates.append(recording_dir)
            for path in candidates:
                if _has_footage(path):
                    return path

        logger.warning("TTT_JOBS: No recording group dir found for job %s", job["id"])
        return None

    async def _wait_for_combined(
        self, group_dir: str, timeout: int = 3600
    ) -> str | None:
        """Wait for combined.mp4 to appear in the group directory."""
        from ..utils.paths import get_combined_video_path

        combined_path = get_combined_video_path(group_dir, self.storage_path)

        elapsed = 0
        while elapsed < timeout:
            if os.path.isfile(combined_path):
                return combined_path
            await asyncio.sleep(10)
            elapsed += 10

        return None

    async def _trim_video(
        self,
        group_dir: str,
        combined_path: str,
        trim_start: str,
        trim_end: str | None,
    ) -> str | None:
        """Trim the combined video using FFmpeg."""
        from ..utils.ffmpeg_utils import trim_video

        output_path = os.path.join(group_dir, "trimmed.mp4")
        success = await trim_video(combined_path, output_path, trim_start, trim_end)
        return output_path if success else None

    async def _upload_video(
        self, group_dir: str, video_path: str, config: dict
    ) -> str | None:
        """Upload video to YouTube via the upload processor."""
        if not self.upload_processor or not self.config.youtube.enabled:
            logger.info("TTT_JOBS: YouTube uploads not enabled, skipping")
            return None

        from .tasks.upload.youtube_upload_task import YoutubeUploadTask

        relative_dir = os.path.relpath(group_dir, self.storage_path)
        task = YoutubeUploadTask(group_dir=relative_dir)
        await self.upload_processor.add_work(task)

        logger.info("TTT_JOBS: Queued YouTube upload for %s", relative_dir)
        return None
