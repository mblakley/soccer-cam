"""
YouTube upload task for uploading videos to YouTube.
"""

import asyncio
import logging
import os
from dataclasses import dataclass, field
from typing import Any

from video_grouper.models import DirectoryState, MatchInfo
from video_grouper.utils.config import YouTubeConfig, resolve_team
from video_grouper.utils.paths import resolve_path

from .base_upload_task import BaseUploadTask

logger = logging.getLogger(__name__)


@dataclass(unsafe_hash=True)
class YoutubeUploadTask(BaseUploadTask):
    """
    Task for uploading videos to YouTube.

    Handles the upload process including authentication and metadata.
    """

    group_dir: str
    # Set by execute() after a successful processed-video upload so the
    # UploadProcessor can forward it to TTT as an artifact (best-effort).
    youtube_video_id: str | None = field(default=None, compare=False, hash=False)
    # The full-field (raw) video's id, set the same way, so the processor can
    # report both videos of the recording.
    raw_youtube_video_id: str | None = field(default=None, compare=False, hash=False)

    def get_platform(self) -> str:
        """Return the platform identifier."""
        return "youtube"

    def get_item_path(self) -> str:
        """Return the group directory path."""
        return self.group_dir

    def serialize(self) -> dict[str, Any]:
        """
        Serialize the task for state persistence.

        Returns:
            Dictionary containing task data
        """
        return {"task_type": self.task_type, "group_dir": self.group_dir}

    async def execute(
        self, youtube_config=None, ntfy_service=None, storage_path=None, teams=None
    ) -> bool:
        """
        Execute the YouTube upload task.

        Args:
            youtube_config: YouTube configuration (provided by processor)
            ntfy_service: NTFY service (provided by processor)

        Returns:
            True if upload succeeded, False otherwise
        """
        try:
            from video_grouper.utils.youtube_upload import (
                YouTubeUploader,
                get_youtube_paths,
            )

            # Get storage path - passed by processor or derive from shared_data
            if storage_path is None:
                from video_grouper.utils.paths import get_shared_data_path

                storage_path = str(get_shared_data_path())

            if ntfy_service is None:
                logger.warning(
                    "YoutubeUploadTask: ntfy_service not provided, "
                    "playlist fallback notifications will be unavailable"
                )

            # Get credentials and token file paths
            credentials_file, token_file = get_youtube_paths(storage_path)

            # A publisher-client install has token.json but no client_secret.json.
            if not os.path.exists(credentials_file) and not os.path.exists(token_file):
                logger.error(f"YouTube is not connected (no {token_file})")
                return False

            # Resolve the group directory path
            resolved_group_dir = str(resolve_path(self.group_dir, storage_path))
            logger.info(
                f"Starting YouTube upload for {self.group_dir} (resolved: {resolved_group_dir})"
            )

            # Load match info to get team name
            match_info_path = str(
                resolve_path(
                    os.path.join(self.group_dir, "match_info.ini"), storage_path
                )
            )
            if not os.path.exists(match_info_path):
                logger.error(f"match_info.ini not found in {resolved_group_dir}")
                return False

            match_info = MatchInfo.from_file(match_info_path)
            if not match_info:
                logger.error(f"Could not load match info from {match_info_path}")
                return False

            # Get playlist names using coordination logic
            processed_playlist_name, raw_playlist_name = await self._get_playlist_names(
                match_info, youtube_config, ntfy_service, storage_path, teams
            )

            # If we don't have playlist names and a request was sent, skip for now
            if not processed_playlist_name and not raw_playlist_name:
                logger.info(
                    f"Waiting for playlist name response for {resolved_group_dir}"
                )
                return False  # Will be retried later

            # Get privacy status from config
            privacy_status = youtube_config.privacy_status

            # Initialize YouTube uploader
            uploader = YouTubeUploader(credentials_file, token_file)

            success = True

            # Find the subdirectory containing the videos
            subdirs = [
                d
                for d in os.listdir(resolved_group_dir)
                if os.path.isdir(os.path.join(resolved_group_dir, d))
            ]
            if len(subdirs) == 1:
                video_dir = os.path.join(resolved_group_dir, subdirs[0])
            else:
                logger.error(
                    f"Expected exactly one subdirectory in {resolved_group_dir}, found {len(subdirs)}. Cannot locate video files."
                )
                return False

            # Find the raw video file (ends with '-raw.mp4')
            raw_video_path = None
            processed_video_path = None
            for fname in os.listdir(video_dir):
                if fname.endswith("-raw.mp4"):
                    raw_video_path = os.path.join(video_dir, fname)
                    processed_video_path = os.path.join(
                        video_dir, fname.replace("-raw.mp4", ".mp4")
                    )
                    break

            if not raw_video_path or not os.path.exists(raw_video_path):
                logger.error(
                    f"No raw video file ending with '-raw.mp4' found in {video_dir}"
                )
                return False

            # Which of the two videos are already on YouTube? This task
            # uploads processed + raw and only marks the group complete
            # when BOTH land, so without this check a failure on the
            # second one re-uploads the first on every retry -- a
            # duplicate video and 1,600 wasted quota units out of a
            # daily allowance of six uploads.
            from video_grouper.models import DirectoryState as _DirState

            _state = _DirState(str(resolved_group_dir), storage_path)
            already = _state.get_uploaded_videos()
            # A recording whose processing failed still gets its full-field
            # video. The processed (Tracked) one is skipped even if a file sits
            # at its path: a failed run can leave a partial render there. The
            # same holds while a retry is queued or running -- its render is
            # not finished yet.
            tracked_failed = _tracked_not_ready(_state.status, resolved_group_dir)

            # googleapiclient is sync; without asyncio.to_thread the
            # 60-90 minute resumable upload would block this event loop,
            # which the auth server, tray status poller, and other queue
            # processors share. Symptoms observed live tonight:
            # "update status poll unexpected error: timed out" every
            # 60s in the tray log throughout the upload window.
            # Upload processed (trimmed) video
            if already.get("processed"):
                logger.info(
                    "Skipping processed video for %s: already uploaded as %s",
                    self.group_dir,
                    already["processed"],
                )
                self.youtube_video_id = already["processed"]
            elif tracked_failed:
                logger.info(
                    "Skipping processed video for %s: processing failed; "
                    "uploading the full-field video only",
                    self.group_dir,
                )
            elif processed_video_path and os.path.exists(processed_video_path):
                logger.info(f"Uploading processed video: {processed_video_path}")
                title = match_info.get_youtube_title("processed")
                description = match_info.get_youtube_description("processed")
                playlist_id = None

                if processed_playlist_name:
                    playlist_id = await asyncio.to_thread(
                        uploader.get_or_create_playlist,
                        processed_playlist_name,
                        description,
                    )

                video_id = await asyncio.to_thread(
                    uploader.upload_video,
                    processed_video_path,
                    title,
                    description,
                    privacy_status=privacy_status,
                    playlist_id=playlist_id,
                )

                if not video_id:
                    logger.error(
                        f"Failed to upload processed video: {processed_video_path}"
                    )
                    success = False
                else:
                    # Expose for UploadProcessor → TTT step artifact reporting
                    self.youtube_video_id = video_id
                    _state.record_uploaded_video("processed", video_id)

            # Upload raw (untrimmed) video
            if already.get("raw"):
                logger.info(
                    "Skipping raw video for %s: already uploaded as %s",
                    self.group_dir,
                    already["raw"],
                )
                self.raw_youtube_video_id = already["raw"]
            elif raw_video_path and os.path.exists(raw_video_path):
                logger.info(f"Uploading raw video: {raw_video_path}")
                title = match_info.get_youtube_title("raw")
                description = match_info.get_youtube_description("raw")
                playlist_id = None

                if raw_playlist_name:
                    playlist_id = await asyncio.to_thread(
                        uploader.get_or_create_playlist,
                        raw_playlist_name,
                        description,
                    )

                video_id = await asyncio.to_thread(
                    uploader.upload_video,
                    raw_video_path,
                    title,
                    description,
                    privacy_status=privacy_status,
                    playlist_id=playlist_id,
                )

                if not video_id:
                    logger.error(f"Failed to upload raw video: {raw_video_path}")
                    success = False
                else:
                    self.raw_youtube_video_id = video_id
                    _state.record_uploaded_video("raw", video_id)

            if success and tracked_failed:
                # Leave the group's status alone: it stays retryable from the
                # dashboard, and the archive step (which takes only
                # ``complete`` groups) keeps the source for that retry. A
                # successful retry queues this task again for the processed
                # video; the full-field one is then skipped as uploaded.
                #
                # A retry can finish while this full-field upload runs (it
                # takes an hour or more). Its own upload request is dropped
                # then, because this task holds the group's queue slot, so
                # check once more and upload the processed video now.
                if not _tracked_not_ready(
                    _DirState(str(resolved_group_dir), storage_path).status,
                    resolved_group_dir,
                ):
                    logger.info(
                        "YOUTUBE_UPLOAD: processing of %s finished during the "
                        "full-field upload; uploading the processed video",
                        self.group_dir,
                    )
                    return await self.execute(
                        youtube_config=youtube_config,
                        ntfy_service=ntfy_service,
                        storage_path=storage_path,
                        teams=teams,
                    )
                logger.info(
                    "YOUTUBE_UPLOAD: uploaded the full-field video for %s; "
                    "processing failed, so the group stays retryable",
                    self.group_dir,
                )
                return True
            if success:
                logger.info(
                    f"Successfully uploaded videos for {self.group_dir} to YouTube"
                )
                # Mark directory as fully complete
                try:
                    from video_grouper.models import DirectoryState

                    resolved = str(resolve_path(self.group_dir, storage_path))
                    dir_state = DirectoryState(resolved, storage_path)
                    await dir_state.update_group_status("complete")
                    logger.info(
                        f"YOUTUBE_UPLOAD: Updated state to 'complete' for {self.group_dir}"
                    )
                except Exception as state_err:
                    logger.warning(
                        f"YOUTUBE_UPLOAD: Could not update state: {state_err}"
                    )
                logger.info(
                    f"YOUTUBE_UPLOAD: Task completed successfully for {self.group_dir}"
                )
                return True
            else:
                logger.error(f"Failed to upload videos for {self.group_dir} to YouTube")
                # Force flush the log to ensure the message is written
                for handler in logger.handlers:
                    handler.flush()
                logger.error(f"YOUTUBE_UPLOAD: Task failed for {self.group_dir}")
                return False

        except ImportError as e:
            logger.error(f"YouTube upload functionality not available: {e}")
            return False
        except Exception as e:
            from video_grouper.utils.youtube_upload import (
                YouTubeQuotaError,
                YouTubeUploadRejectedError,
            )

            if isinstance(e, YouTubeQuotaError | YouTubeUploadRejectedError):
                raise  # The processor holds (quota) or fails (rejected) it
            logger.error(f"Error during YouTube upload for {self.group_dir}: {e}")
            return False

    async def _get_playlist_names(
        self,
        match_info: MatchInfo,
        config: YouTubeConfig,
        ntfy_service,
        storage_path: str,
        teams: dict | None = None,
    ) -> tuple[str | None, str | None]:
        """
        Get playlist names for processed and raw videos.

        Lookup order:
        1. DirectoryState (playlist name stored in state.json)
        2. the team's [TEAM.<key>] youtube_playlist
        3. config.processed_playlist / config.raw_playlist (format strings)
        4. Fall back to ntfy request if nothing found

        Returns:
            Tuple of (processed_playlist_name, raw_playlist_name)
        """
        logger.info(f"Looking up playlist for team: '{match_info.my_team_name}'")

        base_playlist_name = None

        # 1. Check DirectoryState for a stored playlist name
        try:
            dir_state = DirectoryState(self.group_dir, storage_path)
            state_playlist = dir_state.get_youtube_playlist_name()
            if state_playlist:
                base_playlist_name = state_playlist
                logger.info(
                    f"Using playlist from directory state: {base_playlist_name}"
                )
        except Exception as e:
            logger.warning(f"Error reading playlist from directory state: {e}")

        # 2. The team's configured playlist. Resolution is shared with every
        #    other per-team lookup (resolve_team), rather than this task
        #    re-implementing "does the configured key appear in the team
        #    name?" — that ad-hoc rule is why the same team ended up spelled
        #    differently in every config section.
        if not base_playlist_name and teams:
            try:
                team = resolve_team(teams, match_info.my_team_name)
                if team and team.youtube_playlist:
                    base_playlist_name = team.youtube_playlist
                    logger.info(
                        f"Using playlist from [TEAM.*]: {base_playlist_name} "
                        f"(team '{team.name}')"
                    )
            except Exception as e:
                logger.warning(f"Error resolving team for playlist: {e}")

        # 3. If we have a base playlist name, derive processed and raw names
        if base_playlist_name:
            return base_playlist_name, base_playlist_name + " - Full Field"

        # 4. Try format-string based playlist configs
        processed_playlist_name = None
        raw_playlist_name = None

        if hasattr(config, "processed_playlist") and config.processed_playlist:
            try:
                processed_playlist_name = config.processed_playlist.name_format.format(
                    my_team_name=match_info.my_team_name,
                    opponent_team_name=match_info.opponent_team_name,
                    location=match_info.location,
                )
                logger.info(
                    f"Using processed playlist from config: {processed_playlist_name}"
                )
            except Exception as e:
                logger.warning(f"Error formatting processed playlist name: {e}")

        if hasattr(config, "raw_playlist") and config.raw_playlist:
            try:
                raw_playlist_name = config.raw_playlist.name_format.format(
                    my_team_name=match_info.my_team_name,
                    opponent_team_name=match_info.opponent_team_name,
                    location=match_info.location,
                )
                logger.info(f"Using raw playlist from config: {raw_playlist_name}")
            except Exception as e:
                logger.warning(f"Error formatting raw playlist name: {e}")

        if processed_playlist_name or raw_playlist_name:
            return processed_playlist_name, raw_playlist_name

        # 5. No mapping found — request via ntfy if not already waiting
        if ntfy_service and not ntfy_service.is_waiting_for_input(self.group_dir):
            logger.warning(
                f"No playlist mapping found for team '{match_info.my_team_name}'. Sending NTFY request."
            )
            await ntfy_service.request_playlist_name(
                self.group_dir, match_info.my_team_name
            )

        return None, None

    def __str__(self) -> str:
        """String representation of the task."""
        return f"YoutubeUploadTask({os.path.basename(self.group_dir)})"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "YoutubeUploadTask":
        """
        Create a YoutubeUploadTask from serialized data.

        Args:
            data: Dictionary containing task data

        Returns:
            YoutubeUploadTask instance
        """
        # Handle both 'group_dir' and 'item_path' for backward compatibility
        group_dir = data.get("group_dir") or data.get("item_path")
        return cls(group_dir=group_dir)

    @classmethod
    def deserialize(cls, data: dict[str, object]) -> "YoutubeUploadTask":
        """
        Deserialize a YoutubeUploadTask from its serialized data.

        Args:
            data: Dictionary containing serialized task data

        Returns:
            Deserialized YoutubeUploadTask instance
        """
        return cls.from_dict(data)


#: Group statuses at which the processed video must not be uploaded: the run
#: failed or was cancelled (a partial render may sit at its path), or a retry
#: is queued and will replace it.
_TRACKED_NOT_READY_STATUSES = frozenset(
    {"pipeline_failed", "pipeline_cancelled", "pipeline_queued_reprocess"}
)


def _tracked_not_ready(status: str | None, group_dir) -> bool:
    """Whether only the full-field video may be uploaded for this group now."""
    if status in _TRACKED_NOT_READY_STATUSES:
        return True
    if status in ("pipeline_complete", "ball_tracking_complete", "complete"):
        # The run finished; a step a crash left marked "running" in the
        # runner's state file must not hold the upload back.
        return False
    from pathlib import Path

    from video_grouper.pipeline.reprocess import is_pipeline_running

    try:
        return is_pipeline_running(Path(group_dir))
    except Exception:  # noqa: BLE001 -- unreadable run state: trust the status
        return False
