"""
YouTube upload task for uploading videos to YouTube.
"""

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from video_grouper.integrations.recordings.base import PublicationSaveError
from video_grouper.models import DirectoryState, MatchInfo
from video_grouper.utils.config import YouTubeConfig, resolve_team
from video_grouper.utils.paths import resolve_path
from video_grouper.utils.recording_timeline import CameraSpan, UploadSpans, camera_spans

from .base_upload_task import BaseUploadTask

logger = logging.getLogger(__name__)

# How often to ask YouTube again about a video it is still processing: often
# at first (most finish within the hour), then rarely. Each check is one
# videos.list call (1 quota unit per video).
YOUTUBE_RECHECK_EARLY_SECONDS = 5 * 60
YOUTUBE_RECHECK_SECONDS = 30 * 60
YOUTUBE_EARLY_WINDOW_SECONDS = 60 * 60
# A video still processing after this long is flagged for the camera manager.
YOUTUBE_PROCESSING_LIMIT_SECONDS = 24 * 60 * 60
# A blocked video is re-checked now and then: a released claim (after a
# dispute) makes it playable, and the game then publishes by itself.
YOUTUBE_BLOCKED_RECHECK_SECONDS = 6 * 60 * 60

_KIND_LABELS = {"processed": "ball-following video", "raw": "full-field video"}

#: Group statuses of a game waiting to be trimmed again (a restart from Trim or
#: Combine). Trimming queues its upload; until then nothing on disk is current.
BEFORE_TRIM_STATUSES = frozenset(
    {"downloaded", "combined", "combine_failed", "trim_failed"}
)
#: Statuses whose processing is still to finish: the tracked video follows.
TRACKED_FOLLOWS_STATUSES = frozenset({"trimmed", "pipeline_queued_reprocess"})
#: Group statuses at which the processed (Tracked) video must not be uploaded:
#: processing has not finished yet ("trimmed", kept until it does), failed or
#: was cancelled (a partial render may sit at its path), or a retry or a new
#: trim is queued and will replace it. Without a processing stage a trimmed group moves on to
#: "ball_tracking_complete" before its upload is queued.
_TRACKED_NOT_READY_STATUSES = (
    BEFORE_TRIM_STATUSES
    | TRACKED_FOLLOWS_STATUSES
    | {"pipeline_failed", "pipeline_cancelled"}
)
_TRACKED_DONE_STATUSES = frozenset(
    {"pipeline_complete", "ball_tracking_complete", "complete", "upload_blocked"}
)


def tracked_view_pending(status: str | None, group_dir: str) -> bool:
    """True when only the full-field video may be uploaded for the group now.

    Processing is still to run or running, failed, was cancelled, or a retry is
    queued: the file at the processed video's path is not a finished render. The
    full-field video still uploads and is published on its own, and the group
    keeps its status so its processing still runs or stays retryable (and it is
    not archived).
    """
    if status in _TRACKED_NOT_READY_STATUSES:
        return True
    from pathlib import Path

    from video_grouper.pipeline.reprocess import (
        is_pipeline_running,
        pipeline_has_failed_step,
    )

    try:
        if pipeline_has_failed_step(Path(group_dir)):
            # e.g. "Restart from Upload" on a failed run: the render at the
            # processed path is still the failed run's.
            return True
        if status in _TRACKED_DONE_STATUSES:
            # The run finished; a step a crash left marked "running" in the
            # runner's state file must not hold the upload back.
            return False
        return is_pipeline_running(Path(group_dir))
    except Exception:  # noqa: BLE001 -- unreadable run state: trust the status
        return False


def full_field_pending(group_dir: str, storage_path: str) -> bool:
    """Whether the full-field video of a group whose tracked view is pending
    still needs uploading, a YouTube answer or publishing."""
    try:
        state = DirectoryState(group_dir, storage_path)
        uploaded = state.get_uploaded_videos()
        raw = uploaded.get("raw")
        published = state.get_full_field_published()
        if raw and uploaded.get("processed") and state.status != "pipeline_failed":
            # Processed again after both views were published.
            return False
        if not raw and state.status in (
            "pipeline_cancelled",
            "pipeline_queued_reprocess",
        ):
            # Stopped or queued again before anything was uploaded: only a
            # video whose file was replaced since is still to send.
            return state.get_replaced_full_field() is not None
        # Until it is published: a stop between YouTube's "it plays" and the
        # publication must not leave the game page without it.
        return not raw or published != raw
    except Exception:  # noqa: BLE001 -- unreadable state: let the upload decide
        return True


def full_field_problem(path: str | None, where: str = "") -> str | None:
    """Why the full-field video at *path* cannot be uploaded, or None.

    A missing, empty or unreadable file is reported with what to do, instead
    of being sent to YouTube.
    """
    hint = "Restart the recording from Trim to rebuild it."
    if not path:
        folder = f" in {where}" if where else ""
        return f"No full-field video (a -raw.mp4 file) was found{folder}. {hint}"
    if not os.path.exists(path):
        return f"The full-field video ({os.path.basename(path)}) is missing. {hint}"
    if os.path.getsize(path) == 0:
        return f"The full-field video ({os.path.basename(path)}) is empty. {hint}"
    unreadable = _video_unreadable(path)
    if unreadable:
        return (
            f"The full-field video ({os.path.basename(path)}) could not be "
            f"read ({unreadable}). {hint}"
        )
    return None


def _video_unreadable(path: str) -> str | None:
    """Open *path* (no decode): None when it has a video stream with a
    length, else what is wrong with it."""
    try:
        from video_grouper.utils.ffmpeg_utils import av_open_read

        with av_open_read(path) as container:
            if not container.streams.video:
                return "no video stream"
            if not (container.duration or container.streams.video[0].duration):
                return "no duration"
    except Exception as e:  # noqa: BLE001 -- any read failure means unusable
        return str(e)
    return None


#: How long an unanswered playlist question holds an upload back.
PLAYLIST_QUESTION_WAIT = timedelta(hours=24)


def playlist_question_open(ntfy_service, group_dir: str) -> bool:
    """Is a playlist question for *group_dir* waiting for an answer, and was it
    sent recently enough to keep waiting?"""
    waiting_since = getattr(ntfy_service, "waiting_since", None)
    if waiting_since is None:
        return False
    sent = waiting_since(group_dir, "playlist_name")
    if not isinstance(sent, datetime):
        return False
    return datetime.now() - sent < PLAYLIST_QUESTION_WAIT


def upload_privacy(youtube_config, team_game: bool) -> str:
    """The YouTube visibility for a recording's full-game videos.

    A recording linked to a scheduled game of the install's team uses
    ``team_game_privacy`` (Unlisted by default, so teammates can play it from
    the game page); everything else uses ``privacy_status``.
    """
    if team_game:
        chosen = getattr(youtube_config, "team_game_privacy", None)
        if isinstance(chosen, str) and chosen.strip():
            return chosen.strip()
    return youtube_config.privacy_status


def _only_recheck_needed(group_dir: str) -> bool:
    """True when nothing is left to upload: the full-field video (always
    uploaded) has an id, and so does the ball-following video if one is on
    disk. Then a run only asks YouTube again; it needs no local files."""
    ids = DirectoryState(group_dir).get_uploaded_videos()
    if not ids.get("raw"):
        return False
    if ids.get("processed"):
        return True
    try:
        for sub in os.listdir(group_dir):
            sub_dir = os.path.join(group_dir, sub)
            if sub == "clips" or not os.path.isdir(sub_dir):
                continue
            for name in os.listdir(sub_dir):
                # A tracked video, whether or not its full-field "-raw.mp4" is
                # still beside it (that one may be deleted once uploaded).
                if name.endswith(".mp4") and not name.endswith("-raw.mp4"):
                    return False  # a processed video still to upload
    except OSError:
        pass
    return True


def _waiting_on_youtube(group_dir: str) -> bool:
    """True when every video is uploaded and only YouTube's answer is pending."""
    return isinstance(DirectoryState(group_dir).get_youtube_availability(), dict)


def _asked_by_restart(record: dict | None) -> bool:
    """The availability record carries a restart from Upload's marks: due now
    and not reported (see DirectoryState.recheck_youtube_now)."""
    return (
        isinstance(record, dict)
        and record.get("next_check") == 0
        and record.get("reported") is False
    )


def youtube_recheck_not_due(group_dir: str, now: float | None = None) -> bool:
    """True while *group_dir*'s videos are uploaded but waiting on YouTube
    (processing or blocked) and the next availability check is not due yet.

    The state auditor re-queues such groups every minute; this keeps that from
    costing a YouTube call (and a TTT report) each time.
    """
    state = DirectoryState(group_dir)
    record = state.get_youtube_availability()
    if not isinstance(record, dict):
        return False
    try:
        next_check = float(record.get("next_check", 0))
    except (TypeError, ValueError):
        return False
    if (time.time() if now is None else now) >= next_check:
        return False
    # A tracked video a retry just finished is uploaded now, not when the
    # full-field video's next check is due (up to hours for a blocked one).
    uploaded = state.get_uploaded_videos()
    tracked_waiting = (
        bool(uploaded.get("raw"))
        and not uploaded.get("processed")
        and not _only_recheck_needed(group_dir)
        and not tracked_view_pending(state.status, group_dir)
    )
    return not tracked_waiting


def youtube_answer_due(group_dir: str) -> bool:
    """True when an uploaded video waits on YouTube and it is time to ask again."""
    return _waiting_on_youtube(group_dir) and not youtube_recheck_not_due(group_dir)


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
    playback_spans: UploadSpans = field(default_factory=dict, compare=False, hash=False)
    # Receipts whose local write failed, kept until it succeeds: kind ->
    # (video id, spans, the publication attempt the upload was made for, as it
    # was when the upload started).
    _upload_receipts: dict[str, tuple[str, list[CameraSpan], dict | None]] = field(
        default_factory=dict, init=False, repr=False, compare=False, hash=False
    )
    # After execute(): what YouTube says about the uploaded videos. One of
    # "ready" (all play), "waiting" (still processing), "blocked" (at least
    # one will not play), "not_due" (waiting, and not time to ask again),
    # "superseded" (a restart or newer request replaced the requested render's
    # attempt before its upload, or changed the availability record while
    # YouTube was asked: nothing to report, the next pass does), or
    # None (the upload itself did not finish). ``youtube_reason`` says why for
    # anything but "ready"; ``youtube_ready_ids`` maps kind -> id of the
    # videos that play; ``youtube_newly_blocked`` is True the first time a
    # group is found blocked, so the camera manager is told once.
    youtube_outcome: str | None = field(default=None, compare=False, hash=False)
    youtube_reason: str = field(default="", compare=False, hash=False)
    youtube_ready_ids: dict = field(
        default_factory=dict, compare=False, hash=False, repr=False
    )
    youtube_newly_blocked: bool = field(default=False, compare=False, hash=False)
    # True when this check found what the last one did (the same outcome, and
    # for each video the same id, state and reason) and that result reached
    # the recording's destination: it need not be reported again.
    youtube_unchanged: bool = field(default=False, compare=False, hash=False)
    # When this pass's availability record was written (its ``checked_at``),
    # so the processor marks that record's result reported, not a later one.
    youtube_checked_at: float | None = field(default=None, compare=False, hash=False)
    # Set by execute()/restore_completed_upload(): processing has not finished
    # (it is still to run, failed, or a retry is pending), so only the
    # full-field video is uploaded and published, and the group keeps its
    # status instead of completing.
    full_field_only: bool = field(default=False, compare=False, hash=False)
    # Why the upload could not run, for the step report and the dashboard
    # (e.g. the full-field video is missing). Empty when it ran.
    failure_reason: str = field(default="", compare=False, hash=False)
    # Set by the upload processor: the recording is linked to a scheduled
    # game of the install's team, so both views use team_game_privacy.
    team_game: bool = field(default=False, compare=False, hash=False)
    # The requested render's upload attempt this task serves (set by the
    # UploadProcessor; not saved). The processed video's receipt is bound to it
    # in the same write that saves it.
    publication: dict | None = field(default=None, compare=False, hash=False)
    # Set by the UploadProcessor for a pass that only asks YouTube again about
    # a blocked upload, or only tries the game's publication again: the upload
    # step is not reported "running" again, nor an unchanged result (TTT
    # raises an alert for each "complete" or "failed" report it takes).
    quiet_pass: bool = field(default=False, compare=False, hash=False)
    # Set with quiet_pass for a pass that only sends the game's publication of
    # an already reported video again: its completion is not reported again.
    resend_only: bool = field(default=False, compare=False, hash=False)
    # Reasons for videos YouTube rejected during this run's upload, by id: the
    # rejection is already confirmed even if a later status lookup fails.
    _rejected: dict = field(default_factory=dict, compare=False, hash=False, repr=False)

    def begin_pass(self) -> None:
        """Forget what an earlier pass of this task found. A task the queue
        retries is the same object: nothing it set last time (a video id, a
        YouTube answer) may stand in for this pass's own result."""
        self.youtube_video_id = self.raw_youtube_video_id = None
        self.playback_spans = {}
        self.youtube_outcome = None
        self.youtube_reason = ""
        self.youtube_ready_ids = {}
        self.youtube_newly_blocked = False
        self.youtube_unchanged = False
        self.youtube_checked_at = None
        self.full_field_only = False
        self.failure_reason = ""
        self.publication = None
        self.quiet_pass = False
        self.resend_only = False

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

    @staticmethod
    def _video_paths(group_dir: str) -> tuple[str | None, str | None]:
        subdirs = [
            d
            for d in os.listdir(group_dir)
            if d != "clips" and os.path.isdir(os.path.join(group_dir, d))
        ]
        if len(subdirs) != 1:
            return None, None
        video_dir = os.path.join(group_dir, subdirs[0])
        for name in os.listdir(video_dir):
            if name.endswith("-raw.mp4"):
                return (
                    os.path.join(video_dir, name),
                    os.path.join(video_dir, name.removesuffix("-raw.mp4") + ".mp4"),
                )
        return None, None

    def _restore_playback_spans(self, state: DirectoryState) -> None:
        snapshots = state.get_uploaded_video_timelines(strict=True)
        self.playback_spans = {}
        if self.youtube_video_id and (tracked := snapshots.get(self.youtube_video_id)):
            self.playback_spans["tracked"] = tracked
        if self.raw_youtube_video_id and (
            raw := snapshots.get(self.raw_youtube_video_id)
        ):
            self.playback_spans["full_field"] = raw

    def restore_completed_upload(self, storage_path: str) -> bool:
        """Load a finished upload from disk without checking YouTube auth."""
        group_dir = str(resolve_path(self.group_dir, storage_path))
        state = DirectoryState(group_dir, storage_path)
        self._save_upload_receipts(state)
        self.full_field_only = tracked_view_pending(state.status, group_dir)
        uploaded = state.get_uploaded_videos(strict=True)
        if not uploaded.get("raw"):
            return False
        if self.full_field_only and state.get_full_field_published() == uploaded.get(
            "raw"
        ):
            # Already published on its own: nothing to restore until
            # processing finishes the tracked video.
            return False
        if isinstance(state.get_youtube_availability(), dict):
            # YouTube was still processing or blocking a video at the last
            # check: execute() asks again before anything is published.
            return False
        if not self.full_field_only and not _only_recheck_needed(group_dir):
            # A ball-following video is still to upload: execute() does that.
            return False
        saved = {v for v in (uploaded.get("raw"), uploaded.get("processed")) if v}
        if not saved <= state.get_youtube_playable_ids():
            # Never confirmed playable (an upload saved by a version before
            # 2026-12-04 has no availability record either). Mark it unchecked,
            # like a fresh upload, so execute() only asks YouTube about the saved
            # ids instead of needing the local files to upload again.
            state.mark_youtube_unchecked()
            return False
        self.youtube_video_id = uploaded.get("processed")
        self.raw_youtube_video_id = uploaded["raw"]
        self._restore_playback_spans(state)
        return True

    def _save_upload_receipts(self, state: DirectoryState) -> None:
        # A local write may fail after the provider returned an ID. Keep its
        # receipt on the queued task until the write succeeds.
        for kind, (video_id, spans, publication) in list(self._upload_receipts.items()):
            try:
                state.record_uploaded_video(
                    kind,
                    video_id,
                    spans,
                    on_write=self._binder(kind, video_id, publication),
                )
            except Exception as e:
                raise PublicationSaveError(
                    f"Could not save YouTube upload receipt for {self.group_dir}"
                ) from e
            # (record_uploaded_video also marks the group "unchecked" in the same
            # write, so a restart before the availability check rechecks it.)
            del self._upload_receipts[kind]

    async def execute(
        self,
        youtube_config=None,
        ntfy_service=None,
        storage_path=None,
        teams=None,
        *,
        finalize_group: bool = True,
    ) -> bool:
        """
        Execute the YouTube upload task.

        Args:
            youtube_config: YouTube configuration (provided by processor)
            ntfy_service: NTFY service (provided by processor)
            finalize_group: The upload processor defers this until publication is saved.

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
            self.failure_reason = ""
            self.full_field_only = tracked_view_pending(
                DirectoryState(resolved_group_dir, storage_path).status,
                resolved_group_dir,
            )
            if youtube_recheck_not_due(resolved_group_dir):
                # Uploaded already; YouTube was still processing (or blocking)
                # it at the last check, and the next one is not due yet.
                self.youtube_outcome = "not_due"
                return False
            if _waiting_on_youtube(resolved_group_dir) and (
                _only_recheck_needed(resolved_group_dir)
                or (
                    self.full_field_only
                    and DirectoryState(resolved_group_dir)
                    .get_uploaded_videos()
                    .get("raw")
                )
            ):
                # Every video is on YouTube already; only its answer is
                # pending. Re-check with the saved ids -- no playlist names,
                # no match info and no local video files are needed.
                return await self._recheck_only(
                    resolved_group_dir,
                    storage_path,
                    credentials_file,
                    token_file,
                    finalize_group=finalize_group,
                )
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

            # A playlist is optional. Wait only while a question about it is
            # open on the phone (and not for ever); otherwise upload without.
            if not processed_playlist_name and not raw_playlist_name:
                if playlist_question_open(ntfy_service, self.group_dir):
                    logger.info(
                        f"Waiting for playlist name response for {resolved_group_dir}"
                    )
                    return False  # Will be retried later
                logger.info(
                    "YOUTUBE_UPLOAD: no playlist set for %s; uploading without one",
                    resolved_group_dir,
                )

            privacy_status = upload_privacy(youtube_config, self.team_game)
            logger.info(
                "YOUTUBE_UPLOAD: %s uploads as %s (%s)",
                self.group_dir,
                privacy_status,
                "shared with the team's game" if self.team_game else "not shared",
            )
            uploader = YouTubeUploader(credentials_file, token_file)
            success = True

            # Find the subdirectory containing the videos
            raw_video_path, processed_video_path = self._video_paths(resolved_group_dir)
            if not DirectoryState(resolved_group_dir).get_uploaded_videos().get(
                "raw"
            ) and (
                problem := await asyncio.to_thread(
                    full_field_problem, raw_video_path, resolved_group_dir
                )
            ):
                logger.error("YOUTUBE_UPLOAD: %s: %s", self.group_dir, problem)
                self.failure_reason = problem
                await self._record_problem(resolved_group_dir, storage_path, problem)
                return False

            # Which of the two videos are already on YouTube? This task
            # uploads processed + raw and only marks the group complete
            # when BOTH land, so without this check a failure on the
            # second one re-uploads the first on every retry -- a
            # duplicate video and 1,600 wasted quota units out of a
            # daily allowance of six uploads.
            _state = DirectoryState(resolved_group_dir, storage_path)
            self._save_upload_receipts(_state)
            already = _state.get_uploaded_videos(strict=True)
            # Decide again on the state just read: a retry may have started
            # (or failed) while the playlist lookup was awaited.
            self.full_field_only = tracked_view_pending(
                _state.status, resolved_group_dir
            )
            files = list(_state.files.values())
            self.youtube_video_id = self.raw_youtube_video_id = None
            self.playback_spans = {}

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
            elif self.full_field_only:
                logger.info(
                    "Skipping processed video for %s: processing has not finished "
                    "(status %s); uploading the full-field video only",
                    self.group_dir,
                    _state.status,
                )
            elif processed_video_path and os.path.exists(processed_video_path):
                from pathlib import Path

                from video_grouper.pipeline.stabilization_publication import (
                    still_uploads,
                )

                if not await asyncio.to_thread(
                    still_uploads, Path(resolved_group_dir), self.publication
                ):
                    # A restart or a newer request replaced this pass's
                    # attempt since it started: that attempt uploads the
                    # render. Uploading it here too would leave a copy on
                    # YouTube that nothing uses.
                    logger.info(
                        "YOUTUBE_UPLOAD: %s: this upload attempt was replaced; "
                        "not uploading",
                        self.group_dir,
                    )
                    self.youtube_outcome = "superseded"
                    return False
                spans = camera_spans(processed_video_path, files)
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

                video_id = await self._upload(
                    uploader,
                    processed_video_path,
                    title,
                    description,
                    privacy_status=privacy_status,
                    playlist_id=playlist_id,
                    on_video_id=self._receipt_saver(
                        _state, "processed", spans, self.publication
                    ),
                )

                if not video_id:
                    logger.error(
                        f"Failed to upload processed video: {processed_video_path}"
                    )
                    success = False
                else:
                    # Expose for UploadProcessor → TTT step artifact reporting
                    self.youtube_video_id = video_id
                    self._upload_receipts["processed"] = (
                        video_id,
                        spans,
                        self.publication,
                    )
                    self._save_upload_receipts(_state)

            # Upload raw (trimmed full-field) video
            if already.get("raw"):
                logger.info(
                    "Skipping raw video for %s: already uploaded as %s",
                    self.group_dir,
                    already["raw"],
                )
                self.raw_youtube_video_id = already["raw"]
            elif raw_video_path and os.path.exists(raw_video_path):
                spans = camera_spans(raw_video_path, files)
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

                video_id = await self._upload(
                    uploader,
                    raw_video_path,
                    title,
                    description,
                    privacy_status=privacy_status,
                    playlist_id=playlist_id,
                    on_video_id=self._receipt_saver(_state, "raw", spans),
                )

                if not video_id:
                    logger.error(f"Failed to upload raw video: {raw_video_path}")
                    success = False
                else:
                    self.raw_youtube_video_id = video_id
                    self._upload_receipts["raw"] = (video_id, spans, None)
                    self._save_upload_receipts(_state)

            if success:
                self._restore_playback_spans(_state)
                logger.info(
                    f"Successfully uploaded videos for {self.group_dir} to YouTube"
                )
                # Uploaded is not watchable: YouTube may still be processing
                # the video, or a Content ID claim may block it. Only a game
                # whose videos play is complete (and reported as published).
                if not await self._check_availability(uploader, _state):
                    return False
                if self.full_field_only:
                    logger.info(
                        "YOUTUBE_UPLOAD: full-field video for %s plays; processing "
                        "has not finished, so the group keeps its status",
                        self.group_dir,
                    )
                elif finalize_group:
                    await self._mark_complete(storage_path)
                else:
                    logger.info(
                        "YOUTUBE_UPLOAD: Task completed successfully for %s",
                        self.group_dir,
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

            if isinstance(
                e, YouTubeQuotaError | YouTubeUploadRejectedError | PublicationSaveError
            ):
                raise  # The processor holds (quota) or fails (rejected) it
            logger.error(f"Error during YouTube upload for {self.group_dir}: {e}")
            return False

    def _receipt_saver(
        self, state: DirectoryState, kind: str, spans, publication: dict | None = None
    ):
        """Save the upload's id the moment YouTube returns it, before the
        processing check and playlist insert, so a stop in between finds the
        upload instead of making a duplicate (the uploader logs a failure here;
        the receipt is saved again after the upload returns)."""

        def save(video_id: str) -> None:
            state.record_uploaded_video(
                kind,
                video_id,
                spans,
                on_write=self._binder(kind, video_id, publication),
            )

        return save

    @staticmethod
    def _binder(kind: str, video_id: str, publication: dict | None):
        """What else the receipt's write records: the requested render's
        attempt the upload was made for (*publication*, captured when the
        upload started) owns its processed upload; a replaced attempt's upload
        is not recorded at all."""
        if kind != "processed" or not publication:
            return None
        from video_grouper.pipeline.stabilization_publication import bind_upload

        return lambda state_data: bind_upload(state_data, publication, video_id)

    async def _upload(self, uploader, path: str, *args, **kwargs) -> str | None:
        """Upload one video. A video YouTube rejects right after the upload
        (e.g. a Content ID claim) still has an id: return it, so it is recorded
        and reported as blocked instead of being uploaded again."""
        from video_grouper.utils.youtube_upload import YouTubeUploadRejectedError

        try:
            return await asyncio.to_thread(uploader.upload_video, path, *args, **kwargs)
        except YouTubeUploadRejectedError as rejected:
            if not rejected.video_id:
                raise
            logger.error("YOUTUBE_UPLOAD: %s", rejected)
            self._rejected[rejected.video_id] = str(rejected)
            return rejected.video_id

    async def _record_problem(
        self, group_dir: str, storage_path: str, problem: str
    ) -> None:
        """Show *problem* on the dashboard, keeping the group's status (a
        failed group's own error stays in its pipeline steps)."""
        try:
            await asyncio.to_thread(
                DirectoryState(group_dir, storage_path).set_error_message, problem
            )
        except Exception as e:  # noqa: BLE001 -- best-effort display
            logger.warning("YOUTUBE_UPLOAD: could not record %r: %s", problem, e)

    async def _mark_complete(self, storage_path: str) -> None:
        try:
            resolved = str(resolve_path(self.group_dir, storage_path))
            await DirectoryState(resolved, storage_path).update_group_status("complete")
            logger.info(
                f"YOUTUBE_UPLOAD: Updated state to 'complete' for {self.group_dir}"
            )
        except Exception as state_err:
            logger.warning(f"YOUTUBE_UPLOAD: Could not update state: {state_err}")
        logger.info(f"YOUTUBE_UPLOAD: Task completed successfully for {self.group_dir}")

    async def _recheck_only(
        self,
        resolved_group_dir: str,
        storage_path: str,
        credentials_file: str,
        token_file: str,
        *,
        finalize_group: bool = True,
    ) -> bool:
        """Ask YouTube again about videos already uploaded; publish if they play."""
        from video_grouper.utils.youtube_upload import YouTubeUploader

        state = DirectoryState(resolved_group_dir, storage_path)
        ids = state.get_uploaded_videos()
        self.youtube_video_id = ids.get("processed")
        self.raw_youtube_video_id = ids.get("raw")
        uploader = YouTubeUploader(credentials_file, token_file)
        self._restore_playback_spans(state)
        if not await self._check_availability(uploader, state):
            return False
        if finalize_group and not self.full_field_only:
            await self._mark_complete(storage_path)
        return True

    async def _check_availability(self, uploader, state: DirectoryState) -> bool:
        """Ask YouTube whether the uploaded videos play; record the answer.

        True when every uploaded video plays. Otherwise sets
        ``youtube_outcome`` to "waiting" or "blocked", keeps the group out of
        "complete" (blocked groups become ``upload_blocked``) with the reason
        in error_message, and schedules the next check.
        """
        from video_grouper.models.directory_state import UPLOAD_BLOCKED_STATUS

        uploaded = {
            kind: vid
            for kind, vid in (
                ("processed", self.youtube_video_id),
                ("raw", self.raw_youtube_video_id),
            )
            if vid
        }
        from video_grouper.utils.youtube_upload import VideoAvailability

        results = {
            kind: await asyncio.to_thread(uploader.check_availability, vid)
            for kind, vid in uploaded.items()
        }
        for kind, vid in uploaded.items():
            if vid in self._rejected and not results[kind].settled:
                # Rejected during the upload; a failed lookup can't undo that.
                results[kind] = VideoAvailability("blocked", self._rejected[vid])
        self.youtube_ready_ids = {
            kind: uploaded[kind] for kind, r in results.items() if r.playable
        }
        if all(r.playable for r in results.values()):
            state.mark_youtube_playable(list(uploaded.values()))
            if self.full_field_only and state.error_message:
                # The earlier "still processing" or block message is stale.
                state.set_error_message(None)
            self.youtube_outcome = "ready"
            return True

        now = time.time()
        # What the record says now (after YouTube answered): a restart from
        # Upload during the lookup is seen here, and the record is written
        # below only if nothing changed it since.
        seen = state.get_youtube_availability()
        previous = seen or {}
        # YouTube no longer has a video it accepted (seen on two checks in a
        # row, so one odd lookup can't cause a duplicate): forget its receipt
        # so the next run uploads it again instead of re-checking a dead id.
        gone = [
            kind
            for kind, r in results.items()
            if r.state == "gone"
            and ((previous.get("videos") or {}).get(kind) or {}).get("state") == "gone"
            and ((previous.get("videos") or {}).get(kind) or {}).get("id")
            == uploaded[kind]
        ]
        if gone:
            state.forget_uploaded_videos(gone)
            self.youtube_outcome = "waiting"
            self.youtube_reason = (
                "YouTube: no longer has the uploaded video; uploading it again"
            )
            if state.status == UPLOAD_BLOCKED_STATUS:
                state.replace_status(
                    UPLOAD_BLOCKED_STATUS, "pipeline_complete", self.youtube_reason
                )
            elif self.full_field_only:
                state.set_error_message(self.youtube_reason)
            logger.warning(
                "YOUTUBE_UPLOAD: %s: YouTube no longer has %s; uploading again",
                self.group_dir,
                ", ".join(uploaded[k] for k in gone),
            )
            return False
        # The processing clock runs only while YouTube says "processing": a
        # stretch of failed lookups (or a block) before that does not count.
        was_processing = any(
            isinstance(v, dict) and v.get("state") == "processing"
            for v in (previous.get("videos") or {}).values()
        )
        try:
            since = float(previous.get("since", now)) if was_processing else now
        except (TypeError, ValueError):
            since = now
        waiting = [k for k, r in results.items() if not r.settled]
        # Only YouTube saying "still processing" counts toward the limit: a
        # status we could not read (network, quota) says nothing about it.
        over_limit = (
            any(r.state == "processing" for r in results.values())
            and now - since >= YOUTUBE_PROCESSING_LIMIT_SECONDS
        )
        blocked = [k for k, r in results.items() if r.settled and not r.playable]
        if waiting and not over_limit:
            early = now - since < YOUTUBE_EARLY_WINDOW_SECONDS
            delay = YOUTUBE_RECHECK_EARLY_SECONDS if early else YOUTUBE_RECHECK_SECONDS
        else:
            delay = YOUTUBE_BLOCKED_RECHECK_SECONDS
        # A video YouTube has blocked is reported as blocked at once, even
        # while the other one is still processing (that one keeps the quick
        # re-check, and publishes when it plays).
        outcome = "blocked" if blocked or over_limit else "waiting"
        reasons = []
        for kind, r in results.items():
            if r.playable:
                continue
            why = r.reason
            if r.state == "processing" and over_limit:
                hours = YOUTUBE_PROCESSING_LIMIT_SECONDS // 3600
                why = f"YouTube is still processing it after {hours} hours"
            reasons.append(f"{_KIND_LABELS.get(kind, kind)}: {why}")
        reason = "YouTube: " + "; ".join(reasons)
        videos = {
            kind: {"id": uploaded[kind], "state": r.state, "reason": r.reason}
            for kind, r in results.items()
        }
        # ``reported``: the last report of this result reached the recording's
        # destination (the upload processor records it after reporting; a
        # restart from Upload clears it). A record saved before it was kept
        # counts as reported. A changed result is new: not reported yet.
        self.youtube_unchanged = (
            previous.get("outcome") == outcome
            and previous.get("videos") == videos
            and previous.get("reported", True) is not False
        )
        self.youtube_checked_at = now
        saved, status_now = state.save_youtube_check(
            seen,
            {
                "outcome": outcome,
                "since": since,
                "checked_at": now,
                "next_check": now + delay,
                "videos": videos,
                "reported": self.youtube_unchanged,
            },
        )
        if not saved:
            # A restart from Upload (or a new attempt) changed the record
            # while YouTube was asked: leave it and the status to it. Its
            # pass, due now, asks again and reports.
            logger.info(
                "YOUTUBE_UPLOAD: %s: restarted while YouTube was asked; the "
                "next pass checks and reports",
                self.group_dir,
            )
            self.youtube_outcome = "superseded"
            return False
        self.youtube_outcome = outcome
        self.youtube_reason = reason
        if self.full_field_only:
            # Processing has not finished: the group keeps its status (its
            # processing still runs or stays retryable); the reason is shown
            # beside it.
            self.youtube_newly_blocked = outcome == "blocked" and (
                previous.get("outcome") != "blocked"
            )
            state.set_error_message(reason)
            log = logger.error if outcome == "blocked" else logger.info
            log("YOUTUBE_UPLOAD: %s not published yet. %s", self.group_dir, reason)
            return False
        # The status this pass began with: a status changed since (a retry or
        # a new run queued) is left alone below. Except a restart from Upload
        # that set it back while YouTube was asked (the record this check read
        # carries its marks): this pass asked YouTube for it, so its result
        # is the restart's.
        expected = state.status
        if (
            status_now != expected
            and status_now == "pipeline_complete"
            and _asked_by_restart(seen)
        ):
            expected = status_now
        self.youtube_newly_blocked = (
            outcome == "blocked" and expected != UPLOAD_BLOCKED_STATUS
        )
        if outcome == "blocked":
            status = UPLOAD_BLOCKED_STATUS
        elif expected == UPLOAD_BLOCKED_STATUS:
            # The block cleared; the sibling is still processing.
            status = "pipeline_complete"
        else:
            status = expected
        if not state.replace_status(expected, status, reason):
            # A retry changed the status during this upload: leave it.
            state.set_error_message(reason)
        log = logger.error if outcome == "blocked" else logger.info
        log("YOUTUBE_UPLOAD: %s not published yet. %s", self.group_dir, reason)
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
