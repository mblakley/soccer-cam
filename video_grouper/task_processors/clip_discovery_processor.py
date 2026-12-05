"""
Polling processor that discovers pending moment tags and highlight reels,
computes video offsets, creates clip records, and queues extraction tasks.

Which recordings have their tags cut, and from which file, is decided by the
group's status (``_AWAITING_RENDER_STATUSES`` / ``_SETTLED_STATUSES`` below).
The retry-safe API registers one clip per tag. Discovery acknowledges the
offset after the clip is durably queued, or after it has already finished.
"""

import logging
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import uuid4

from video_grouper.api_integrations.moment_api_client import MomentApiClient
from video_grouper.integrations.device_link import WORK, RemoteChanges, Version
from video_grouper.integrations.device_link.changes import backoff_seconds
from video_grouper.integrations.ttt_recording_time import playback_spans
from video_grouper.models import DirectoryState, MatchInfo, RecordingFile
from video_grouper.task_processors.recording_locator import (
    find_combined_video,
    ready_broadcast_for,
    trimmed_raw_for,
)
from video_grouper.utils.config import Config
from video_grouper.utils.ffmpeg_utils import get_video_stream_timing
from video_grouper.utils.recording_timeline import (
    CameraSpan,
    PlaybackSpan,
    camera_spans,
    match_playback_span,
)

from .base_polling_processor import PollingProcessor
from .services.timestamp_matcher import (
    compute_clip_boundaries,
    compute_combined_offset,
    compute_trimmed_offset,
)
from .tasks.clips.clip_extraction_task import ClipExtractionTask, source_version
from .tasks.clips.highlight_compilation_task import HighlightCompilationTask

logger = logging.getLogger(__name__)

type _RecordingVersion = tuple[float, str, tuple[int, int, int] | None]

# Tags are placed on the trimmed, game-clock timeline, so a group with no
# trimmed video (pending, downloaded, combined, combine_failed, trim_failed,
# not_a_game, skipped) has nothing to cut from and is left alone. A re-trim
# puts a group back to ``combined``, so its tags wait for the new timeline.

# Trimmed, with the broadcast render still to come when this install renders
# one. Tags wait for that render: a tag is cut once and never revisited, so
# cutting it now would fix the clip to the full-field view for good. On an
# install with no post-trim processing the trimmed video is already the final
# one, and the tags are cut from it straight away.
_AWAITING_RENDER_STATUSES = frozenset({"trimmed", "pipeline_queued_reprocess"})

# The trimmed video is settled: cut now. ``ready_broadcast_for`` picks the
# broadcast view when a finished, current one is there (after
# ``pipeline_complete``; ``ball_tracking_complete`` / ``complete`` / ``archived``
# with a render), else the trimmed full-field video: no render on this install
# (the default, where a game goes ``ball_tracking_complete`` -> ``complete``), or
# a render that failed or was cancelled and may never produce a broadcast.
# ``complete`` and ``archived`` are further limited by the archive step
# (``_archive_hold``): a clip is never written into a game folder that is being
# copied to the archive or removed from this drive.
_SETTLED_STATUSES = frozenset(
    {
        "ball_tracking_complete",
        "pipeline_complete",
        "pipeline_failed",
        "pipeline_cancelled",
        "complete",
        "archived",
        # YouTube refused the upload: the local videos are done and stay put.
        "upload_blocked",
    }
)


@dataclass(frozen=True)
class _ClipTimeline:
    recording_files: list[RecordingFile]
    camera_timezone: str
    requested_trim: str
    video_origin: float
    video_duration: float
    clip_camera_spans: list[CameraSpan]
    clip_spans: list[PlaybackSpan]
    combined_spans_by_file: dict[str, list[PlaybackSpan]]
    source_stamp: tuple[int, ...]

    def offsets(self, tagged_at: datetime) -> tuple[float, float, float] | None:
        """Return the combined offset, playback position, and cutter position."""
        trimmed: float | None
        center: float | None
        if self.clip_spans:
            match = match_playback_span(tagged_at, self.clip_spans)
            if match is None:
                return None
            index, trimmed = match
            file_name = self.clip_camera_spans[index]["file_name"]
            combined_spans = self.combined_spans_by_file.get(file_name)
            if combined_spans:
                combined_match = match_playback_span(tagged_at, combined_spans)
                combined = combined_match[1] if combined_match is not None else None
            else:
                combined = compute_combined_offset(
                    tagged_at,
                    self.recording_files,
                    self.camera_timezone,
                    source_file=file_name,
                )
            # The sidecar uses muxed PTS. The cutter starts at the first video frame.
            center = trimmed - self.video_origin
        else:
            combined = compute_combined_offset(
                tagged_at, self.recording_files, self.camera_timezone
            )
            trimmed = (
                compute_trimmed_offset(combined, self.requested_trim)
                if combined is not None
                else None
            )
            center = trimmed
        if (
            combined is None
            or trimmed is None
            or center is None
            or not 0 <= center < self.video_duration
        ):
            return None
        return combined, trimmed, center


# Privacy values a server may request for one clip's upload.
_UPLOAD_PRIVACY = {"private", "unlisted", "public"}


def requested_privacy(tag: dict) -> str | None:
    """The YouTube privacy the server requested for this tag's clip, if any.

    A server can ask for a specific privacy per clip (for example, ``unlisted``
    for clips its users chose to share by link). Anything else falls back to
    ``[YOUTUBE] privacy_status``.
    """
    value = tag.get("upload_privacy")
    # isinstance first: an unhashable value (a list or object) must fall back, not raise.
    return value if isinstance(value, str) and value in _UPLOAD_PRIVACY else None


class ClipDiscoveryProcessor(PollingProcessor):
    """Discovers pending moment tags and queues clip extraction tasks.

    A recording's tags are asked for when it becomes ready, when it changes
    (re-trimmed, rendered), and -- for tags that arrive later -- when the
    device link's work counter moved since its last check (a new or changed
    tag moves it; ``changes``). Without a device link to say so (``changes``
    None: a moment-tagging service of its own), a finished game is asked about
    again every ``settled_recheck_seconds``. A check that failed is retried
    after ``retry_seconds``, doubling up to ``retry_max_seconds``.
    """

    settled_recheck_seconds: float = 15 * 60
    retry_seconds: float = 60.0
    retry_max_seconds: float = 600.0

    def __init__(
        self,
        storage_path: str,
        config: Config,
        api_client: MomentApiClient,
        clip_processor,  # forward ref to ClipProcessor
        poll_interval: int = 60,
        *,
        discover_legacy_highlights: bool = True,
        changes: RemoteChanges | None = None,
    ):
        super().__init__(storage_path, config, poll_interval)
        self.api_client = api_client
        self.changes = changes
        self.clip_processor = clip_processor
        self._discover_legacy_highlights = discover_legacy_highlights
        # In-memory set of tag ids currently being processed. Discovery polls
        # can overlap (cycle 2 starts before cycle 1 finishes PATCHing all
        # offsets), so without this guard the same tag is processed twice and
        # we get duplicate moment_clips rows. Same pattern as
        # ClipRequestProcessor._processing.
        self._processing: set[str] = set()
        # Acknowledged tags can still appear until their clip starts.
        self._placed: set[str] = set()
        # Tags that cannot be placed on the trimmed video (outside the
        # recording, or before the trim start), with the recording version they
        # were judged at. They stay pending upstream; they are looked at again
        # only when the group state or footage changes (a re-trim).
        self._unplaceable: dict[str, _RecordingVersion] = {}
        # group_dir -> (recording version, work counter, monotonic time) of its
        # last successful tag check.
        self._checked: dict[str, tuple[_RecordingVersion, Version, float]] = {}
        # group_dir -> (failed checks in a row, monotonic time of the next try).
        self._retry: dict[str, tuple[int, float]] = {}
        # Conditions already logged, so a poll does not repeat them every minute.
        self._said: set[tuple[str, str]] = set()
        self._clock = time.monotonic

    async def discover_work(self) -> None:
        """Scan local group dirs for trimmed videos and discover pending tags."""
        await self._discover_pending_tags()
        if self._discover_legacy_highlights:
            await self._discover_pending_highlights()

    async def _discover_pending_tags(self) -> None:
        """Queue clips for the pending tags of every recording that is ready."""
        if not os.path.isdir(self.storage_path):
            return

        for entry in os.scandir(self.storage_path):
            if not entry.is_dir():
                continue
            if not os.path.isfile(os.path.join(entry.path, "state.json")):
                continue
            try:
                await self._discover_group_tags(entry.path)
            except Exception:
                # One recording's bad data (or a tag the API hands back
                # malformed) must not stop the others being checked.
                logger.exception(
                    "CLIP_DISCOVERY: tag discovery failed for %s; other "
                    "recordings still run",
                    entry.name,
                )

    def _render_expected(self) -> bool:
        """This install renders a broadcast view after the trim."""
        return bool(self.config.post_trim_processing_active())

    def _say_once(self, kind: str, group_dir: str, message: str, *args) -> None:
        if (kind, group_dir) not in self._said:
            self._said.add((kind, group_dir))
            logger.info(message, *args)

    def _archive_hold(self, status: str | None) -> str | None:
        """Why a finished game's tags must not be cut now because of the
        archive step, or None when they may be.

        A clip is written into the game folder (``clips/``). The archive step
        copies that folder file by file and, for ``move`` / ``discard``,
        deletes exactly the files it accounted for and marks the group
        ``archived`` before the first delete. So:

        - ``keep`` (the default): nothing is archived; cut.
        - ``copy``: wait while ``complete`` (the copy is coming), cut once
          ``archived`` (the copy is done and the local files stay).
        - ``move`` / ``discard``: never cut. The folder is about to be removed,
          or is part way through removal, and a clip written now would be
          left behind in it or cut from a file being deleted.
        """
        if status not in ("complete", "archived"):
            return None
        mode = self.config.archive.after_upload
        if mode in ("move", "discard"):
            return (
                f"its files leave this drive ([ARCHIVE] after_upload = {mode}), "
                "so tagged moments still pending are not cut"
            )
        if mode == "copy" and status == "complete":
            return (
                "waiting for its archive copy; tagged moments are cut once it "
                "is archived"
            )
        return None

    @staticmethod
    def _state_mtime(group_dir: str) -> float:
        try:
            return os.path.getmtime(os.path.join(group_dir, "state.json"))
        except OSError:
            return 0.0

    def _work_version(self) -> Version:
        return self.changes.version(WORK) if self.changes is not None else None

    def _check_due(self, group_dir: str, recording_version: _RecordingVersion) -> bool:
        """This group's tags should be asked for now: never checked, changed
        since the last check, the work counter moved since (or, with no
        counter, ``settled_recheck_seconds`` passed), and not waiting out a
        failed check's retry."""
        now = self._clock()
        retry = self._retry.get(group_dir)
        if retry is not None and now < retry[1]:
            return False
        last = self._checked.get(group_dir)
        if last is None or last[0] != recording_version:
            return True
        if self.changes is not None:
            return last[1] != self._work_version()
        return now - last[2] >= self.settled_recheck_seconds

    def _check_failed(self, group_dir: str) -> None:
        failures = self._retry.get(group_dir, (0, 0.0))[0] + 1
        wait = backoff_seconds(self.retry_seconds, failures, self.retry_max_seconds)
        self._retry[group_dir] = (failures, self._clock() + wait)
        self._checked.pop(group_dir, None)

    async def _discover_group_tags(self, group_dir: str) -> None:
        group_name = os.path.basename(group_dir)
        state_data = DirectoryState(group_dir)._load_state()
        status = state_data.get("status")

        if status in _AWAITING_RENDER_STATUSES:
            if self._render_expected():
                self._say_once(
                    "render",
                    group_dir,
                    "CLIP_DISCOVERY: %s is waiting for its broadcast render; "
                    "tagged moments are cut when it finishes",
                    group_name,
                )
                return
        elif status not in _SETTLED_STATUSES:
            return
        self._said.discard(("render", group_dir))

        hold = self._archive_hold(status)
        if hold is not None:
            self._say_once(
                "archive",
                group_dir,
                "CLIP_DISCOVERY: %s is %s; %s",
                group_name,
                status,
                hold,
            )
            return
        self._said.discard(("archive", group_dir))

        # The trimmed full-field video, at the exact path the match info names
        # (read only: nothing is created in a group that may be archived).
        trimmed_path = trimmed_raw_for(group_dir)
        if trimmed_path is None:
            if status != "archived":  # archived: its files moved off this disk
                self._say_once(
                    "no-video",
                    group_dir,
                    "CLIP_DISCOVERY: %s is %s but has no trimmed video; its "
                    "tagged moments cannot be cut",
                    group_name,
                    status,
                )
            return

        clip_source = ready_broadcast_for(trimmed_path, group_dir)
        recording_version = (
            self._state_mtime(group_dir),
            clip_source,
            source_version(clip_source),
        )
        if not self._check_due(group_dir, recording_version):
            return
        # Taken before asking: a tag that arrives during the check moves the
        # counter past this, and is asked for next time.
        work_version = self._work_version()
        errors = self.api_client.error_count

        # Look up the game session via API
        game_session = await self.api_client.get_game_session_by_dir(group_name)
        pending_tags = (
            await self.api_client.get_pending_tags(game_session["id"])
            if game_session
            else []
        )
        if self.api_client.error_count != errors:
            # The answer was an error, not "no tags": ask again after a wait.
            self._check_failed(group_dir)
            return
        all_settled = True
        if game_session and pending_tags:
            errors = self.api_client.error_count
            all_settled = await self._process_pending_tags(
                game_session["id"],
                pending_tags,
                group_dir,
                state_data,
                recording_version,
            )
            if self.api_client.error_count != errors:
                # A clip record or offset could not be saved (the API is down,
                # 503 ...): the counter won't move for that, so ask again after
                # a wait doubling up to retry_max_seconds, not every poll.
                self._check_failed(group_dir)
                return
        # Retry a handoff left unfinished here (local) on the next poll.
        # Otherwise wait for the recording or the work counter to change.
        self._retry.pop(group_dir, None)
        if all_settled:
            self._checked[group_dir] = (
                recording_version,
                work_version,
                self._clock(),
            )
        else:
            self._checked.pop(group_dir, None)

    async def _process_pending_tags(
        self,
        gs_id: str,
        pending_tags: list[dict],
        group_dir: str,
        state_data: dict,
        recording_version: _RecordingVersion,
    ) -> bool:
        """Cut every pending tag that can be placed. False when one was left
        for a retry."""
        group_name = os.path.basename(group_dir)
        todo = [
            tag
            for tag in pending_tags
            if (tag.get("render_leases") or tag["id"] not in self._placed)
            and self._unplaceable.get(tag["id"]) != recording_version
        ]
        if not todo:
            return True

        logger.info(
            "CLIP_DISCOVERY: Found %d pending tags for %s", len(todo), group_name
        )

        # Load recording files from directory state
        recording_files = self._get_recording_files(state_data)
        if not recording_files:
            logger.warning("CLIP_DISCOVERY: No recording files in %s", group_name)
            return True

        # Match info for the trim offset. Read only: get_or_create would write
        # a blank match_info.ini into a group whose files are being archived.
        match_info = MatchInfo.from_file(os.path.join(group_dir, "match_info.ini"))
        start_time_offset = match_info.get_start_offset() if match_info else ""
        camera_tz = self.config.app.timezone

        # Clips come from the broadcast (ball-following) view once it has
        # finished rendering from this trim (decided 2026-11-26,
        # training/docs/DECISIONS.md), else from the trimmed full-field
        # video. Same timeline either way. Never combined.mp4 (untrimmed).
        _, clip_source, source_stamp = recording_version
        timing = await get_video_stream_timing(clip_source)
        if source_stamp is None or timing is None:
            return False
        clip_camera_spans = camera_spans(clip_source, recording_files)
        clip_spans = playback_spans(clip_camera_spans, camera_tz)
        combined_path = find_combined_video(group_dir) if clip_spans else None
        combined_spans_by_file: dict[str, list[PlaybackSpan]] = {}
        if combined_path:
            combined_camera_spans = camera_spans(combined_path, recording_files)
            for camera_span, span in zip(
                combined_camera_spans,
                playback_spans(combined_camera_spans, camera_tz),
                strict=False,
            ):
                combined_spans_by_file.setdefault(camera_span["file_name"], []).append(
                    span
                )

        origin, duration = timing
        if source_version(clip_source) != source_stamp:
            return False
        timeline = _ClipTimeline(
            recording_files,
            camera_tz,
            start_time_offset,
            origin,
            duration,
            clip_camera_spans,
            clip_spans,
            combined_spans_by_file,
            source_stamp,
        )

        all_settled = True
        for tag in todo:
            settled = await self._process_tag(
                tag,
                gs_id,
                group_dir,
                clip_source,
                recording_version,
                timeline,
            )
            all_settled = all_settled and settled
        return all_settled

    async def _process_tag(
        self,
        tag: dict,
        gs_id: str,
        group_dir: str,
        clip_source: str,
        recording_version: _RecordingVersion,
        timeline: _ClipTimeline,
    ) -> bool:
        """Compute offsets for a single tag, create a clip record, and queue
        extraction. False when the tag should be tried again on the next poll."""
        tag_id = tag["id"]
        if tag_id in self._processing:
            logger.debug(
                "CLIP_DISCOVERY: tag %s already in-flight, skipping duplicate cycle",
                tag_id,
            )
            return True
        self._processing.add(tag_id)
        try:
            return await self._process_tag_inner(
                tag,
                gs_id,
                group_dir,
                clip_source,
                recording_version,
                timeline,
            )
        finally:
            self._processing.discard(tag_id)

    async def _process_tag_inner(
        self,
        tag: dict,
        gs_id: str,
        group_dir: str,
        clip_source: str,
        recording_version: _RecordingVersion,
        timeline: _ClipTimeline,
    ) -> bool:
        tag_id = tag["id"]
        # Older TTT versions lack the recording-clock timestamp.
        tagged_at_str = tag.get("recording_tagged_at", tag["tagged_at"])
        if not tagged_at_str:
            return False
        tagged_at = datetime.fromisoformat(tagged_at_str)
        if tagged_at.tzinfo is None:
            tagged_at = tagged_at.replace(tzinfo=UTC)

        offsets = timeline.offsets(tagged_at)
        if offsets is None:
            logger.warning(
                "CLIP_DISCOVERY: Tag %s cannot be placed in the available video", tag_id
            )
            self._unplaceable[tag_id] = recording_version
            return True

        combined_offset, trimmed_offset, center = offsets

        retry_safe = tag.get("retry_safe_clip", False)
        render_leases = tag.get("render_leases", False)
        if not retry_safe:
            # Older servers may create a fresh clip every time they get a POST.
            updated = await self.api_client.update_tag_offset(
                tag_id, combined_offset, trimmed_offset
            )
            if updated is None:
                return False
            self._placed.add(tag_id)

        clip_start, clip_end = compute_clip_boundaries(
            center, buffer_seconds=15.0, video_duration=timeline.video_duration
        )

        clip = await self.api_client.create_clip(
            moment_tag_id=tag_id,
            game_session_id=gs_id,
            clip_start=clip_start,
            clip_end=clip_end,
            clip_duration=clip_end - clip_start,
        )
        if not clip:
            if not retry_safe:
                logger.error(
                    "CLIP_DISCOVERY: Offset saved for tag %s but the legacy server "
                    "could not create its clip record",
                    tag_id,
                )
            return not retry_safe

        if clip.get("status") not in {"ready", "failed"}:
            stored_start = clip.get("clip_start_offset")
            stored_end = clip.get("clip_end_offset")
            if (
                not render_leases
                and stored_start is not None
                and stored_end is not None
            ):
                if (
                    retry_safe
                    and not 0
                    <= stored_start
                    <= center
                    < stored_end
                    <= timeline.video_duration + 1e-6
                ):
                    logger.warning(
                        "CLIP_DISCOVERY: Saved clip bounds no longer contain tag %s "
                        "within the current recording",
                        tag_id,
                    )
                    return False
                clip_start, clip_end = stored_start, stored_end

            clips_dir = os.path.join(group_dir, "clips")
            clip_filename = f"clip_{tag_id[:8]}_{clip_start:.0f}s.mp4"
            task = ClipExtractionTask(
                tag_id=tag_id,
                clip_id=clip["id"],
                game_session_id=gs_id,
                group_dir=group_dir,
                trimmed_video_path=clip_source,
                clip_start=clip_start,
                clip_end=clip_end,
                clip_output_path=os.path.join(clips_dir, clip_filename),
                source_stamp=timeline.source_stamp if render_leases else None,
                render_plan={
                    "attempt_id": str(uuid4()),
                    "combined_offset": combined_offset,
                    "playback_offset": trimmed_offset,
                    "center": center,
                    "start": clip_start,
                    "end": clip_end,
                    "duration": timeline.video_duration,
                }
                if render_leases
                else None,
                privacy_status=requested_privacy(tag),
            )
            saved = await self.clip_processor.add_work(task, confirm_saved=retry_safe)
            if retry_safe and not saved:
                return False

        if retry_safe and not render_leases:
            updated = await self.api_client.update_tag_offset(
                tag_id, combined_offset, trimmed_offset
            )
            if updated is None:
                return False
            self._placed.add(tag_id)
        return True

    async def _discover_pending_highlights(self) -> None:
        """Find pending highlight reels whose clips are all ready locally."""
        highlights = await self.api_client.get_pending_highlights()

        for hl in highlights:
            hl_id = hl["id"]
            clips = await self.api_client.get_highlight_clips(hl_id)
            if not clips:
                continue

            # Check all clips have local file_path and exist on disk
            clip_paths = []
            all_ready = True
            for c in clips:
                path = c.get("file_path")
                if not path or not os.path.isfile(path):
                    all_ready = False
                    break
                clip_paths.append(path)

            if not all_ready:
                continue

            # Determine output directory
            if clips and clips[0].get("game_session_id"):
                # Try to find the group dir from the first clip
                first_clip_dir = os.path.dirname(clips[0]["file_path"])
                output_dir = os.path.join(os.path.dirname(first_clip_dir), "highlights")
            else:
                output_dir = os.path.join(self.storage_path, "highlights")

            task = HighlightCompilationTask(
                highlight_id=hl_id,
                title=hl.get("title", "Highlight"),
                player_name=hl.get("player_name", ""),
                clip_local_paths=tuple(clip_paths),
                output_dir=output_dir,
            )
            await self.clip_processor.add_work(task)
            await self.api_client.update_highlight(hl_id, status="generating")
            logger.info(
                "CLIP_DISCOVERY: Queued highlight compilation %s (%d clips)",
                hl_id[:8],
                len(clip_paths),
            )

    def _get_recording_files(self, state_data: dict) -> list[RecordingFile]:
        """Extract RecordingFile objects from directory state data."""
        files_data = state_data.get("files", {})
        result = []
        for _path, file_data in files_data.items():
            try:
                rec = RecordingFile.from_dict(file_data)
                result.append(rec)
            except Exception as e:
                logger.debug("Could not parse recording file: %s", e)
        return result
