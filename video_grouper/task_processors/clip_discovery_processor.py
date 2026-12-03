"""
Polling processor that discovers pending moment tags and highlight reels,
computes video offsets, creates clip records, and queues extraction tasks.

Which recordings have their tags cut, and from which file, is decided by the
group's status (``_AWAITING_RENDER_STATUSES`` / ``_SETTLED_STATUSES`` below).
A tag is turned into a clip exactly once: it is "pending" until its video
offset has been written back, and the clip is created only after that write
succeeded.
"""

import logging
import os
import time
from datetime import datetime

from video_grouper.api_integrations.moment_api_client import MomentApiClient
from video_grouper.models import DirectoryState, MatchInfo
from video_grouper.task_processors.recording_locator import (
    ready_broadcast_for,
    trimmed_raw_for,
)
from video_grouper.utils.config import Config

from .base_polling_processor import PollingProcessor
from .services.timestamp_matcher import (
    compute_clip_boundaries,
    compute_combined_offset,
    compute_trimmed_offset,
)
from .tasks.clips.clip_extraction_task import ClipExtractionTask
from .tasks.clips.highlight_compilation_task import HighlightCompilationTask

logger = logging.getLogger(__name__)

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
    }
)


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
    """Discovers pending moment tags and queues clip extraction tasks."""

    # A finished game is asked about again (for tags that arrived late) at most
    # this often, and at once when its state changes. Every finished game stays
    # on disk by default, and each check is one or two API calls per game.
    settled_recheck_seconds: float = 15 * 60

    def __init__(
        self,
        storage_path: str,
        config: Config,
        api_client: MomentApiClient,
        clip_processor,  # forward ref to ClipProcessor
        poll_interval: int = 60,
    ):
        super().__init__(storage_path, config, poll_interval)
        self.api_client = api_client
        self.clip_processor = clip_processor
        # In-memory set of tag ids currently being processed. Discovery polls
        # can overlap (cycle 2 starts before cycle 1 finishes PATCHing all
        # offsets), so without this guard the same tag is processed twice and
        # we get duplicate moment_clips rows. Same pattern as
        # ClipRequestProcessor._processing.
        self._processing: set[str] = set()
        # Tags whose offset this process has written. The offset write is what
        # takes a tag off the pending list; should the list hand one back
        # anyway, it is not cut a second time.
        self._placed: set[str] = set()
        # Tags that cannot be placed on the trimmed video (outside the
        # recording, or before the trim start), with the state.json mtime they
        # were judged at. They stay pending upstream; they are looked at again
        # only when the group's state changes (a re-trim).
        self._unplaceable: dict[str, float] = {}
        # group_dir -> (state.json mtime, monotonic time) of its last tag check.
        self._checked: dict[str, tuple[float, float]] = {}
        # Conditions already logged, so a poll does not repeat them every minute.
        self._said: set[tuple[str, str]] = set()
        self._clock = time.monotonic

    async def discover_work(self) -> None:
        """Scan local group dirs for trimmed videos and discover pending tags."""
        await self._discover_pending_tags()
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

    def _check_due(self, group_dir: str, state_mtime: float) -> bool:
        """This group's tags should be asked for now: never checked, changed
        since the last check, or not checked for ``settled_recheck_seconds``."""
        last = self._checked.get(group_dir)
        if last is None or last[0] != state_mtime:
            return True
        return self._clock() - last[1] >= self.settled_recheck_seconds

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

        state_mtime = self._state_mtime(group_dir)
        if not self._check_due(group_dir, state_mtime):
            return

        # Look up the game session via API
        game_session = await self.api_client.get_game_session_by_dir(group_name)
        pending_tags = (
            await self.api_client.get_pending_tags(game_session["id"])
            if game_session
            else []
        )
        all_settled = True
        if game_session and pending_tags:
            all_settled = await self._process_pending_tags(
                game_session["id"],
                pending_tags,
                group_dir,
                state_data,
                trimmed_path,
                state_mtime,
            )
        # A tag left for a retry (its offset could not be saved) is retried on
        # the next poll; otherwise the group is not asked about again until it
        # changes or the recheck interval passes.
        if all_settled:
            self._checked[group_dir] = (state_mtime, self._clock())
        else:
            self._checked.pop(group_dir, None)

    async def _process_pending_tags(
        self,
        gs_id: str,
        pending_tags: list[dict],
        group_dir: str,
        state_data: dict,
        trimmed_path: str,
        state_mtime: float,
    ) -> bool:
        """Cut every pending tag that can be placed. False when one was left
        for a retry."""
        group_name = os.path.basename(group_dir)
        todo = [
            tag
            for tag in pending_tags
            if tag["id"] not in self._placed
            and self._unplaceable.get(tag["id"]) != state_mtime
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
        clip_source = ready_broadcast_for(trimmed_path, group_dir)

        all_settled = True
        for tag in todo:
            settled = await self._process_tag(
                tag,
                gs_id,
                group_dir,
                recording_files,
                camera_tz,
                start_time_offset,
                clip_source,
                state_mtime,
            )
            all_settled = all_settled and settled
        return all_settled

    async def _process_tag(
        self,
        tag: dict,
        gs_id: str,
        group_dir: str,
        recording_files,
        camera_tz: str,
        start_time_offset: str,
        clip_source: str,
        state_mtime: float,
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
                recording_files,
                camera_tz,
                start_time_offset,
                clip_source,
                state_mtime,
            )
        finally:
            self._processing.discard(tag_id)

    async def _process_tag_inner(
        self,
        tag: dict,
        gs_id: str,
        group_dir: str,
        recording_files,
        camera_tz: str,
        start_time_offset: str,
        clip_source: str,
        state_mtime: float,
    ) -> bool:
        tag_id = tag["id"]
        tagged_at_str = tag["tagged_at"]

        # Parse the tag's UTC timestamp
        tagged_at = datetime.fromisoformat(tagged_at_str)

        # Compute combined offset
        combined_offset = compute_combined_offset(tagged_at, recording_files, camera_tz)
        if combined_offset is None:
            logger.warning(
                "CLIP_DISCOVERY: Could not compute offset for tag %s", tag_id
            )
            self._unplaceable[tag_id] = state_mtime
            return True

        # Compute trimmed offset
        trimmed_offset = compute_trimmed_offset(combined_offset, start_time_offset)
        if trimmed_offset is None:
            logger.warning(
                "CLIP_DISCOVERY: Tag %s is before trim start, skipping", tag_id
            )
            self._unplaceable[tag_id] = state_mtime
            return True

        # Update tag with computed offsets. This write is what takes the tag
        # off the pending list, so without it no clip is created: the tag
        # would come back on the next poll and be cut a second time.
        updated = await self.api_client.update_tag_offset(
            tag_id, combined_offset, trimmed_offset
        )
        if updated is None:
            logger.warning(
                "CLIP_DISCOVERY: Could not save the offset for tag %s; no clip "
                "created, it will be retried on the next poll",
                tag_id,
            )
            return False
        self._placed.add(tag_id)

        # Compute clip boundaries
        clip_start, clip_end = compute_clip_boundaries(
            trimmed_offset, buffer_seconds=15.0
        )

        # Create clip record via API
        clip = await self.api_client.create_clip(
            moment_tag_id=tag_id,
            game_session_id=gs_id,
            clip_start=clip_start,
            clip_end=clip_end,
            clip_duration=clip_end - clip_start,
        )
        if not clip:
            # The tag's offset is saved, so it is no longer pending and will
            # not come back; say plainly that it has no clip.
            logger.error(
                "CLIP_DISCOVERY: Offset saved for tag %s but its clip record "
                "could not be created; this tag has no clip",
                tag_id,
            )
            return True

        # Build output path
        clips_dir = os.path.join(group_dir, "clips")
        clip_filename = f"clip_{tag_id[:8]}_{clip_start:.0f}s.mp4"
        clip_output = os.path.join(clips_dir, clip_filename)

        # Queue extraction task
        task = ClipExtractionTask(
            tag_id=tag_id,
            clip_id=clip["id"],
            game_session_id=gs_id,
            group_dir=group_dir,
            trimmed_video_path=clip_source,
            clip_start=clip_start,
            clip_end=clip_end,
            clip_output_path=clip_output,
            privacy_status=requested_privacy(tag),
        )
        await self.clip_processor.add_work(task)
        logger.info(
            "CLIP_DISCOVERY: Queued clip extraction for tag %s from %s",
            tag_id[:8],
            os.path.basename(clip_source),
        )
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

    def _get_recording_files(self, state_data: dict):
        """Extract RecordingFile objects from directory state data."""
        from video_grouper.models import RecordingFile

        files_data = state_data.get("files", {})
        result = []
        for _path, file_data in files_data.items():
            try:
                rec = RecordingFile.from_dict(file_data)
                result.append(rec)
            except Exception as e:
                logger.debug("Could not parse recording file: %s", e)
        return result
