"""Single remote-work polling entrypoint.

Per the project's "one PollingProcessor for TTT" invariant: every kind of
remote work (clip requests, highlight reels, processing jobs, reprocess
requests) is queued onto a dedicated :class:`QueueProcessor`, and this class
is the ONE thing that asks the work source (:class:`IWorkSource`) for new
work and enqueues it: one ``pending()`` call for just the kinds a processor is
wired for, each item to its kind's processor.

It lists work only when there can be something new (the ticks in between are
local and free):

* at start-up, and whenever the device link's check-in reports that the work
  counter moved (:class:`RemoteChanges`, ``WORK``);
* after a listing that failed, after a wait (``VersionWatch``);
* while a reprocess request this install runs is in flight, every
  ``IN_FLIGHT_SECONDS``, to report its progress and pick up a cancel;
* while a highlight reel this install claimed has no result TTT took (its
  complete and fail reports both failed), every ``IN_FLIGHT_SECONDS``: the
  listing returns it (as this install's own render, or pending once its lease
  ran out) and it is reported or rendered again. Nothing on the other end moves
  the work counter for that, so only this install can tell;
* when work the last listing returned may be waiting for footage here and the
  local recordings changed (a game was trimmed or rendered, its video turned
  up): nothing on the other end moves then, so only this install can tell;
* when another account signed in: its counter is its own, and may happen to
  equal the last account's (``RemoteChanges`` starts a new generation, so it
  compares unequal); the last account's tracked requests are dropped then.

A reprocess request no longer listed (finished or deleted on the other end)
stops being tracked at the next complete listing.

It also owns:

* the shared cadence (no per-feature timers)
* per-kind exception isolation — one bad item or kind can't starve the
  others (the work source isolates kinds while listing, too)
* the reprocess-request lifecycle dance — cancel propagation and
  status reporting for in-flight rows, which aren't discrete enqueueable
  jobs
* the schedule refresh (``ScheduleService.refresh_due`` decides when), behind
  the ``ttt.enabled`` + ``ensure_signed_in`` gate on the TTT client

Announcing this install and its check-in are not here: they belong to the
device link (:class:`~video_grouper.task_processors.device_link_processor.DeviceLinkProcessor`).

The processors handle the heavyweight work (FFmpeg, uploads, etc.) and
do that inside :meth:`QueueProcessor.process_item`, gated by the shared
:class:`~video_grouper.pipeline.resources.ResourceManager`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..api_integrations.ttt_api import opted_out_team_ids
from ..integrations.device_link import WORK, RemoteChanges
from ..integrations.work import (
    CLIP,
    HIGHLIGHT_REEL,
    PROCESS_RECORDING,
    REPROCESS,
    IWorkSource,
    WorkItem,
)
from ..integrations.work.sources.null import NullWorkSource
from ..pipeline.stabilization_publication import PUBLICATION_DEADLINE_SECONDS
from ..utils.config import Config
from .base_polling_processor import PollingProcessor
from .recording_locator import ready_broadcast_for, trimmed_raw_for
from .tasks.clip.clip_request_task import ClipRequestTask
from .tasks.ttt.highlight_reel_task import HighlightReelTask
from .tasks.ttt.reprocess_request_task import ReprocessRequestTask
from .tasks.ttt.ttt_job_task import TTTJobTask

if TYPE_CHECKING:
    from video_grouper.api_integrations.ttt_api import TTTApiClient

    from .clip_request_processor import ClipRequestProcessor
    from .highlight_reel_processor import HighlightReelProcessor
    from .reprocess_request_processor import ReprocessRequestProcessor
    from .ttt_job_processor import TTTJobProcessor

logger = logging.getLogger(__name__)

# The task each kind of work is queued as (the queue files store these).
_TASKS = {
    CLIP: ClipRequestTask,
    HIGHLIGHT_REEL: HighlightReelTask,
    PROCESS_RECORDING: TTTJobTask,
    REPROCESS: ReprocessRequestTask,
}


def _item_team_id(item: WorkItem) -> str | None:
    """The work item's team, when its TTT row names one. A clip request's
    source (exact recordings) carries the team as well as the row. A reel row
    carries none: TTT holds those reels back itself."""
    payload = item.payload if isinstance(item.payload, dict) else {}
    team_id = payload.get("team_id")
    if isinstance(team_id, str) and team_id:
        return team_id
    source = payload.get("recording_source")
    if isinstance(source, dict):
        team_id = source.get("team_id")
        if isinstance(team_id, str) and team_id:
            return team_id
    return None


def _item_is_pending(item: WorkItem) -> bool:
    """Whether the item is new work the opt-out may gate. The reprocess source
    lists rows with their own status (an in-flight request this install
    claimed comes back to resume); the others are all listed as pending, and
    an in-progress clip request says so in its row."""
    if item.status != "pending":
        return False
    payload = item.payload if isinstance(item.payload, dict) else {}
    return payload.get("status", "pending") == "pending"


def _team_attributable_pending(items: list[WorkItem]) -> bool:
    """Whether the listing holds pending work a team's opt-out could gate."""
    return any(
        _item_is_pending(item) and _item_team_id(item) is not None for item in items
    )


class TTTPoller(PollingProcessor):
    """Polls the work source and enqueues work onto each kind's QueueProcessor."""

    def __init__(
        self,
        storage_path: str,
        config: Config,
        ttt_client: TTTApiClient | None = None,
        *,
        work: IWorkSource | None = None,
        clip_request_processor: ClipRequestProcessor | None = None,
        highlight_reel_processor: HighlightReelProcessor | None = None,
        ttt_job_processor: TTTJobProcessor | None = None,
        reprocess_request_processor: ReprocessRequestProcessor | None = None,
        schedule_service=None,
        changes: RemoteChanges | None = None,
        poll_interval: int = 10,
    ):
        super().__init__(storage_path, config, poll_interval)
        self.changes = changes if changes is not None else RemoteChanges()
        self._work_watch = self.changes.watch(WORK)
        self._clock = time.monotonic
        # time.monotonic() of the last listing (None: none yet).
        self._listed_at: float | None = None
        # The last listing returned work (that may be waiting for footage).
        self._listed_any = False
        # The local recordings (_local_footage) when last listed, and when
        # that was last looked at.
        self._footage: frozenset[tuple[str, str, str]] | None = None
        self._footage_checked_at: float | None = None
        # The RemoteChanges generation (account) the state below belongs to.
        self._generation = self.changes.generation
        # Teams that have opted out of remote processing, from the last
        # work listing's assignments lookup (set(): never gates).
        self._opt_outs: set[str] = set()
        # The schedule refresh's session gate and the work listings' opt-in
        # lookup both read the client.
        self.ttt_client = ttt_client
        self.work: IWorkSource = work or NullWorkSource()
        self.clip_request_processor = clip_request_processor
        self.highlight_reel_processor = highlight_reel_processor
        self.ttt_job_processor = ttt_job_processor
        self.reprocess_request_processor = reprocess_request_processor
        self.schedule_service = schedule_service
        # kind -> the processor that runs it, for the kinds that are wired.
        self._processors = {
            kind: proc
            for kind, proc in (
                (CLIP, clip_request_processor),
                (HIGHLIGHT_REEL, highlight_reel_processor),
                (PROCESS_RECORDING, ttt_job_processor),
                (REPROCESS, reprocess_request_processor),
            )
            if proc is not None
        }
        # Reprocess-request lifecycle tracking — request_id -> group_dir.
        self._reprocess_tracked: dict[str, Path] = {}
        # A published stabilized video waiting for TTT to show it, by
        # (request, attempt): when it was first seen without a recorded
        # publication time (wall clock), and when its upload step was last
        # re-sent (self._clock).
        self._ack_first_seen: dict[tuple[str, str], float] = {}
        self._ack_resent_at: dict[tuple[str, str], float] = {}
        self._ack_gave_up: set[tuple[str, str]] = set()
        self._wall_clock = time.time

        wired = [
            n
            for n, p in (
                ("clip_requests", clip_request_processor),
                ("highlight_reels", highlight_reel_processor),
                ("ttt_jobs", ttt_job_processor),
                ("reprocess_requests", reprocess_request_processor),
                ("schedule", schedule_service),
            )
            if p is not None
        ]
        logger.info("TTTPoller: %d feature(s) wired (%s)", len(wired), ", ".join(wired))

    def _unsettled_reels(self) -> set[str]:
        reels = self._processors.get(HIGHLIGHT_REEL)
        unsettled = getattr(reels, "unsettled_reels", None)
        found = unsettled() if callable(unsettled) else None
        return found if isinstance(found, set) else set()

    def has_work_in_flight(self) -> bool:
        """A reprocess request this install runs is in flight (local only)."""
        return bool(self._reprocess_tracked)

    # A reprocess request in flight is listed this often (progress, cancel).
    IN_FLIGHT_SECONDS = 60
    # The local recordings are looked at no more often than this.
    FOOTAGE_CHECK_SECONDS = 60
    # With reels wired, work is listed at least this often even when nothing says it changed.
    # A render that
    # stopped on another computer is moved on only when someone reads its reel (TTT lapses
    # leases lazily, with no scheduler), and that changes no counter until then.
    MAX_LISTING_AGE_SECONDS = 15 * 60
    # A requested stabilized video that went live is waited on this long for
    # the game's publication to be delivered and TTT's recording to show it;
    # then the request fails and the recording keeps what TTT shows.
    ACK_TIMEOUT_SECONDS = PUBLICATION_DEADLINE_SECONDS
    # The upload step's report is re-sent at most this many times per attempt
    # (TTT raises an alert for each one it takes), this far apart.
    ACK_MAX_RESENDS = 3
    ACK_RESEND_SECONDS = 15 * 60

    async def discover_work(self) -> None:
        """One tick: list the wired kinds if anything may be new, then the
        schedule refresh if due (TTT, gated). Exceptions are caught + logged
        per step and per item so one bad endpoint or item can't starve the
        others."""
        if await self._work_due():
            await self._safe_poll("work", self._poll_work)
        schedule = self.schedule_service
        if (
            schedule is not None
            # Off the event loop: it reads the session, whose lock a renewal
            # (a network call) may be holding.
            and await asyncio.to_thread(schedule.refresh_due)
            and await self._ttt_session_ready()
        ):
            await self._safe_poll("schedule", self._poll_schedule)

    def _check_account(self) -> None:
        """Drop the last account's local work state when another account
        signed in (or it signed out). The work watch needs nothing: the new
        generation's counter compares unequal to anything seen before
        (:class:`RemoteChanges`)."""
        generation = self.changes.generation
        if generation == self._generation:
            return
        self._generation = generation
        if self._reprocess_tracked or self._listed_any:
            logger.info("TTTPoller: the signed-in account changed")
        self._reprocess_tracked.clear()  # the other account's requests
        self._listed_any = False
        self._footage = None
        self._opt_outs = set()  # the other account's teams

    async def _work_due(self) -> bool:
        if not self._processors:
            return False
        self._check_account()
        if self._work_watch.due():
            return True
        now = self._clock()
        if (
            HIGHLIGHT_REEL in self._processors
            and self._listed_at is not None
            and now - self._listed_at >= self.MAX_LISTING_AGE_SECONDS
        ):
            return True
        if (
            (self._reprocess_tracked or self._unsettled_reels())
            and self._listed_at is not None
            and now - self._listed_at >= self.IN_FLIGHT_SECONDS
        ):
            return True
        if not self._listed_any:
            return False
        if (
            self._footage_checked_at is not None
            and now - self._footage_checked_at < self.FOOTAGE_CHECK_SECONDS
        ):
            return False
        self._footage_checked_at = now
        footage = await asyncio.to_thread(self._local_footage)
        return footage != self._footage

    def _local_footage(self) -> frozenset[tuple[str, str, str]]:
        """(recording directory, status, the game video work is cut from) of
        every local recording: a video restored or rendered into a recording
        whose status stays the same still counts as a change."""
        out: set[tuple[str, str, str]] = set()
        try:
            entries = list(os.scandir(self.storage_path))
        except OSError:
            return frozenset()
        for entry in entries:
            if not entry.is_dir():
                continue
            try:
                with open(
                    os.path.join(entry.path, "state.json"), encoding="utf-8"
                ) as fh:
                    status = json.load(fh).get("status")
            except (OSError, ValueError, AttributeError):
                continue
            out.add((entry.name, str(status), self._game_video(entry.path)))
        return frozenset(out)

    @staticmethod
    def _game_video(recording_dir: str) -> str:
        """The video clips and reels are cut from (what the clip request and
        highlight reel processors look for), or "" when there is none."""
        try:
            raw = trimmed_raw_for(recording_dir)
            return ready_broadcast_for(raw, recording_dir) if raw else ""
        except Exception:
            return ""

    async def _ttt_session_ready(self) -> bool:
        """The TTT gate for the schedule refresh (an expired access token is
        refreshed first, off the event loop)."""
        ttt_cfg = getattr(self.config, "ttt", None)
        if ttt_cfg is None or not getattr(ttt_cfg, "enabled", False):
            return False
        if self.ttt_client is None:
            return False
        try:
            signed_in = await asyncio.to_thread(self.ttt_client.ensure_signed_in)
        except Exception:
            signed_in = False
        if not signed_in:
            logger.debug("TTTPoller: TTT client not authenticated, skipping TTT calls")
            return False
        return True

    async def _safe_poll(self, name: str, fn) -> None:
        try:
            await fn()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "TTTPoller: %s poll raised; other features unaffected", name
            )

    # ------------------------------------------------------------------
    # Work: one pending() per tick, dispatched by kind
    # ------------------------------------------------------------------

    async def _poll_work(self) -> None:
        if not self._processors:
            return
        self._footage = await asyncio.to_thread(self._local_footage)
        self._footage_checked_at = self._clock()
        self._listed_at = self._clock()
        try:
            items = await self.work.pending(list(self._processors))
        except Exception:
            self._work_watch.failed()  # asked again after a wait, not every tick
            raise
        if self.work.last_pending_complete:
            self._work_watch.done()
            if REPROCESS in self._processors:
                # A request no longer listed was finished or deleted on the
                # other end: nothing left to report, and tracking it would
                # keep this install active and listing every minute.
                listed = {i.id for i in items if i.kind == REPROCESS}
                for req_id in list(self._reprocess_tracked):
                    if req_id not in listed:
                        logger.info(
                            "reprocess: %s is no longer listed; stopped tracking it",
                            req_id,
                        )
                        del self._reprocess_tracked[req_id]
            forget = getattr(
                self._processors.get(HIGHLIGHT_REEL), "forget_unlisted", None
            )
            if callable(forget):
                forget({i.id for i in items if i.kind == HIGHLIGHT_REEL})
        else:
            self._work_watch.failed()
        self._listed_any = bool(items)
        self._opt_outs = await self._remote_opt_out_teams(items)
        for item in items:
            try:
                await self._dispatch(item)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "TTTPoller: %s %s raised; other work unaffected",
                    item.kind,
                    item.id,
                )

    async def _remote_opt_out_teams(self, items: list[WorkItem]) -> set[str]:
        """The teams that have opted out of remote processing, from the
        signed-in camera manager's assignments. Only asked when a listing
        holds pending, team-attributable work. Fail open: an unreachable TTT
        (or an older one whose assignments carry no flag) gates nothing, so a
        failed lookup never stalls the work."""
        if self.ttt_client is None or not _team_attributable_pending(items):
            return set()
        try:
            assignments = await asyncio.to_thread(self.ttt_client.get_team_assignments)
        except Exception:
            logger.debug("TTTPoller: team assignments unavailable; gating nothing")
            return set()
        return opted_out_team_ids(assignments)

    async def _dispatch(self, item: WorkItem) -> None:
        processor = self._processors.get(item.kind)
        if processor is None:
            return
        if _item_is_pending(item) and _item_team_id(item) in self._opt_outs:
            # Remote processing is opt-in per team: TTT holds an opted-out
            # team's pending work back when listing; this is the backstop for
            # a listing taken before the opt-out. Work already in flight (an
            # in-progress clip request, a reprocess this install claimed) is
            # never gated: it is finished, then the row stops being listed.
            logger.info(
                "TTTPoller: %s work %s held: team has not opted in to remote processing",
                item.kind,
                item.id,
            )
            return
        if (
            item.kind == REPROCESS
            and item.status != "pending"
            # Handled in one go: still in flight means that this didn't finish.
            and not (
                item.status in ("claimed", "running")
                and item.payload.get("kind") == "field_setup"
            )
        ):
            if item.status in ("claimed", "running"):
                if item.payload.get("kind") == "restart":
                    await self._restart_in_flight(item, processor)
                    return
                # In-flight rows: handle cancel propagation + progress
                # reporting inline. Light I/O, no queue needed.
                await self._propagate_cancel_if_set(item)
                await self._report_progress_if_changed(item)
            return
        await processor.add_work(
            _TASKS[item.kind](ttt_id=item.id, payload=item.payload)
        )

    async def _poll_schedule(self) -> None:
        if self.schedule_service is None:
            return
        await asyncio.to_thread(self.schedule_service.refresh)

    # ------------------------------------------------------------------
    # Reprocess: inline cancel + progress reporting for in-flight rows
    # ------------------------------------------------------------------

    async def _propagate_cancel_if_set(self, item: WorkItem) -> None:
        if not item.payload.get("cancel_requested"):
            return
        req_id = item.id
        group_dir = self._reprocess_tracked.get(req_id)
        if group_dir is None:
            group_dir = await self._resolve_reprocess_group_dir(item)
            if group_dir is None:
                return
            self._reprocess_tracked[req_id] = group_dir
        from video_grouper.pipeline.reprocess import write_cancel_request

        write_cancel_request(group_dir)
        logger.info("reprocess: propagated cancel for %s to %s", req_id, group_dir)

    async def _report_progress_if_changed(self, item: WorkItem) -> None:
        req_id = item.id
        group_dir = self._reprocess_tracked.get(req_id)
        if group_dir is None:
            group_dir = await self._resolve_reprocess_group_dir(item)
            if group_dir is None:
                return
            self._reprocess_tracked[req_id] = group_dir

        local = self._read_local_status(group_dir)
        new_status, current_step, error = self._map_local_to_ttt(local)
        try:
            from video_grouper.pipeline.reprocess import read_reprocess_request
            from video_grouper.pipeline.stabilization_publication import (
                read_publication,
            )

            outcome = None
            publication = read_publication(group_dir)
            request = read_reprocess_request(group_dir)
            matches = publication and publication["request_id"] == req_id
            if matches and publication:
                phase = publication["status"]
                if phase == "published":
                    settled = await self._publication_settled(
                        item, group_dir, publication
                    )
                    if settled is None:
                        return
                    new_status = settled["status"]
                    outcome = settled.get("outcome")
                    error = settled.get("error")
                elif phase == "local":
                    new_status = "completed"
                elif phase == "blocked":
                    # Keep the previous playback when the candidate cannot play.
                    new_status, outcome = "completed", "upload_blocked"
                elif phase == "rendered" and new_status == "completed":
                    new_status, current_step = "running", "upload"
            elif request and request.request_id == req_id and new_status == "completed":
                # A group status alone cannot settle a request-owned render.
                return

            if new_status is None or new_status == item.status:
                return
            if new_status == "running":
                await self.work.progress(item, current_step or "")
            elif new_status == "completed":
                await self.work.complete(item, {"outcome": outcome} if outcome else {})
            elif new_status == "cancelled":
                await self.work.cancelled(item)
            else:
                await self.work.fail(item, error)
        except Exception as exc:
            logger.warning(
                "reprocess: failed to report %s -> %s (%s)", req_id, new_status, exc
            )
            return
        if new_status in ("completed", "cancelled", "failed"):
            self._reprocess_tracked.pop(req_id, None)

    async def _restart_in_flight(self, item: WorkItem, processor) -> None:
        """A restart this install claimed. Not applied yet (the service stopped,
        or the claim's response was lost, between claim and apply): hand it to
        the processor, which applies it once. Applied: report how far the
        re-run has got, from the receipt, until TTT holds its final status.
        """
        from video_grouper.pipeline.reprocess import (
            is_pipeline_running,
            restart_progress,
            restart_receipt,
            write_cancel_request,
            write_restart_receipt,
        )

        req_id = item.id
        group_dir = self._reprocess_tracked.get(req_id)
        if group_dir is not None and not group_dir.is_dir():
            self._reprocess_tracked.pop(req_id, None)  # removed: look again
            group_dir = None
        if group_dir is None:
            group_dir = await self._resolve_reprocess_group_dir(item)
            if group_dir is None:
                # Ours but the folder is gone: the processor says so to TTT.
                await processor.add_work(
                    _TASKS[item.kind](ttt_id=item.id, payload=item.payload)
                )
                return
            self._reprocess_tracked[req_id] = group_dir

        receipt = restart_receipt(group_dir, req_id)
        if receipt is None or not receipt.get("applied"):
            await processor.add_work(
                _TASKS[item.kind](ttt_id=item.id, payload=item.payload)
            )
            return

        # A final verdict, once reached, is the one reported until TTT has it:
        # the folder may move on meanwhile (a retried download, say).
        progress = receipt.get("verdict")
        if progress is None:
            attempt = receipt.get("publication_attempt")
            progress = (
                await self._publication_progress(item, group_dir, str(attempt))
                if attempt
                else restart_progress(group_dir, receipt)
            )
        status = progress["status"]
        if status == "unknown":
            return  # state.json could not be read this time; look next poll
        if item.payload.get("cancel_requested") and status == "running":
            if is_pipeline_running(group_dir):
                # The runner stops at its next step boundary and reports
                # pipeline_cancelled, which settles the request.
                write_cancel_request(group_dir)
                logger.info("reprocess: propagated cancel for %s", req_id)
            else:
                # No runner step to stop (waiting for the camera, the upload):
                # the request ends here; the recording carries on as usual.
                status = "cancelled"
        if status != "running" and not receipt.get("verdict"):
            write_restart_receipt(
                group_dir, req_id, verdict={**progress, "status": status}
            )
        step = progress["step"]
        if status == "running" and (
            item.status == "running" and step == item.payload.get("current_step")
        ):
            return
        try:
            if status == "running":
                await self.work.progress(item, step or "")
            elif status == "completed":
                await self.work.complete(item, {"outcome": progress["outcome"]})
            elif status == "cancelled":
                await self.work.cancelled(item)
            else:
                await self.work.fail(item, progress["error"])
        except Exception as exc:
            # Retried at the next listing: TTT accepts a repeated status.
            logger.warning(
                "reprocess: failed to report %s -> %s (%s)", req_id, status, exc
            )
            return
        write_restart_receipt(group_dir, req_id, reported=status)
        if status in ("completed", "cancelled", "failed"):
            logger.info("reprocess: restart %s settled: %s", req_id, status)
            self._reprocess_tracked.pop(req_id, None)

    async def _publication_settled(
        self, item: WorkItem, group_dir: Path, publication: dict
    ) -> dict | None:
        """How a request whose stabilized video went live settles, or None
        while that is still waited on.

        ``uploaded`` only once the game's publication of the new video was
        delivered (not just saved for delivery) and TTT's recording shows it.
        The recording takes the id from the upload step's report; while it
        shows another video, that report is sent again, a few times at most.
        After ``ACK_TIMEOUT_SECONDS`` the request fails, and the recording keeps
        the video TTT shows.
        """
        from video_grouper.integrations.recordings.sources.ttt import (
            publication_pending,
        )

        video_id = publication.get("video_id")
        recording_id = item.payload.get("recording_id")
        key = (item.id, str(publication.get("attempt")))
        published_at = publication.get("published_at")
        now = self._wall_clock()
        if not isinstance(published_at, int | float):
            published_at = self._ack_first_seen.setdefault(key, now)
        expired = now - published_at >= self.ACK_TIMEOUT_SECONDS
        hours = self.ACK_TIMEOUT_SECONDS // 3600

        def give_up(why: str) -> dict:
            if key not in self._ack_gave_up:
                self._ack_gave_up.add(key)
                logger.warning("reprocess: %s: %s", item.id, why)
            return {
                "status": "failed",
                "error": f"{why} within {hours} hours of going live on YouTube; "
                "the recording keeps the video Team Tech Tools shows",
            }

        delivered = bool(publication.get("page_published")) and not (
            await asyncio.to_thread(publication_pending, self.storage_path, group_dir)
        )
        if not delivered or not video_id or not recording_id:
            if expired:
                return give_up(
                    f"The game's publication of the new video {video_id} was not "
                    "delivered"
                )
            return None
        try:
            remote = (await self.work.details(item)).get("recording") or {}
        except Exception as exc:  # noqa: BLE001 -- asked again next poll
            logger.warning("reprocess: could not read %s (%s)", item.id, exc)
            remote = None
        same_recording = remote is not None and str(remote.get("id")) == str(
            recording_id
        )
        if same_recording and remote and remote.get("youtube_video_id") == video_id:
            self._ack_first_seen.pop(key, None)
            self._ack_resent_at.pop(key, None)
            return {"status": "completed", "outcome": "uploaded"}
        if expired:
            return give_up(f"Team Tech Tools did not show the new video {video_id}")
        if same_recording:
            await self._resend_upload_step(
                item, group_dir, publication, key, str(recording_id), video_id
            )
        return None

    async def _resend_upload_step(
        self,
        item: WorkItem,
        group_dir: Path,
        publication: dict,
        key: tuple[str, str],
        recording_id: str,
        video_id: str,
    ) -> None:
        """Report the upload step with the new video again (bounded: TTT
        raises an alert for each report it takes)."""
        from video_grouper.pipeline.stabilization_publication import note_ack_resend

        if self.ttt_client is None:
            return
        if int(publication.get("ack_resends") or 0) >= self.ACK_MAX_RESENDS:
            return
        last = self._ack_resent_at.get(key)
        if last is not None and self._clock() - last < self.ACK_RESEND_SECONDS:
            return
        try:
            count = await asyncio.to_thread(note_ack_resend, group_dir, publication)
        except Exception as exc:  # noqa: BLE001 -- tried again next poll
            logger.warning(
                "reprocess: could not save a re-send for %s (%s)", item.id, exc
            )
            return
        if count is None or count > self.ACK_MAX_RESENDS:
            return
        self._ack_resent_at[key] = self._clock()
        logger.info(
            "reprocess: %s: TTT's recording does not show %s yet; reporting it "
            "again (%d of %d)",
            item.id,
            video_id,
            count,
            self.ACK_MAX_RESENDS,
        )
        client = self.ttt_client
        try:
            await asyncio.to_thread(
                lambda: client.update_recording_step(
                    recording_id,
                    step_id="upload",
                    step_type="upload",
                    label="YouTube Upload",
                    status="complete",
                    artifacts={
                        "youtube_url": f"https://youtu.be/{video_id}",
                        "youtube_video_id": video_id,
                    },
                )
            )
        except Exception as exc:  # noqa: BLE001 -- counted; the deadline bounds it
            logger.warning(
                "reprocess: could not report the new video for %s (%s)",
                item.id,
                exc,
            )

    async def _publication_progress(
        self, item: WorkItem, group_dir: Path, attempt: str
    ) -> dict:
        """A restart of the requested render's upload settles from its own
        upload attempt only, never from the group's status (which an earlier
        attempt or another request may have written)."""
        from video_grouper.pipeline.stabilization_publication import KEY
        from video_grouper.utils.atomic_json import read_json

        def out(st, step=None, error=None, outcome=None):
            return {"status": st, "step": step, "error": error, "outcome": outcome}

        try:
            state = read_json(str(group_dir / "state.json"))
        except Exception:  # noqa: BLE001 -- read it again next poll
            state = None
        if not isinstance(state, dict):
            return out("unknown")
        publication = state.get(KEY)
        if not isinstance(publication, dict) or publication.get("attempt") != attempt:
            return out(
                "failed",
                error="Another request replaced this upload attempt before it finished",
            )
        phase = publication.get("status")
        if phase == "published":
            settled = await self._publication_settled(item, group_dir, publication)
            if settled is None:
                return out("running", step="upload")
            return out(
                settled["status"],
                error=settled.get("error"),
                outcome=settled.get("outcome"),
            )
        if phase == "blocked":
            # The previously published video stays the recording's video.
            return out("completed", outcome="upload_blocked")
        return out("running", step="upload")

    async def _resolve_reprocess_group_dir(self, item: WorkItem) -> Path | None:
        try:
            recording = (await self.work.details(item)).get("recording") or {}
        except Exception:
            return None
        file_group = recording.get("file_group")
        if not file_group:
            return None
        candidate = Path(self.storage_path) / file_group
        return candidate if candidate.is_dir() else None

    @staticmethod
    def _read_local_status(group_dir: Path) -> dict[str, Any]:
        out: dict[str, Any] = {}
        state_path = group_dir / "state.json"
        if state_path.exists():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
                out["state_status"] = state.get("status")
                # A run refused before any step ran records its reason here.
                if state.get("pipeline_error"):
                    out["error"] = state["pipeline_error"]
            except (OSError, json.JSONDecodeError, AttributeError):
                pass
        pipe_path = group_dir / "pipeline_state.json"
        if pipe_path.exists():
            try:
                pipe = json.loads(pipe_path.read_text(encoding="utf-8"))
                running = next(
                    (s for s in pipe.get("steps", []) if s.get("status") == "running"),
                    None,
                )
                if running:
                    out["current_step"] = running.get("step_id")
                failed = next(
                    (s for s in pipe.get("steps", []) if s.get("status") == "failed"),
                    None,
                )
                if failed:
                    out["error"] = failed.get("error")
            except (OSError, json.JSONDecodeError):
                pass
        return out

    @staticmethod
    def _map_local_to_ttt(
        local: dict[str, Any],
    ) -> tuple[str | None, str | None, str | None]:
        ss = local.get("state_status")
        if ss == "pipeline_complete":
            return "completed", None, None
        if ss == "pipeline_cancelled":
            return "cancelled", None, None
        if ss == "pipeline_failed":
            return "failed", None, local.get("error")
        if local.get("current_step"):
            return "running", local["current_step"], None
        return None, None, None
