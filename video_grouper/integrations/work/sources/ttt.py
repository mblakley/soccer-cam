"""Team Tech Tools work source.

Maps each verb x kind onto the TTT client (the one shared session):

================  ======================  =====================  =================  ==============================
verb              clip                    highlight_reel         process_recording  reprocess
================  ======================  =====================  =================  ==============================
pending           get_pending_clip_       get_pending_           get_pending_jobs   get_reprocess_queue (pending +
                  requests                highlights(camera_id)                     this user's claimed / running)
claim             start_clip_request      claim_highlight        claim_job          claim_reprocess_request
                  (resume in_progress,   (None on 409)
                  skip closed requests)
details           --                      get_highlight_game_    --                 get_camera_recording
                                          clips / _moment_clips                     (payload recording_id)
                                          (by payload source)
latest            --                      get_highlight          --                 --
progress          --                      update_highlight_      update_job_        update_reprocess_status
                                          progress               progress           (running, step)
blocked           --                      report_blocker         --                 --
complete          fulfill_clip_request    complete_highlight     complete_job       update_reprocess_status
                                                                                    (completed)
fail              --                      fail_highlight         fail_job           update_reprocess_status
                                          (error[:500])                             (failed, error)
cancelled         --                      --                     --                 update_reprocess_status
                                                                                    (cancelled)
================  ======================  =====================  =================  ==============================

"--" raises ``NotImplementedError``: TTT has no such call, and no processor
makes it. Client errors propagate unchanged (each processor keeps its own
policy); ``pending`` alone isolates kinds and returns nothing while signed out.
``camera_id`` comes from the shared :class:`TTTCameraIds` (the ids TTT gave
this install's cameras at self-registration, else ``[TTT] camera_id``):

- pending reels: one ``get_pending_highlights`` per camera id, de-duplicated
  by reel id; unfiltered when this install has no camera id at all.
- claim / report_blocker: the TTT camera that recorded the reel's clips when
  ``details`` saw one of ours among them; otherwise the install's only camera
  id, else ``[TTT] camera_id`` (with several registered cameras and no
  configured id the camera isn't knowable there, and none is sent).

Listing and claiming reels also send this install's own id
(``utils.machine_id``), as registering recordings does: the install that
downloaded a recording holds its footage, and the server hands that install
the reels cut from it. Servers that don't know the parameter ignore it.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Collection
from typing import Any

from video_grouper.api_integrations.ttt_api import TTTApiError
from video_grouper.integrations.registry import provides

from ..base import (
    CLIP,
    HIGHLIGHT_REEL,
    KINDS,
    PROCESS_RECORDING,
    REPROCESS,
    IWorkSource,
    WorkItem,
)

logger = logging.getLogger(__name__)

_UNSET = object()


@provides(IWorkSource)
class TTTWorkSource(IWorkSource):
    name = "ttt"
    priority = 10

    def __init__(
        self,
        client: Any,
        ttt_config: Any = None,
        cameras: Any = None,
        storage_path: str | None = None,
        machine_id: Any = _UNSET,
    ):
        self._client = client
        self._ttt_config = ttt_config
        self._storage_path = storage_path
        # This install's id (looked up once): sent when listing and claiming
        # reels, so TTT hands this install only reels whose footage it holds.
        self._machine_id = machine_id
        if cameras is None:
            from video_grouper.integrations.ttt_cameras import TTTCameraIds

            cameras = TTTCameraIds(None, getattr(ttt_config, "camera_id", "") or None)
        # camera name -> TTT camera id, shared with the device link
        self._cameras = cameras
        # reel id -> our TTT camera that recorded its clips (seen by details)
        self._reel_camera: dict[str, str] = {}
        # reel id -> the claim this install renders it under (TTT's claim_id): sent with every
        # report, so TTT refuses a late report from a claim that ended.
        self._reel_claim: dict[str, str] = {}

    @classmethod
    def from_context(cls, context) -> TTTWorkSource | None:
        if not context.ttt_enabled():
            return None
        return cls(
            context.ttt_client(),
            context.config.ttt,
            cameras=context.ttt_cameras(),
            storage_path=context.storage_path,
        )

    # -- helpers -------------------------------------------------------------

    def _machine(self) -> str | None:
        if self._machine_id is _UNSET:
            from video_grouper.utils.machine_id import machine_id_or_none

            self._machine_id = machine_id_or_none(self._storage_path)
        return self._machine_id

    def _camera_ids(self) -> list[str]:
        """Every TTT camera id this install has, sorted, without repeats."""
        return sorted({v for v in self._cameras.all_ids().values() if v})

    def _camera_for(self, item: WorkItem) -> str | None:
        """This install's TTT camera for ``item`` (see the module docstring)."""
        return self._reel_camera.get(item.id) or self._cameras.id_for(None)

    async def _signed_in(self) -> bool:
        """The shared session is usable (refreshed when expired), checked off
        the event loop because a refresh is a network call."""
        try:
            return bool(await asyncio.to_thread(self._client.ensure_signed_in))
        except Exception:
            return False

    def _pending_reels(self) -> list[dict[str, Any]]:
        camera_ids = self._camera_ids()
        machine_id = self._machine()
        # include_claimed: this install's own unfinished renders come back too
        # (status generating), so a restart resumes them; TTT gives them back on
        # claim.
        if not camera_ids:
            return (
                self._client.get_pending_highlights(
                    None, machine_id, include_claimed=True
                )
                or []
            )
        rows: list[dict[str, Any]] = []
        seen: set[Any] = set()
        for camera_id in camera_ids:
            for row in (
                self._client.get_pending_highlights(
                    camera_id, machine_id, include_claimed=True
                )
                or []
            ):
                if row.get("id") in seen:
                    continue
                seen.add(row.get("id"))
                rows.append(row)
        return rows

    def _remember_reel_camera(self, item: WorkItem, clips: list[Any]) -> None:
        """Note which of our cameras recorded the reel's clips (the first clip
        whose ``camera_id`` is one of ours), for claim and report_blocker."""
        ours = set(self._camera_ids())
        for clip in clips:
            camera_id = clip.get("camera_id") if isinstance(clip, dict) else None
            if camera_id and camera_id in ours:
                self._reel_camera[item.id] = camera_id
                return
        self._reel_camera.pop(item.id, None)

    @staticmethod
    def _unsupported(verb: str, item: WorkItem) -> NotImplementedError:
        return NotImplementedError(f"TTT has no '{verb}' for {item.kind} work")

    def _list(self, kind: str) -> tuple[Any, bool]:
        """``kind``'s rows, and whether they are all of them (False: a queue
        failed and its rows are missing, so the listing must be asked again)."""
        if kind == CLIP:
            # Two independent queues: one failing (an older TTT without the recorded
            # route, a timeout, a non-JSON reply) never drops the other's work.
            failures: list[Exception] = []
            try:
                legacy = list(self._client.get_pending_clip_requests() or [])
            except Exception as exc:
                logger.warning("TTT: clip request queue unavailable: %s", exc)
                failures.append(exc)
                legacy = []
            machine_id = self._machine()
            recorded: list[Any] = []
            if machine_id:
                try:
                    rows = self._client.get_recorded_clip_requests(machine_id)
                    if rows and not isinstance(rows, list):
                        raise TTTApiError("Unexpected recorded clip queue response")
                    recorded = list(rows or [])
                except TTTApiError as exc:
                    if exc.status_code != 404:
                        logger.warning("TTT: recorded clip queue unavailable: %s", exc)
                        failures.append(exc)
                except Exception as exc:
                    logger.warning("TTT: recorded clip queue unavailable: %s", exc)
                    failures.append(exc)
            if len(failures) == (2 if machine_id else 1):
                raise failures[0]  # every queue failed: the poller logs it as a failure
            # One queue failed: hand out the other's work, but say the listing
            # is incomplete, or the counter would be marked seen and the failed
            # queue's work missed until the next change.
            return [*legacy, *recorded], not failures
        if kind == HIGHLIGHT_REEL:
            return self._pending_reels(), True
        if kind == PROCESS_RECORDING:
            return self._client.get_pending_jobs(self._machine()), True
        return self._client.get_reprocess_queue(self._machine()), True

    def _reprocess_status(
        self,
        item: WorkItem,
        status: str,
        step: str | None = None,
        error: str | None = None,
        outcome: str | None = None,
    ) -> Awaitable[Any]:
        return asyncio.to_thread(
            self._client.update_reprocess_status,
            item.id,
            status,
            step,
            error,
            outcome=outcome,
            machine_id=self._machine(),
        )

    async def _reprocess_settle(
        self,
        item: WorkItem,
        status: str,
        error: str | None = None,
        outcome: str | None = None,
    ) -> None:
        """Report a final status. TTT moves a request claimed -> running ->
        completed | failed | cancelled, so a request still ``claimed`` (or
        listed as pending before this install claimed it) is moved to
        ``running`` first; a final status straight from ``claimed`` is refused.
        Re-sending a status TTT already holds is accepted, so a lost response
        is retried safely."""
        if item.status in ("pending", "claimed"):
            await self._reprocess_status(item, "running")
        await self._reprocess_status(item, status, None, error, outcome)

    # -- port ----------------------------------------------------------------

    async def pending(self, kinds: Collection[str] | None = None) -> list[WorkItem]:
        wanted = [k for k in KINDS if kinds is None or k in kinds]
        self.last_pending_complete = True
        if not wanted:
            return []
        if not await self._signed_in():
            self.last_pending_complete = False
            return []
        items: list[WorkItem] = []
        for kind in wanted:
            try:
                rows, complete = await asyncio.to_thread(self._list, kind)
            except Exception as exc:
                if kind == REPROCESS and getattr(exc, "status_code", None) == 403:
                    # "Not a camera-manager for any team": an answer, not a
                    # failure worth asking again about.
                    logger.debug("reprocess: queue poll refused (%s)", exc)
                    continue
                self.last_pending_complete = False
                if kind == REPROCESS:
                    logger.debug("reprocess: queue poll failed (%s)", exc)
                else:
                    logger.exception(
                        "TTT work: %s poll raised; other kinds unaffected", kind
                    )
                continue
            if not complete:
                self.last_pending_complete = False
            for row in rows or []:
                row_id = row.get("id")
                if not row_id:
                    continue
                # Only the reprocess queue lists in-flight rows; the others
                # list pending work only.
                status = (row.get("status") or "") if kind == REPROCESS else "pending"
                items.append(WorkItem(kind, str(row_id), row, status))
        return items

    async def claim(self, item: WorkItem) -> dict[str, Any] | None:
        if item.kind == CLIP:
            source = item.payload.get("recording_source")
            if source is not None:
                machine_id = self._machine()
                recording_id = (
                    source.get("recording_id") if isinstance(source, dict) else None
                )
                if not machine_id or not recording_id:
                    return None
                try:
                    result = await asyncio.to_thread(
                        self._client.claim_recorded_clip_request,
                        item.id,
                        machine_id,
                        recording_id,
                    )
                except TTTApiError as exc:
                    if exc.status_code in (404, 409):
                        return None
                    raise
                return result if isinstance(result, dict) else None
            try:
                result = await asyncio.to_thread(
                    self._client.start_clip_request, item.id
                )
            except TTTApiError as exc:
                if exc.status_code == 409:
                    # Another camera manager took this unassigned request first; the
                    # next poll no longer lists it.
                    logger.info(
                        "TTT: clip request %s was taken by another camera manager",
                        item.id,
                    )
                    return None
                if exc.status_code != 400:
                    raise
                # It's no longer pending. Decide from its status and camera manager
                # now, not from the wording of TTT's message.
                return await self._clip_claim_after_refused_start(item, exc)
            return result if isinstance(result, dict) else {}
        if item.kind == HIGHLIGHT_REEL:
            # None on 409: another camera-manager has it.
            claimed = await asyncio.to_thread(
                self._client.claim_highlight,
                item.id,
                self._camera_for(item),
                self._machine(),
            )
            self._reel_claim.pop(item.id, None)
            if claimed is None:
                return None
            if not (isinstance(claimed, dict) and claimed.get("claim_id")):
                # Every report names the claim it renders under; without one TTT can't tell
                # this run from a later claim's, so nothing is rendered or uploaded.
                raise RuntimeError(
                    f"TTT gave reel {item.id} no claim token; this install needs a newer"
                    " Team Tech Tools to render reels"
                )
            self._reel_claim[item.id] = str(claimed["claim_id"])
            return claimed
        if item.kind == PROCESS_RECORDING:
            # Sent with this install's id: a job is for one install. 409: it is
            # another install's (or another install took it); 404: it is gone.
            try:
                result = await asyncio.to_thread(
                    self._client.claim_job, item.id, self._machine()
                )
            except TTTApiError as exc:
                if exc.status_code in (404, 409):
                    return None
                raise
            return result if isinstance(result, dict) else {}
        if item.kind == REPROCESS:
            # Sent with this install's id: TTT lets only the install that
            # holds the recording's footage (or, for a recording that never
            # named its install, any install) claim it. 409: it isn't ours.
            try:
                result = await asyncio.to_thread(
                    self._client.claim_reprocess_request, item.id, self._machine()
                )
            except TTTApiError as exc:
                if exc.status_code in (404, 409):
                    return None
                raise
            return result if isinstance(result, dict) else {}
        raise self._unsupported("claim", item)

    async def _clip_claim_after_refused_start(
        self, item: WorkItem, refused: TTTApiError
    ) -> dict[str, Any] | None:
        """``claim``'s answer for a clip request TTT wouldn't start (HTTP 400)."""
        try:
            current = await asyncio.to_thread(self._client.get_clip_request, item.id)
        except TTTApiError as exc:
            if exc.status_code == 404:
                return None  # gone: nothing to do
            raise
        status = current.get("status") if isinstance(current, dict) else None
        if status in ("cancelled", "fulfilled"):
            return None
        if status == "in_progress":
            # Ours only if its camera manager is still this account: between the
            # refused start and this read it may have been handed to someone else.
            manager = current.get("camera_manager") or {}
            owner = manager.get("user_id") if isinstance(manager, dict) else None
            me = await asyncio.to_thread(self._client.current_user_id)
            if owner and me and str(owner) == str(me):
                return {}  # started by this install before (e.g. before a restart)
            if owner and me:
                logger.info(
                    "TTT: clip request %s is in progress for another camera manager",
                    item.id,
                )
                return None
        raise refused  # still pending (a race) or unknown: fail this try

    async def details(self, item: WorkItem) -> dict[str, Any]:
        if item.kind == HIGHLIGHT_REEL:
            if item.payload.get("source", "manual") == "moment_tagger":
                fetch = self._client.get_highlight_moment_clips
            else:
                fetch = self._client.get_highlight_game_clips
            clips = await asyncio.to_thread(fetch, item.id)
            self._remember_reel_camera(item, clips or [])
            return {"clips": clips or []}
        if item.kind == REPROCESS:
            recording = await asyncio.to_thread(
                self._client.get_camera_recording, item.payload["recording_id"]
            )
            return {"recording": recording or {}}
        raise self._unsupported("details", item)

    async def latest(self, item: WorkItem) -> dict[str, Any]:
        if item.kind == HIGHLIGHT_REEL:
            reel = await asyncio.to_thread(self._client.get_highlight, item.id)
            return reel or {}
        raise self._unsupported("latest", item)

    async def progress(
        self,
        item: WorkItem,
        step: str,
        pct: float | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        if item.kind == HIGHLIGHT_REEL:
            await asyncio.to_thread(
                self._client.update_highlight_progress,
                item.id,
                stage=step,
                percent=int(pct) if pct is not None else 0,
                machine_id=self._machine(),
                claim_id=self._reel_claim.get(item.id),
                upload_channel_id=(detail or {}).get("upload_channel_id"),
            )
            return
        if item.kind == PROCESS_RECORDING:
            progress: dict[str, Any] = {} if pct is None else {"percent": pct}
            progress.update(detail or {})
            await asyncio.to_thread(
                self._client.update_job_progress,
                item.id,
                step,
                progress,
                self._machine(),
            )
            return
        if item.kind == REPROCESS:
            await self._reprocess_status(item, "running", step)
            return
        raise self._unsupported("progress", item)

    async def blocked(
        self, item: WorkItem, reason: str, detail: dict[str, Any] | None = None
    ) -> None:
        if item.kind == CLIP and item.payload.get("recording_source") is not None:
            # A claimed exact-recording request this install can't cut after all: hand it
            # back for manual fulfilment (TTT drops its source machine, so it isn't listed
            # to any install again). A retryable failure (detail["retryable"]) keeps the
            # claim and only tells the requester why it isn't delivered yet.
            source = item.payload["recording_source"]
            machine_id = self._machine()
            recording_id = (
                source.get("recording_id") if isinstance(source, dict) else None
            )
            if not machine_id or not recording_id:
                return
            if (detail or {}).get("retryable"):
                logger.info("TTT: clip request %s not delivered: %s", item.id, reason)
                try:
                    await asyncio.to_thread(
                        self._client.report_recorded_clip_delivery_error,
                        item.id,
                        machine_id,
                        recording_id,
                        reason,
                    )
                except TTTApiError as exc:
                    # 409: no longer claimed (cancelled, fulfilled by hand): nothing to
                    # tell. A 404/405 (a TTT without the route yet, or not ours) raises,
                    # so the caller doesn't take it as reported and tries again later.
                    if exc.status_code != 409:
                        raise
                return
            logger.info("TTT: releasing clip request %s: %s", item.id, reason)
            try:
                await asyncio.to_thread(
                    self._client.release_recorded_clip_request,
                    item.id,
                    machine_id,
                    recording_id,
                    reason,
                )
            except TTTApiError as exc:
                # 404/409: no longer ours to release (cancelled, fulfilled, reassigned).
                if exc.status_code not in (404, 409):
                    raise
            return
        if item.kind == CLIP:
            # This attempt failed; the request keeps its status and is tried again on
            # the next poll. TTT shows the reason to the requester until it's delivered.
            logger.info("TTT: clip request %s not delivered: %s", item.id, reason)
            try:
                await asyncio.to_thread(
                    self._client.report_clip_delivery_error, item.id, reason
                )
            except TTTApiError as exc:
                # 404: an older TTT without the route, or the request is gone.
                # 409: fulfilled or cancelled meanwhile.
                if exc.status_code not in (404, 405, 409):
                    raise
            return
        if item.kind == HIGHLIGHT_REEL:
            await asyncio.to_thread(
                self._client.report_blocker, item.id, self._camera_for(item), reason
            )
            return
        raise self._unsupported("blocked", item)

    async def complete(self, item: WorkItem, result: dict[str, Any]) -> None:
        if item.kind == CLIP:
            source = item.payload.get("recording_source")
            if source is not None:
                machine_id = self._machine()
                recording_id = (
                    source.get("recording_id") if isinstance(source, dict) else None
                )
                if not machine_id or not recording_id:
                    raise TTTApiError(
                        "The clip request has no verified recording installation"
                    )
                await asyncio.to_thread(
                    self._client.fulfill_recorded_clip_request,
                    item.id,
                    machine_id,
                    recording_id,
                    result["url"],
                    result.get("notes"),
                )
                return
            await asyncio.to_thread(
                self._client.fulfill_clip_request,
                item.id,
                result["url"],
                result.get("notes"),
            )
            return
        if item.kind == HIGHLIGHT_REEL:
            self._reel_camera.pop(item.id, None)
            await asyncio.to_thread(
                self._client.complete_highlight,
                item.id,
                file_path=result["file_path"],
                youtube_video_id=result.get("youtube_video_id"),
                machine_id=self._machine(),
                claim_id=self._reel_claim.get(item.id),
            )
            self._reel_claim.pop(
                item.id, None
            )  # only once TTT has it: a fail may follow
            return
        if item.kind == PROCESS_RECORDING:
            await asyncio.to_thread(
                self._client.complete_job, item.id, result, self._machine()
            )
            return
        if item.kind == REPROCESS:
            outcome = (
                (result or {}).get("outcome") if isinstance(result, dict) else None
            )
            await self._reprocess_settle(item, "completed", outcome=outcome)
            return
        raise self._unsupported("complete", item)

    async def fail(self, item: WorkItem, error: str | None) -> None:
        if item.kind == HIGHLIGHT_REEL:
            # Capped at 500 characters, as the reel processor always sent it.
            self._reel_camera.pop(item.id, None)
            await asyncio.to_thread(
                self._client.fail_highlight,
                item.id,
                (error or "")[:500],
                self._machine(),
                self._reel_claim.get(item.id),
            )
            self._reel_claim.pop(item.id, None)
            return
        if item.kind == PROCESS_RECORDING:
            await asyncio.to_thread(
                self._client.fail_job, item.id, error or "", self._machine()
            )
            return
        if item.kind == REPROCESS:
            await self._reprocess_settle(item, "failed", error)
            return
        raise self._unsupported("fail", item)

    async def cancelled(self, item: WorkItem) -> None:
        if item.kind == REPROCESS:
            await self._reprocess_settle(item, "cancelled")
            return
        raise self._unsupported("cancelled", item)
