"""ReprocessRequestProcessor — finds the recording's local group dir,
claims the reprocess request, writes the marker the local
pipeline_processor honors.

A request is for the install that holds the recording's footage. The folder
is looked up BEFORE claiming: an install that doesn't have it leaves the
request alone (it never fails it), so the owning install still gets it. A
restart keeps a receipt in the folder (``restart_request.json``) so it is
applied at most once per request, whatever happens to the service or the
network in between; the poller reports the re-run's progress from there.

Requests arrive from the work source (``IWorkSource``, kind ``reprocess``)
via the work poller; claim / details (the recording) / complete / fail go
back through it.

QueueProcessor pattern. The "claim + write marker" work runs as
``process_item`` (light enough that the ``ram_heavy`` acquire is
mostly insurance for uniformity). Cancel propagation + progress
reporting for in-flight requests stay in :class:`TTTPoller` because
they're per-poll lifecycle checks, not discrete jobs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path

from ..integrations.work import REPROCESS, IWorkSource, WorkItem
from ..integrations.work.sources.null import NullWorkSource
from ..pipeline.reprocess import (
    apply_restart,
    nudge_to_reprocess,
    restart_progress,
    restart_receipt,
    write_restart_receipt,
)
from ..utils.config import Config
from .base_queue_processor import QueueProcessor
from .queue_type import QueueType
from .tasks.ttt.reprocess_request_task import ReprocessRequestTask

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat()


class ReprocessRequestProcessor(QueueProcessor):
    """Claims a pending reprocess request and writes the local marker
    that the pipeline_processor re-entry mechanism picks up."""

    def __init__(
        self,
        storage_path: str,
        config: Config,
        work: IWorkSource | None = None,
        resource_manager=None,
        on_verify_phases=None,
    ):
        super().__init__(storage_path, config)
        self.work: IWorkSource = work or NullWorkSource()
        self.resource_manager = resource_manager
        # S3: async callback (group_dir -> None) that starts the NTFY phase
        # verify-loop. Wired to NtfyProcessor.request_phase_verify by the app;
        # None when NTFY isn't configured (a verify_phases request then fails
        # cleanly rather than silently).
        self.on_verify_phases = on_verify_phases
        # When each truncation request first found its game's decode lock busy.
        self._truncation_waits: dict[str, float] = {}
        # Truncation requests TTT asked to cancel while claimed (from the poller).
        self._truncation_cancels: set[str] = set()

    # How long a truncation request waits for a busy decode lock before it is
    # failed: as long as any waiter for that lock (decode_lock).
    @property
    def truncation_wait_limit(self) -> float:
        from video_grouper.inference.decode_lock import WAIT_LIMIT_SECONDS

        return WAIT_LIMIT_SECONDS

    @property
    def queue_type(self) -> QueueType:
        return QueueType.TTT_REPROCESS_REQUEST

    def get_item_key(self, item: ReprocessRequestTask) -> str:
        # Dedup on the request id so a re-poll of the same row
        # doesn't double-claim.
        return item.ttt_id

    async def process_item(self, item: ReprocessRequestTask) -> None:
        """Claim the request, find the local group dir, write the
        ``reprocess_request.json`` marker.

        Wrapped in the shared ``ram_heavy`` gate even though the work
        itself is light — the uniformity is the point. The pipeline
        re-run that this triggers later DOES contend on ``ram_heavy``,
        and serialising the claim against the gate avoids the very
        narrow window where two reprocess marker writes for the same
        recording could land back-to-back.
        """

        async def _do_work() -> None:
            ttt_id = item.ttt_id
            listed_status = str(item.payload.get("status") or "pending")
            listed = WorkItem(REPROCESS, ttt_id, item.payload, status=listed_status)

            # Find the footage before claiming. A recording another install
            # holds is that install's request: leave it alone (claiming and then
            # failing it here used to kill the owner's request).
            found, recording = await self._find_group_dir(listed)
            if found is None and recording is None:
                # Could not ask TTT about the recording: let the queue retry
                # rather than drop a request that may be ours.
                raise RuntimeError(f"reprocess: could not look up request {ttt_id}")
            mine = listed_status in ("claimed", "running")
            if found is None and not mine:
                logger.info(
                    "reprocess: %s is for a recording this install does not hold; "
                    "leaving it for the install that does",
                    ttt_id,
                )
                return

            try:
                claimed = await self.work.claim(listed)
            except Exception as exc:
                # Lost the race or the row is gone — quiet success.
                logger.debug("reprocess: claim %s failed (%s)", ttt_id, exc)
                return
            if claimed is None:
                logger.debug("reprocess: claim %s lost to another worker", ttt_id)
                return
            # From here on the request is the claimed row (a repeated claim by
            # this install returns it as it stands: claimed or running).
            claimed = {**item.payload, **claimed}
            request = WorkItem(
                REPROCESS,
                ttt_id,
                claimed,
                status=str(claimed.get("status") or "claimed"),
            )

            group_dir = found
            if group_dir is None:
                if not claimed.get("claimed_machine_id"):
                    # TTT does not record which install claimed it (claimed
                    # before installs named themselves): it may be another
                    # install's, so it isn't this one's to fail.
                    logger.info(
                        "reprocess: %s is in flight without a named install and "
                        "its footage is not here; leaving it",
                        ttt_id,
                    )
                    return
                await self._report_failure(
                    request,
                    "The recording's folder is no longer on the computer that "
                    "downloaded it.",
                )
                return

            # Dispatch by request kind. Existing (stabilization) rows carry no
            # "kind" -> default, so their behavior is unchanged. S4 adds
            # "phase_correction" (apply a human phase edit); S3 adds
            # "verify_phases" (kick off the NTFY verify-loop) via a separate
            # producer the app wires in.
            kind = claimed.get("kind") or "stabilization"
            if kind == "phase_correction":
                await self._handle_phase_correction(request, group_dir)
                return
            if kind == "verify_phases":
                await self._handle_verify_phases(request, group_dir)
                return
            if kind in ("truncated_start", "truncated_end"):
                await self._handle_truncated(request, group_dir, kind)
                return
            if kind == "restart":
                await self._handle_restart(request, group_dir, recording or {})
                return

            local_request = {
                "stabilization_strength": claimed["stabilization_strength"],
                "skip_detect": claimed["skip_detect"],
                "requested_at": claimed.get("created_at"),
                "requested_by": f"ttt:{claimed.get('requested_by', '')}",
            }
            (group_dir / "reprocess_request.json").write_text(
                json.dumps(local_request), encoding="utf-8"
            )
            nudge_to_reprocess(group_dir)
            logger.info(
                "reprocess: claimed %s -> %s (strength=%s, skip_detect=%s)",
                ttt_id,
                group_dir,
                claimed["stabilization_strength"],
                claimed["skip_detect"],
            )

        if self.resource_manager is not None:
            async with self.resource_manager.acquire(("ram_heavy",)):
                await _do_work()
        else:
            await _do_work()

    # ------------------------------------------------------------------
    # S4: phase-correction handler
    # ------------------------------------------------------------------

    _PHASE_KEYS = ("kickoff", "halftime", "second_half", "end")

    async def _handle_phase_correction(
        self, request: WorkItem, group_dir: Path
    ) -> None:
        """Apply a camera-manager phase edit: overwrite the local phases with the
        corrected (human) values and re-confirm them to TTT.

        The corrected boundaries ride in the request's ``phases`` as
        ``{kickoff/halftime/second_half/end: seconds}`` (trimmed-video time, any
        subset). Phases are display-only (decision 4), so nothing downstream
        consumes them yet — no re-trim/re-render is triggered here; that arrives
        with the first phase consumer.
        """
        raw = request.payload.get("phases") or {}
        times = {k: float(raw[k]) for k in self._PHASE_KEYS if raw.get(k) is not None}
        if not times:
            await self._report_failure(
                request, "phase_correction request carried no phase times"
            )
            return
        payload = {"source": "human", "ok": True, "times": times}

        try:
            from video_grouper.models import DirectoryState

            await asyncio.to_thread(
                DirectoryState(str(group_dir)).set_game_phases, payload
            )
        except Exception as exc:  # noqa: BLE001 — local persistence is best-effort
            logger.warning(
                "phase_correction: could not persist phases to state.json (%s)", exc
            )

        await self._repush_phases(group_dir, payload)

        try:
            await self.work.complete(request, {})
        except Exception as exc:  # noqa: BLE001
            logger.warning("phase_correction: could not report completion (%s)", exc)
        logger.info(
            "phase_correction: applied human phases %s to %s", times, group_dir.name
        )

    async def _handle_truncated(
        self, request: WorkItem, group_dir: Path, kind: str
    ) -> None:
        """Re-run the detector with the human-supplied truncation flag (from the T2
        "already started" / "ended early" control) and re-push corrected phases.

        ``truncated_start`` pins KO=0 and sets the trim to 0 (the game is already in
        progress at the file head); ``truncated_end`` pins END to the file end. HT/2H
        (and the un-truncated boundary) are re-detected, under every flag a person
        set before. This is the app-side path for confident-but-truncated games that
        never hit the NTFY game-start walk.

        Applied once per request. A receipt in the recording's folder is written
        before anything changes, and holds the phases to save once the re-run
        produced them; a request seen again (the service stopped, a report did not
        get through) re-applies those phases, without a second decode, and saves
        them only if the stored ones differ. The re-run takes the game's decode
        lock and keeps it until the phases are saved and pushed. While another
        decode of the game holds it, nothing is applied and the request stays
        claimed: the poller offers it to this handler again on each poll
        (``TttPoller._dispatch``), until it is applied, cancelled in TTT, or the
        lock has been busy for ``truncation_wait_limit`` seconds, when it is failed.
        Completed only when the phases were saved; otherwise failed with the
        reason. A cancel seen before the save stops it, phases unsaved.
        """
        from video_grouper.pipeline.reprocess import restart_receipt
        from video_grouper.task_processors.phase_game_start import try_hold

        receipt = restart_receipt(group_dir, request.id)
        if receipt is not None and receipt.get("applied"):
            await self._complete_truncated(request, group_dir, kind)
            return
        if self._cancel_seen(request):
            await self._cancel_truncated(request, kind)
            return

        combined = group_dir / "combined.mp4"
        if not combined.exists():
            await self._fail_truncated(
                request,
                "The recording's combined video is not on this computer, so its "
                "phases could not be re-run.",
            )
            return

        hold = try_hold(str(group_dir))
        if hold is None:
            first = self._truncation_waits.setdefault(request.id, time.monotonic())
            waited = time.monotonic() - first
            if waited >= self.truncation_wait_limit:
                # The wait is forgotten only once TTT has the failure: a failure
                # report that did not get through is sent again on the next poll.
                await self._fail_truncated(
                    request,
                    f"Another detection of this recording has been running for "
                    f"{waited / 60:.0f} minutes; ask again once it has finished.",
                )
                return
            logger.info(
                "truncated: another detection of %s is running; %s is applied on a "
                "later poll",
                group_dir.name,
                request.id,
            )
            return
        self._truncation_waits.pop(request.id, None)
        try:
            await self._apply_truncated(
                request, group_dir, kind, combined, receipt, hold
            )
        finally:
            # After the phases were saved and pushed (or not); a decode thread
            # still running keeps the lock until it ends.
            hold.release_at("caller")

    async def _apply_truncated(
        self,
        request: WorkItem,
        group_dir: Path,
        kind: str,
        combined: Path,
        receipt: dict | None,
        hold,
    ) -> None:
        from video_grouper.models import DirectoryState, MatchInfo
        from video_grouper.pipeline.reprocess import write_restart_receipt
        from video_grouper.task_processors.phase_game_start import _guarded_rerun

        ts = kind == "truncated_start"
        trim = " The start trim was set to 00:00." if ts else ""
        state = DirectoryState(str(group_dir))
        target = (receipt or {}).get("phases")
        try:
            # Before any change: this request is being applied.
            write_restart_receipt(group_dir, request.id, kind=kind, applied=False)
        except OSError as exc:
            await self._fail_truncated(
                request, f"Could not record the request on this computer: {exc}."
            )
            return
        if ts:
            # Trim at 0 -- nothing to cut off the front of a game already underway.
            try:
                await asyncio.to_thread(
                    MatchInfo.update_game_times,
                    str(group_dir),
                    start_time_offset="00:00",
                    storage_path=self.storage_path,
                )
            except Exception as exc:  # noqa: BLE001 — reported to TTT
                await self._fail_truncated(
                    request, f"The start trim could not be set: {exc}."
                )
                return

        if not isinstance(target, dict):
            result = None
            error = ""
            flags: dict[str, bool] = {}
            try:
                flags = await asyncio.to_thread(state.get_truncation_flags)
                flags[kind] = True
                result = await _guarded_rerun(
                    str(group_dir), str(combined), self.storage_path, hold, **flags
                )
            except Exception as exc:  # noqa: BLE001 — reported to TTT below
                logger.warning(
                    "truncated re-run failed for %s (%s)", group_dir.name, exc
                )
                error = str(exc)
            if not result:
                reason = (
                    f": {error}."
                    if error
                    else " (no field outline, or no phases found)."
                )
                await self._fail_truncated(
                    request,
                    f"Phase detection could not be re-run on this recording"
                    f"{reason}{trim}",
                )
                return
            target = {
                "source": "phase_fused",
                "ok": bool(result.get("ok")),
                "times": {
                    k: float(v)
                    for k, v in (result.get("times") or {}).items()
                    if v is not None
                },
                # The flags it ran under, whatever the result echoes.
                "truncated_start": bool(
                    result.get("truncated_start") or flags.get("truncated_start")
                ),
                "truncated_end": bool(
                    result.get("truncated_end") or flags.get("truncated_end")
                ),
            }
            # Where the detector ran stays on this install (state.json); the
            # phases reported to TTT do not carry it.
            if result.get("execution") is not None:
                target["execution"] = result["execution"]
            try:
                # The phases this request saves, recorded before they are saved.
                write_restart_receipt(group_dir, request.id, phases=target)
            except OSError as exc:
                await self._fail_truncated(
                    request,
                    f"Could not record the re-run phases on this computer: {exc}."
                    f"{trim}",
                )
                return
        else:
            logger.info(
                "%s %s was seen before: re-applying the phases its receipt holds",
                kind,
                request.id,
            )

        if self._cancel_seen(request):
            await self._cancel_truncated(request, kind)
            return
        try:
            stored = await asyncio.to_thread(state.get_game_phases)
            if stored != target:
                await asyncio.to_thread(state.set_game_phases, target, strict=True)
        except Exception as exc:  # noqa: BLE001 — reported to TTT
            logger.warning("truncated: could not persist phases (%s)", exc)
            await self._fail_truncated(
                request,
                f"The re-run phases could not be saved on this computer: {exc}.{trim}",
            )
            return
        await self._repush_phases(
            group_dir, {k: v for k, v in target.items() if k != "execution"}
        )
        try:
            write_restart_receipt(group_dir, request.id, applied=True)
        except OSError as exc:
            # Seen again, it is re-applied from the receipt: nothing changes.
            logger.warning("truncated: could not write the receipt (%s)", exc)
        logger.info("%s applied to %s", kind, group_dir.name)
        await self._complete_truncated(request, group_dir, kind)

    def note_cancel(self, request_id: str) -> None:
        """TTT asked to cancel ``request_id`` (from the poller): a truncation
        re-run in progress stops before it saves."""
        self._truncation_cancels.add(str(request_id))

    def _cancel_seen(self, request: WorkItem) -> bool:
        return bool(request.payload.get("cancel_requested")) or (
            str(request.id) in self._truncation_cancels
        )

    async def _cancel_truncated(self, request: WorkItem, kind: str) -> None:
        self._truncation_waits.pop(request.id, None)
        try:
            await self.work.cancelled(request)
        except Exception as exc:  # noqa: BLE001 — offered again on the next poll
            logger.warning("truncated: could not report the cancel (%s)", exc)
            return
        self._truncation_cancels.discard(str(request.id))
        logger.info("%s for %s cancelled before it was applied", kind, request.id)

    async def _fail_truncated(self, request: WorkItem, message: str) -> None:
        if await self._report_failure(request, message):
            self._truncation_waits.pop(request.id, None)

    async def _complete_truncated(
        self, request: WorkItem, group_dir: Path, kind: str
    ) -> None:
        try:
            await self.work.complete(request, {})
        except Exception as exc:  # noqa: BLE001 — sent again on the next poll
            logger.warning(
                "truncated: could not report %s on %s as completed (%s); the next "
                "poll reports it again",
                kind,
                group_dir.name,
                exc,
            )

    async def _repush_phases(self, group_dir: Path, payload: dict) -> None:
        """Re-report the (now source=human) phases. Best-effort; never raises."""
        from video_grouper.integrations import active

        await active().recordings.phases(str(group_dir), payload)

    # ------------------------------------------------------------------
    # S3: verify-phases trigger
    # ------------------------------------------------------------------

    async def _handle_verify_phases(self, request: WorkItem, group_dir: Path) -> None:
        """Start the NTFY verify-loop for this recording (S3).

        The loop itself runs asynchronously in NtfyProcessor (one Correct/
        Not-Correct question per boundary); the reprocess request just means
        "begin verifying", so we mark it completed once the loop is queued.
        """
        if self.on_verify_phases is None:
            await self._report_failure(
                request,
                "Phase verification is unavailable on this install (NTFY not configured).",
            )
            return
        try:
            await self.on_verify_phases(group_dir)
        except Exception as exc:  # noqa: BLE001
            await self._report_failure(
                request, f"Could not start phase verification: {exc}"
            )
            return
        try:
            await self.work.complete(request, {})
        except Exception as exc:  # noqa: BLE001
            logger.warning("verify_phases: could not report completion (%s)", exc)
        logger.info("verify_phases: started verify-loop for %s", group_dir.name)

    # ------------------------------------------------------------------
    # Restart handler (kind="restart")
    # ------------------------------------------------------------------

    async def _handle_restart(
        self, request: WorkItem, group_dir: Path, recording: dict
    ) -> None:
        """Handle a TTT-initiated pipeline restart from a specific step.

        The request's ``phases`` field is reused as a generic payload:
        ``{"from_step": str, "config_preset": str | None}``.
        ``from_step`` is one of: "download", "combine", "trim", a pipeline
        manifest step id (e.g. "ball_detect", "render"), or "upload".
        ``config_preset`` is an optional preset name ("homegrown", "autocam").

        Applied once per request (the receipt says so), then reported
        ``running``. The request completes when the re-run reaches a new upload
        (the poller reports that, from :func:`restart_progress`), not here.
        """
        payload = request.payload.get("phases") or {}
        from_step = str(payload.get("from_step") or "").strip()
        config_preset = payload.get("config_preset") or None

        if not from_step:
            await self._report_failure(
                request, "restart request missing required from_step field"
            )
            return

        receipt = restart_receipt(group_dir, request.id)
        if (receipt is None or not receipt.get("applied")) and request.payload.get(
            "cancel_requested"
        ):
            # Cancelled before it was applied (say while the service was off):
            # nothing to undo, and the recording is left as it was.
            write_restart_receipt(group_dir, request.id, from_step=from_step)
            try:
                await self.work.cancelled(request)
                write_restart_receipt(group_dir, request.id, reported="cancelled")
            except Exception as exc:  # noqa: BLE001
                logger.warning("restart: could not report cancelled (%s)", exc)
            return
        if receipt is None or not receipt.get("applied"):
            # A crash between apply_restart and the receipt's applied=True
            # applies it again on the next start: each restart only resets
            # state to where its re-run begins, so applying it twice in a row,
            # with nothing run in between, leaves the same state.
            write_restart_receipt(
                group_dir,
                request.id,
                from_step=from_step,
                config_preset=config_preset,
                applied=False,
            )
            try:
                info = apply_restart(
                    group_dir,
                    from_step,
                    config_preset,
                    storage_path=self.storage_path,
                    requested_by=f"ttt:restart:{from_step}",
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "restart: %s failed (from_step=%r): %s",
                    group_dir.name,
                    from_step,
                    exc,
                )
                write_restart_receipt(group_dir, request.id, failed=str(exc))
                await self._report_failure(
                    request, f"restart from {from_step!r} failed: {exc}"
                )
                return
            receipt = write_restart_receipt(
                group_dir,
                request.id,
                applied=True,
                applied_at=_now_iso(),
                **(info or {}),
            )
            await self._reset_steps(group_dir, recording, from_step)
            logger.info(
                "restart: applied from_step=%r preset=%r to %s",
                from_step,
                config_preset,
                group_dir.name,
            )

        step = restart_progress(group_dir, receipt).get("step") or from_step
        try:
            await self.work.progress(request, step)
            write_restart_receipt(group_dir, request.id, reported="running")
        except Exception as exc:  # noqa: BLE001
            # The poller reports it again from the receipt.
            logger.warning("restart: could not report running (%s)", exc)

    async def _reset_steps(
        self, group_dir: Path, recording: dict, from_step: str
    ) -> None:
        """Show the steps the restart re-runs as pending on the recording, so
        the old result (a failed upload, say) stops reading as current. Best
        effort: the steps report themselves again as they run."""
        steps = [
            s for s in (recording.get("pipeline_steps") or []) if isinstance(s, dict)
        ]
        start = next((i for i, s in enumerate(steps) if s.get("id") == from_step), None)
        if start is None:
            return
        try:
            from video_grouper.integrations import active
            from video_grouper.integrations.recordings.base import StepReport

            sink = active().recordings
            for s in steps[start:]:
                if s.get("status") == "pending" or not s.get("id"):
                    continue
                await sink.progress(
                    str(group_dir),
                    StepReport(
                        step_id=str(s["id"]),
                        step_type=str(s.get("type") or s["id"]),
                        label=str(s.get("label") or s["id"]),
                        status="pending",
                        config=s.get("config"),
                    ),
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("restart: could not reset the recording's steps (%s)", exc)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _find_group_dir(
        self, request: WorkItem
    ) -> tuple[Path | None, dict | None]:
        """``(the recording's local folder or None, the recording)``. The
        recording is None when TTT could not be asked (try again later)."""
        recording_id = request.payload["recording_id"]
        try:
            recording = (await self.work.details(request)).get("recording") or {}
        except Exception as exc:
            logger.warning(
                "reprocess: could not fetch recording %s (%s)", recording_id, exc
            )
            return None, None
        file_group = recording.get("file_group")
        if not file_group:
            return None, recording
        candidate = Path(self.storage_path) / file_group
        # A recording folder has its state.json; an empty or leftover folder
        # of the same name does not hold the footage.
        held = (candidate / "state.json").is_file()
        return (candidate if held else None), recording

    async def _resolve_group_dir(self, request: WorkItem) -> Path | None:
        return (await self._find_group_dir(request))[0]

    async def _report_failure(self, request: WorkItem, message: str) -> bool:
        """Report ``request`` failed; whether TTT has it."""
        try:
            await self.work.fail(request, message)
        except Exception as exc:
            logger.warning("reprocess: could not report failure (%s)", exc)
            return False
        return True
