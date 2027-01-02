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
from pathlib import Path

from ..integrations.work import REPROCESS, IWorkSource, WorkItem
from ..integrations.work.sources.null import NullWorkSource
from ..models import DirectoryState, MatchInfo
from ..pipeline import field_outline, field_review, field_setup
from ..pipeline.reprocess import (
    apply_restart,
    nudge_to_reprocess,
    replacement_owed,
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

            if kind == "field_setup":
                await self._handle_field_setup(request, group_dir)
                return

            local_request = {
                "request_id": str(ttt_id),
                "stabilization_strength": claimed["stabilization_strength"],
                "skip_detect": claimed["skip_detect"],
                "requested_at": claimed.get("created_at"),
                "requested_by": f"ttt:{claimed.get('requested_by', '')}",
                "replace_upload": bool(replacement_owed(group_dir)),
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

        # An answer about the field is light, and has to reach a game that is being processed.
        light = item.payload.get("kind") == "field_setup"
        if self.resource_manager is not None and not light:
            async with self.resource_manager.acquire(("ram_heavy",)):
                await _do_work()
        else:
            await _do_work()

    # ------------------------------------------------------------------
    # What someone said about the field (kind="field_setup")
    # ------------------------------------------------------------------

    async def _handle_field_setup(self, request: WorkItem, group_dir: Path) -> None:
        """Keep what someone said about the field, as the pages here do.

        It rides in the request's ``phases``, any of: ``{"size": {"length", "width", "unit",
        "kind", "remember"}, "outline": {"points", "width", "height"}, "picture": true}``, the
        last one to see the field. Applying it twice changes nothing more, so a request left
        ``claimed`` is simply handled again. A failure is shown to the person who asked, in
        Team Tech Tools."""
        if request.payload.get("cancel_requested"):
            await self.work.cancelled(request)
            return
        said = request.payload.get("phases") or {}
        try:
            await self._keep_field_answer(
                group_dir, said, f"ttt:{request.payload.get('requested_by', '')}"
            )
        except (field_setup.SizeError, field_outline.OutlineError) as exc:
            await self._report_failure(request, str(exc))
            return
        logger.info("field_setup: %s has its %s", group_dir.name, sorted(said))
        try:
            await self.work.complete(request, {})
        except Exception as exc:  # noqa: BLE001
            # Still in flight there: the poller hands it over again.
            logger.warning("field_setup: could not report completion (%s)", exc)

    async def _keep_field_answer(self, group_dir: Path, said: dict, by: str) -> None:
        """Raises what is wrong with it, in words for the person, before anything is kept."""
        from video_grouper.integrations import active

        if not said or not set(said) <= {"size", "outline", "picture"}:
            raise field_setup.SizeError("This needs a newer version of Soccer-Cam.")
        status = DirectoryState(str(group_dir), self.storage_path).status
        if status in field_setup.CLOSED_STATUSES:
            raise field_setup.SizeError(
                "This recording can't be processed anymore, so nothing about its "
                "field can be changed."
            )
        size = points = None
        if "size" in said:
            size = field_setup.size_from_request(said["size"])
            if size is None:
                raise field_setup.SizeError(
                    "Enter a length or a width, or choose the kind."
                )
        picture = (0, 0)
        show = "picture" in said
        if "outline" in said or show:
            video = field_outline.video_of(group_dir)
            if video is not None and field_outline.state(group_dir):
                picture = await asyncio.to_thread(field_review.video_size, video)
            elif size is not None and "outline" not in said:
                show = False  # the size is good all the same
            else:
                raise field_outline.OutlineError(
                    "You can check the field once Soccer-Cam has looked for it, while "
                    "the video is still on the computer."
                )
        if "outline" in said:
            drawn = said["outline"]
            if (drawn.get("width"), drawn.get("height")) != picture:
                raise field_outline.OutlineError(
                    "The video has changed since that picture. Get a new picture."
                )
            points = field_outline.checked(drawn.get("points"), *picture)
            await asyncio.to_thread(field_outline.check_shape, points, *picture)

        if size is not None:
            await asyncio.to_thread(
                field_setup.set_size,
                group_dir,
                Path(self.storage_path),
                size,
                remember=bool(said["size"].get("remember")),
                requested_by=by,
            )
        sink = active().recordings
        if points is not None:
            await asyncio.to_thread(
                field_outline.set_outline, group_dir, points, *picture, requested_by=by
            )
            await field_review.show(group_dir, sink, settled=True)
        sent = not show or await field_review.show(group_dir, sink, asked=True)
        if not sent and size is None and points is None:
            raise field_outline.OutlineError(
                "Soccer-Cam couldn't send a picture of the field. Try again."
            )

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
        (and the un-truncated boundary) are re-detected. This is the app-side path for
        confident-but-truncated games that never hit the NTFY game-start walk.
        """
        ts = kind == "truncated_start"
        combined = group_dir / "combined.mp4"
        info_path = group_dir / "match_info.ini"
        info = MatchInfo.from_file(str(info_path)) if info_path.is_file() else None
        if info and info.end_entered:
            # The joined video can hold other games, so neither its first picture
            # nor its last is this game's, and the detector would look at them all.
            await self._report_failure(
                request,
                "Someone set this game's start and end times, so Soccer-Cam can't "
                "change them automatically.",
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
                    replace_entered=True,
                )
            except Exception as exc:  # noqa: BLE001 — trim write is best-effort
                logger.warning("truncated_start: could not set start offset (%s)", exc)

        result = None
        if combined.exists():
            try:
                from video_grouper.task_processors.phase_game_start import _run_detector

                result = await _run_detector(
                    str(group_dir),
                    str(combined),
                    truncated_start=ts,
                    truncated_end=not ts,
                )
            except Exception as exc:  # noqa: BLE001 — never break the flow
                logger.warning(
                    "truncated re-run failed for %s (%s)", group_dir.name, exc
                )

        if result:
            payload = {
                "source": "phase_fused",
                "ok": bool(result.get("ok")),
                "times": {
                    k: float(v)
                    for k, v in (result.get("times") or {}).items()
                    if v is not None
                },
                "truncated_start": bool(result.get("truncated_start")),
                "truncated_end": bool(result.get("truncated_end")),
            }
            try:
                from video_grouper.models import DirectoryState

                await asyncio.to_thread(
                    DirectoryState(str(group_dir)).set_game_phases, payload
                )
            except Exception as exc:  # noqa: BLE001 — local persistence is best-effort
                logger.warning("truncated: could not persist phases (%s)", exc)
            await self._repush_phases(group_dir, payload)

        try:
            await self.work.complete(request, {})
        except Exception as exc:  # noqa: BLE001
            logger.warning("truncated: could not report completion (%s)", exc)
        logger.info("%s applied to %s", kind, group_dir.name)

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
                    request_id=str(request.id),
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

    async def _report_failure(self, request: WorkItem, message: str) -> None:
        try:
            await self.work.fail(request, message)
        except Exception as exc:
            logger.warning("reprocess: could not report failure (%s)", exc)
