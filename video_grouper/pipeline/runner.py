"""PipelineRunner — run an ordered list of steps against one game's manifest.

Responsibilities:

- **Order + handoff:** run each step in order. A step whose ``runtime`` doesn't
  match this runner's runtime is a cross-session handoff point — mark it
  ``awaiting_<runtime>`` and stop; the other process (service<->tray) resumes
  from the persisted manifest.
- **Resume:** rebuild the working artifact map from the immutable source each
  run, replaying only steps that are skipped. A step is skipped iff
  ``not dirty`` and it completed with a matching config fingerprint and its
  recorded outputs still exist. The first re-run sets ``dirty``, forcing every
  later step to re-run (an upstream artifact changed).
- **Contract:** validate a step's declared ``consumes`` are present before
  running, and its declared ``produces`` resolve to non-empty files after.

Concurrency: one runner per game at a time (single async task). Each ``run``
re-loads the manifest fresh, so the service<->tray handoff is the only sharing.

Resource gating (serializing GPU/UI-bound steps) is layered on in the
orchestration phase; the runner here is pure sequencing + resume + handoff.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import TypeAdapter, ValidationError

from video_grouper.integrations.recordings import StepReport
from video_grouper.pipeline import (
    create_step,
    field_outline,
    field_review,
    field_setup,
    get_step_meta,
)
from video_grouper.pipeline.base import StepContext, StepSpec
from video_grouper.pipeline.manifest import PipelineManifest

if TYPE_CHECKING:
    from video_grouper.integrations.recordings import IRecordingSink
    from video_grouper.pipeline.resources import ResourceManager
    from video_grouper.pipeline.step_process import StepProcess

logger = logging.getLogger(__name__)

# Human-readable labels for known pipeline step types.
_STEP_LABELS: dict[str, str] = {
    "stitch_correct": "Stitch Correction",
    "field_detect": "Field Detection",
    "phase_detect": "Phase Detection",
    "ball_detect": "Ball Detection",
    "track": "Ball Tracking",
    "render": "Render",
    "autocam": "AutoCam",
    "fanout": "Fanout",
    "licensed_model": "Licensed Model",
}


# How long a step handed to another runtime (the tray) may wait while that
# runtime isn't running at all before it fails. A running tray working through
# a queue of renders is never timed out.
RUNTIME_MISSING_TIMEOUT_SECONDS = 600


@dataclass
class PipelineResult:
    """Outcome of a (partial) pipeline run.

    - ``complete``: every step finished and the final output exists.
    - ``awaiting``: stopped at a step that must run in ``awaiting_runtime``
      (cross-session handoff), that came back to use an answer given
      meanwhile (``new_answer``), or while someone checks the field
      (``field_check``); not an error.
    - ``cancelled``: a ``cancel_request.json`` marker was observed
      between steps; the in-flight step completed but no further steps
      ran. The pipeline_processor reports this back to the dashboard.
    - ``failed``: a step failed; ``failed_step`` / ``error`` describe it.
    """

    status: str
    awaiting_runtime: str | None = None
    failed_step: str | None = None
    error: str | None = None
    # Set to ``"decode_corruption"`` when the step failed because libav couldn't
    # decode the (stream-copied) input — an undecodable region a camera wrote to
    # its SD card that combine/trim rode straight through. The pipeline_processor
    # keys on this to fire reactive recovery (localize → keyframe-cut re-combine)
    # instead of failing the game outright. ``None`` for every other failure.
    error_kind: str | None = None
    stabilization_request_id: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "complete"


def _nonempty_file(path: str | None) -> bool:
    if not path:
        return False
    return os.path.isfile(path) and os.path.getsize(path) > 0


def fingerprint(spec: StepSpec) -> str:
    """Stable fingerprint of a step's type + config (drives resume invalidation)."""
    inputs = {"type": spec.type, "config": spec.config}
    if spec.type == "stitch_preflight":
        try:
            enabled = TypeAdapter(bool).validate_python(
                spec.config.get("enabled", False)
            )
        except ValidationError:
            # Step construction reports invalid config through the normal runner path.
            enabled = False
        if enabled:
            # Results fitted for each half, refused for their camera, or applied
            # below the alignment floor must not resume as this recording's answer.
            inputs["revision"] = "recording_map_alignment_floor"
    payload = json.dumps(
        inputs,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


class PipelineRunner:
    def __init__(
        self,
        specs: list[StepSpec],
        runtime: str = "service",
        resource_manager: ResourceManager | None = None,
        recordings: IRecordingSink | None = None,
        pipeline_preset: str | None = None,
        step_defaults: dict[str, dict[str, Any]] | None = None,
        runtime_running: Callable[[str], bool | None] | None = None,
        step_process: StepProcess | None = None,
    ):
        self.specs = list(specs)
        self.runtime = runtime
        # Where steps run: a child process, so a step cannot freeze this one.
        # None runs them here.
        self._step_process = step_process
        self.resource_manager = resource_manager
        # Install-level settings for a step type ([AUTOCAM]'s path and licence),
        # filled into a step a reprocess preset swaps in (see apply_overrides).
        self._step_defaults = step_defaults or {}
        # Whether another runtime (e.g. "tray") is running on this install: True,
        # False, or None when it can't be told. None never times a handoff out.
        self._runtime_running = runtime_running
        # Where step progress is reported (None: nowhere).
        self._recordings = recordings
        self._group_dir: str | None = None
        self._pipeline_preset = pipeline_preset

    async def run(
        self, input_path: str, output_path: str, ctx: StepContext
    ) -> PipelineResult:
        drawn = field_outline.given(ctx.group_dir)
        result = await self._run(input_path, output_path, ctx)
        failed = [s.type for s in self.specs if s.step_id == result.failed_step]
        if (
            result.status == "failed"
            and "field_detect" in failed
            and not result.error_kind
        ):
            await self._show_field(ctx)
            if field_outline.given(ctx.group_dir) != drawn:
                logger.info("pipeline: the field was drawn meanwhile; using that")
                return PipelineResult("awaiting", awaiting_runtime="new_answer")
        return result

    async def _show_field(self, ctx: StepContext) -> None:
        if self._recordings is not None:
            await field_review.show(ctx.group_dir, self._recordings)
            field_review.set_to_show(ctx.group_dir, False)

    async def _run(
        self, input_path: str, output_path: str, ctx: StepContext
    ) -> PipelineResult:
        self._group_dir = str(ctx.group_dir)
        manifest = PipelineManifest.load_or_init(ctx.group_dir, input_path, output_path)
        # Rebuild the working artifact map from the immutable source; skipped
        # steps are replayed on top so a re-run never sees its own stale output.
        manifest.reset_working_artifacts()

        # Shape this recording's requested pipeline and restore legacy skipped inputs.
        from video_grouper.pipeline.reprocess import (
            apply_overrides,
            read_reprocess_request,
            set_aside_refused_request,
        )

        specs = list(self.specs)
        req = read_reprocess_request(ctx.group_dir)
        if req is not None:
            try:
                specs, preseed_ids = apply_overrides(
                    specs, req, step_defaults=self._step_defaults
                )
            except ValueError as exc:
                # Refused before any step ran. No step record, and the request
                # is set aside (kept for reference), so a later run is not
                # refused again or held back by a step it does not have.
                logger.error("pipeline: request refused: %s", exc)
                set_aside_refused_request(ctx.group_dir, req)
                return PipelineResult("failed", error=str(exc))
            for sid in preseed_ids:
                manifest.replay_step(sid)
            logger.info(
                "pipeline: reprocess override active (%s); preseeded %s",
                req.model_dump(exclude_none=True),
                preseed_ids,
            )

        dirty = False
        # What this run used of each step's settings, to notice a new answer.
        used: list[tuple[StepSpec, str]] = []

        def answered_since() -> bool:
            return any(
                fingerprint(field_setup.with_answer(s, ctx.group_dir, ctx.storage_path))
                != was
                for s, was in used
            )

        start_over = PipelineResult("awaiting", awaiting_runtime="new_answer")

        # Cancel marker check: between steps, NOT mid-step. A long-running
        # step (PyAV decode, ONNX inference) keeps going to completion;
        # the cancel takes effect at the next boundary. Cheap (a single
        # filesystem stat per step) and respects the existing
        # serial-step contract.
        from video_grouper.pipeline.reprocess import (
            cancel_requested,
            consume_cancel_request,
        )

        for spec in specs:
            if cancel_requested(ctx.group_dir):
                consume_cancel_request(ctx.group_dir)
                logger.info(
                    "pipeline: cancel request observed before step %s; stopping",
                    spec.step_id,
                )
                return PipelineResult(
                    "cancelled",
                    failed_step=spec.step_id,
                    error="cancelled by user request",
                )
            if answered_since():
                logger.info("pipeline: a new answer came in; going back to its step")
                return start_over
            if field_review.waits(ctx.group_dir):
                logger.info("pipeline: waiting for someone to check the field")
                return PipelineResult("awaiting", awaiting_runtime="field_check")
            # Looked up here, not before the first step, so a size given while the
            # ball was being searched for still counts.
            asked_for = spec
            spec = field_setup.with_answer(spec, ctx.group_dir, ctx.storage_path)
            fp = fingerprint(spec)
            used.append((asked_for, fp))

            # Resume: skip an unchanged, already-complete step whose outputs survive.
            if (
                not dirty
                and manifest.is_complete(spec.step_id, fp)
                and self._recorded_outputs_valid(manifest, spec.step_id)
            ):
                manifest.replay_step(spec.step_id)
                logger.info("pipeline: skipping completed step %s", spec.step_id)
                if spec.type == "field_detect" and field_review.still_to_show(
                    ctx.group_dir
                ):
                    await self._show_field(ctx)
                continue

            try:
                meta = get_step_meta(spec.type)
            except ValueError as e:
                return self._fail(manifest, spec.step_id, str(e), spec.type)

            # Cross-session handoff: this runtime can't run the step.
            if meta.runtime not in ("any", self.runtime):
                # A step that could never run there (AutoCam not set up) fails
                # now, with its reason, rather than waiting for nothing.
                try:
                    handed_off = create_step(spec.type, spec.config)
                except Exception as e:  # noqa: BLE001 — config/validation surfaced as failure
                    return self._fail(
                        manifest,
                        spec.step_id,
                        f"could not construct step: {e}",
                        spec.type,
                    )
                reason = handed_off.unavailable_reason()
                if reason:
                    await self._report_step(
                        spec.step_id, spec.type, "failed", error=reason
                    )
                    return self._fail(manifest, spec.step_id, reason, spec.type)
                manifest.mark_awaiting(spec.step_id, spec.type, meta.runtime)
                running = (
                    self._runtime_running(meta.runtime)
                    if self._runtime_running is not None
                    else None
                )
                missing_for = manifest.runtime_missing_for(
                    spec.step_id, running is False
                )
                if missing_for >= RUNTIME_MISSING_TIMEOUT_SECONDS:
                    message = handed_off.no_runtime_message or (
                        f"step {spec.type!r} runs in the {meta.runtime} app, which "
                        "isn't running on this computer"
                    )
                    await self._report_step(
                        spec.step_id, spec.type, "failed", error=message
                    )
                    return self._fail(manifest, spec.step_id, message, spec.type)
                logger.info(
                    "pipeline: step %s needs runtime %r; handing off (this=%r)",
                    spec.step_id,
                    meta.runtime,
                    self.runtime,
                )
                return PipelineResult("awaiting", awaiting_runtime=meta.runtime)

            # Runtime matches but the step's deps aren't in this bundle.
            if not meta.available:
                missing = ", ".join(meta.requires)
                return self._fail(
                    manifest,
                    spec.step_id,
                    f"step {spec.type!r} unavailable in this bundle (needs {missing})",
                    spec.type,
                )

            # From here on every step re-runs (an upstream artifact changed).
            dirty = True

            try:
                step = create_step(spec.type, spec.config)
            except Exception as e:  # noqa: BLE001 — config/validation surfaced as failure
                return self._fail(
                    manifest, spec.step_id, f"could not construct step: {e}", spec.type
                )

            missing_inputs = [k for k in step.consumes if not manifest.get(k)]
            if missing_inputs:
                return self._fail(
                    manifest,
                    spec.step_id,
                    f"missing required inputs: {', '.join(missing_inputs)}",
                    spec.type,
                )

            before = dict(manifest.artifacts)
            manifest.mark_running(spec.step_id, spec.type, fp, self.runtime)
            await self._report_step(spec.step_id, spec.type, "running")
            try:
                ok = await self._run_step(spec, step, manifest, ctx)
            except Exception as e:  # noqa: BLE001 — surface as a failed step
                logger.exception("pipeline: step %s raised", spec.step_id)
                # Classify a libav decode failure so the pipeline_processor can
                # fire reactive corruption recovery instead of a terminal fail.
                from video_grouper.utils.ffmpeg_utils import is_decode_corruption_error

                # A step run in the child process was classified there.
                kind = getattr(e, "error_kind", None) or (
                    "decode_corruption" if is_decode_corruption_error(e) else None
                )
                await self._report_step(
                    spec.step_id, spec.type, "failed", error=f"exception: {e}"
                )
                return self._fail(
                    manifest,
                    spec.step_id,
                    f"exception: {e}",
                    spec.type,
                    error_kind=kind,
                )

            if not ok:
                await self._report_step(
                    spec.step_id, spec.type, "failed", error="step returned False"
                )
                return self._fail(
                    manifest, spec.step_id, "step returned False", spec.type
                )

            # Strictly validate declared outputs exist + are non-empty.
            for key in step.produces:
                if not _nonempty_file(manifest.get(key)):
                    await self._report_step(
                        spec.step_id,
                        spec.type,
                        "failed",
                        error=f"declared output {key!r} missing or empty",
                    )
                    return self._fail(
                        manifest,
                        spec.step_id,
                        f"declared output {key!r} missing or empty",
                        spec.type,
                    )

            # Record declared outputs AND any rebound artifacts (keys whose value
            # changed), so resume can re-validate them — covers optional steps
            # like stitch that rebind input_path without a declared output.
            after = manifest.artifacts
            produced_keys = set(step.produces) | {
                k for k, v in after.items() if before.get(k) != v
            }
            produced = {k: after[k] for k in produced_keys if after.get(k)}

            if spec.type == "field_detect" and self._recordings is not None:
                field_review.set_to_show(ctx.group_dir, True)
            manifest.mark_complete(spec.step_id, produced, step_type=spec.type)
            await self._report_step(spec.step_id, spec.type, "complete")
            logger.info("pipeline: step %s complete", spec.step_id)
            if spec.type == "field_detect":
                await self._show_field(ctx)

        if answered_since():
            logger.info("pipeline: a new answer came in; going back to its step")
            return start_over
        out = manifest.output_path
        if not _nonempty_file(out):
            culprit = self.specs[-1] if self.specs else None
            msg = f"output {out} missing or empty after pipeline"
            if culprit is not None:
                # Attribute to the final step so resume re-runs it.
                manifest.mark_failed(culprit.step_id, msg, step_type=culprit.type)
            logger.error("pipeline: %s", msg)
            return PipelineResult(
                "failed",
                failed_step=culprit.step_id if culprit else None,
                error=msg,
            )
        return PipelineResult(
            "complete",
            stabilization_request_id=(
                req.request_id
                if req is not None
                and (
                    req.replace_upload
                    or any(spec.type == "motion_analysis" for spec in specs)
                )
                else None
            ),
        )

    # ------------------------------------------------------------------

    async def _run_step(
        self, spec: StepSpec, step, manifest: PipelineManifest, ctx: StepContext
    ) -> bool:
        """Run *step*, serialized on its declared resources when a manager is set.

        With no resource manager — or a step that declares no resources — this is
        a transparent passthrough, so the pure-sequencing tests stay unaffected.
        """

        async def run() -> bool:
            if self._step_process is not None:
                return await self._step_process.run_step(spec, manifest, ctx)
            return await step.run(manifest, ctx)

        if self.resource_manager is not None and step.resources:
            async with self.resource_manager.acquire(step.resources):
                return await run()
        return await run()

    def _recorded_outputs_valid(self, manifest: PipelineManifest, step_id: str) -> bool:
        return all(_nonempty_file(p) for p in manifest.produced_paths(step_id).values())

    async def _report_step(
        self,
        step_id: str,
        step_type: str,
        status: str,
        error: str | None = None,
    ) -> None:
        """Best-effort step report. Never raises; never blocks the pipeline."""
        if self._recordings is None or self._group_dir is None:
            return
        label = _STEP_LABELS.get(step_type, step_type.replace("_", " ").title())
        try:
            await self._recordings.progress(
                self._group_dir,
                StepReport(
                    step_id=step_id,
                    step_type=step_type,
                    label=label,
                    status=status,
                    error=error,
                    pipeline_preset=self._pipeline_preset,
                ),
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("pipeline: step report failed (ignored): %s", exc)

    def _fail(
        self,
        manifest: PipelineManifest,
        step_id: str,
        error: str,
        step_type: str | None = None,
        error_kind: str | None = None,
    ) -> PipelineResult:
        logger.error("pipeline: step %s failed: %s", step_id, error)
        manifest.mark_failed(step_id, error, step_type=step_type)
        return PipelineResult(
            "failed", failed_step=step_id, error=error, error_kind=error_kind
        )
