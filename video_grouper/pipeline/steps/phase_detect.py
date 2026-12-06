"""Phase-detect step — fuse the game-phase boundaries (kickoff / halftime /
second-half / end) from the multi-signal detector.

Runs the offline game-phase detector
(:mod:`video_grouper.inference.phase_detector`) on the step's input video using
the field polygon ``field_detect`` produced (and the AutoCam ball sidecar when
one is present next to the video). Writes ``phases.json`` next to the input and
records ``phases_path`` in the manifest; the four boundary offsets are also
persisted to the group's ``state.json`` under ``game_phases`` (source
``phase_fused``) for the later TTT push (S2).

The detector's sanity gate may reject an implausible fit (``ok == False``); the
step still records the (un-trusted) result so a consumer can see what was found,
and a ``None`` result (no play detected at all) is recorded as an empty
``ok=false`` artifact — the declared ``phases_path`` output is therefore always
written, so the runner's non-empty-output contract holds.

Ordered AFTER ``field_detect`` (it consumes the polygon that step produces).
"""

from __future__ import annotations

import asyncio
import json
import logging
from functools import partial
from pathlib import Path
from typing import cast

from pydantic import BaseModel

# Top-level import: pulls in onnxruntime/cv2/av (the detector core imports them
# at module top). In a bundle without the inference stack importing this module
# fails and register_steps' try/except omits the step — same pattern as
# field_detect / ball_detect.
from video_grouper.inference import decode_lock, execution_report
from video_grouper.inference.phase_detector import (
    PersonModelUnavailable,
    detect_phases,
    execution_of,
    track_execution,
)
from video_grouper.pipeline import register_step
from video_grouper.pipeline.base import PipelineStep, StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps import gpu_fallback

logger = logging.getLogger(__name__)

# The four fused boundaries, in the order the detector reports them.
PHASE_KEYS = ("kickoff", "halftime", "second_half", "end")


class PhaseDetectStepConfig(BaseModel):
    # Decode cadence (seconds between sampled frames) for the player-on-field
    # curve — the detector's backbone signal. Lower = finer halftime
    # localization but slower; mirrors the detector core's default.
    phase_step_seconds: float = 12.0

    # Optional override for the YOLO person-detection model. Unlike ball_detect
    # (freemium: model_key licenses a TTT model) the person model is a base
    # public detector shipped with the install, so the default is the bundled
    # model. Set model_path only to point at a different local .onnx; when it
    # can't be resolved the step degrades to an ok=false artifact (below).
    model_path: str | None = None


def _load_polygon(path: str) -> list:
    """Return the ``polygon`` list from a field_detect ``field_polygon.json``."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("polygon") or []


def _build_payload(result: dict | None) -> dict:
    """Shape the detector result into the persisted phases artifact.

    Always returns a dict (never None) so the declared output is written even
    when the detector found no play — keeping the runner's non-empty-output
    contract satisfied.
    """
    if result is None:
        return {
            "ok": False,
            "source": "phase_fused",
            "times": {},
            "reasons": ["no_play"],
        }
    raw = result.get("times") or {}
    times = {k: float(raw[k]) for k in PHASE_KEYS if k in raw}
    # kickoff is un-clamped in the core; clamp at output (matches the CLI).
    if "kickoff" in times:
        times["kickoff"] = max(0.0, times["kickoff"])
    payload = {
        "ok": bool(result.get("ok")),
        "source": "phase_fused",
        "times": times,
        "reasons": list(result.get("reasons") or []),
        "used": result.get("used"),
    }
    for flag in TRUNCATION_FLAGS:
        if result.get(flag):
            payload[flag] = True
    return payload


# Set by a person (NTFY "already started", TTT "ended early"): the recording
# starts after kickoff, or ends before full-time. Kept with the phases, and
# every later detection of the recording runs under them.
TRUNCATION_FLAGS = ("truncated_start", "truncated_end")


def _truncation_flags(group_dir) -> dict[str, bool]:
    """The truncation flags of the recording's stored phases. Raises when they
    cannot be read: the step fails rather than drop a person's correction."""
    from video_grouper.models import DirectoryState

    return DirectoryState(str(group_dir)).get_truncation_flags()


class PhaseDetectStep(PipelineStep[PhaseDetectStepConfig]):
    name = "phase_detect"
    config_model = PhaseDetectStepConfig
    consumes = ("input_path", "field_polygon_path")
    produces = ("phases_path",)
    runtime = "service"
    requires = ("onnxruntime", "cv2", "av")
    resources = ("gpu",)

    async def run(self, manifest: PipelineManifest, ctx: StepContext) -> bool:
        in_path = Path(cast(str, manifest.get("input_path")))
        polygon_path = cast(str, manifest.get("field_polygon_path"))
        polygon = await asyncio.to_thread(_load_polygon, polygon_path)

        # This recording's own record of where the person model ran: the cached
        # session is shared with game-start detection, so not a per-model status.
        run: dict = {}

        def detect() -> dict | None:
            # Read under the decode lock: a truncation re-run that held it
            # before has stored its flags by now.
            flags = _truncation_flags(ctx.group_dir)
            run["flags"] = flags  # kept with whatever the run produces
            try:
                with track_execution(run):
                    return detect_phases(
                        str(in_path),
                        polygon,
                        step=self.config.phase_step_seconds,
                        person_model=self.config.model_path,
                        **flags,
                    )
            finally:
                # Recorded here, while the decode lock is held: a game-start
                # decode of this game cannot write its record between.
                done = execution_of(run)
                if done is not None:
                    execution_report.record(
                        ctx.storage_path, done, ctx.group_dir.name, "phase"
                    )

        # One decode of a game's video at a time, and nothing saved beside it:
        # game-start detection decodes the same video, and one whose caller
        # timed out may still be running. Held until the phases are saved and
        # pushed, so no other decode of the game saves phases in between.
        hold = await decode_lock.wait_hold(str(ctx.group_dir), "phase_detect")
        try:
            try:
                return await self._detect_and_save(
                    manifest, ctx, in_path, hold, detect, run
                )
            finally:
                hold.release_at("caller")
        finally:
            # Where the person model ran: a CPU fallback is reported, not fatal.
            # After the phases are written, saved and pushed, and after the
            # game's lock is let go (an alert waits on the network); also when
            # the decode raised. Recorded by the decode thread, under the lock.
            await gpu_fallback.report(
                ctx, "phase", execution_of(run), ctx.group_dir.name, record=False
            )

    async def _detect_and_save(
        self,
        manifest: PipelineManifest,
        ctx: StepContext,
        in_path: Path,
        hold: decode_lock.DecodeHold,
        detect,
        run: dict,
    ) -> bool:
        try:
            result = await decode_lock.run_holding(hold, detect)
            payload = _build_payload(result)
        except PersonModelUnavailable:
            # No person model resolvable (not bundled, not configured). The
            # player-on-field curve is the detector's backbone, so there is no
            # meaningful result — record an ok=false artifact rather than fail
            # the pipeline, so downstream steps and the non-empty-output
            # contract still hold. (field_detect degrades the same way.)
            logger.warning(
                "phase_detect: no YOLO person model available; writing ok=false phases artifact. "
                "Set [PIPELINE] phase_detect model_path or install the bundled person model."
            )
            payload = {
                "ok": False,
                "source": "phase_fused",
                "times": {},
                "reasons": ["no_person_model"],
            }
        # The person's corrections it ran under, whatever the run found (no
        # play, no person model): a degraded run never drops them.
        payload.update(run.get("flags") or {})
        status = execution_of(run)
        if status is not None:
            payload["execution"] = status

        phases_path = in_path.with_name("phases.json")
        with open(phases_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        manifest.put("phases_path", str(phases_path))

        # Saved to the group state before the TTT push (S2); a save that fails
        # fails the step, so nothing unsaved is pushed. Both hold the game's lock
        # until they end, even if this step is cancelled meanwhile: a later
        # decode's phases are never overtaken by these.
        await decode_lock.run_holding(
            hold, partial(self._persist_to_state, ctx, payload)
        )

        # S2: push the trimmed-time boundaries to the recording's TTT game session
        # (looked up by the group dir). Best-effort + non-fatal; skips cleanly for
        # community installs (TTT disabled) or recordings with no TTT session.
        await decode_lock.finish_holding(hold, self._push_to_ttt(ctx, payload))

        logger.info(
            "phase_detect: ok=%s times=%s -> %s",
            payload["ok"],
            payload.get("times"),
            phases_path,
        )
        return True

    @staticmethod
    def _persist_to_state(ctx: StepContext, payload: dict) -> None:
        """Save the phases to state.json. Raises when they could not be: the
        step fails (and is retried) rather than push phases this install did
        not keep. A person's correction stored since the run started is kept
        and left pending (``set_game_phases(detected=True)``)."""
        from video_grouper.models import DirectoryState

        DirectoryState(str(ctx.group_dir)).set_game_phases(
            payload, strict=True, detected=True
        )

    @staticmethod
    async def _push_to_ttt(ctx: StepContext, payload: dict) -> None:
        """Report the phases (best-effort; the sink never raises)."""
        if ctx.recordings is not None:
            await ctx.recordings.phases(str(ctx.group_dir), payload)


register_step(PhaseDetectStep.name, PhaseDetectStep, PhaseDetectStepConfig)
