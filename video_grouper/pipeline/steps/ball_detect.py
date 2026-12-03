"""Detection step — run the selected ball detector on the video.

Wraps :mod:`video_grouper.inference.ball_detector`. Reads ``input_path`` (+ the
``field_detect`` step's polygon), writes a ``candidates/2`` artifact next to it,
and records ``detections_path``. Detection is the expensive step, so it emits the
top-scoring candidates per sampled frame above a low score floor — game-ball
SELECTION happens cheaply downstream in the ``ball_select`` step, where it can be
re-tuned without re-running detection.

Model source (the freemium boundary lives at TTT, not here — see the project's
model-tiering notes):

- **TTT-licensed:** when ``model_key`` is set, acquire a license from TTT,
  decrypt the artifact in memory, and run inference. A *free* TTT account
  licenses the free model; a *premium* account licenses the premium model —
  the tier is resolved server-side.
- **Community / bring-your-own:** when ``model_path`` is set, load a plaintext
  .onnx from disk. No TTT account required.
- **Neither set:** if a TTT account is signed in, ask it for the licensed model
  (:data:`DEFAULT_MODEL_KEY`); otherwise the step stops with an error naming
  both options. A local ``model_path`` always wins.

The artifact records where the model came from (``model``), so ``ball_select``
can find the selector that ships inside the same model version.

When field_detect found no field (its polygon is the neutral full frame,
``"found": false``), or the model needs metric field geometry the outline
cannot give, detection does not run: the step writes a valid, empty
candidates artifact and a warning, and the pipeline goes on to a neutral camera
path and the rendered video.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, cast

import numpy as np
from pydantic import BaseModel

# Top-level import: pulls in onnxruntime. In a bundle without the inference
# stack (e.g. the tray bundle) importing this module fails, and register_steps'
# try/except simply omits the step — which is the intended behaviour.
from video_grouper.inference.ball_detector import (
    BoxFormat,
    create_session,
    detect_video_candidates,
    model_input_channels,
)
from video_grouper.pipeline import register_step
from video_grouper.pipeline.base import PipelineStep, StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps.licensed_model import (
    acquire_licensed_model,
    embedded_selector,
    payload_key,
    selector_digest,
)

logger = logging.getLogger(__name__)

# The licensed model a signed-in install asks for when no model is configured.
DEFAULT_MODEL_KEY = "ball_detection"


class BallDetectStepConfig(BaseModel):
    # Pick exactly one source:
    #   model_key:  ask TTT for a license + encrypted artifact (TTT free/premium)
    #   model_path: load a plaintext .onnx from disk (community / bring-your-own)
    model_key: str | None = None
    model_path: str | None = None
    box_format: BoxFormat | None = None
    ball_class: int | None = None
    detect_channel: str | None = None  # canary / beta / stable
    detect_pipeline_version: str | None = None
    device: str = "cuda:0"
    # SAVE FLOOR, not the working threshold: detection is the expensive step, so it
    # writes the raw top-K peaks above this low floor; selection re-weighs them
    # downstream where re-tuning is cheap.
    detect_confidence: float = 0.1
    # Inference runs every Nth source frame (every frame is still decoded — the
    # detector consumes a 3-consecutive-frame temporal stack). Stride 4 (0.2s @ 20fps),
    # not 8: at stride 8 a kicked/arcing ball travels ~2x as far between candidates,
    # widening the miss-gaps and coarsening the track (the aerial/near-ball failures).
    # ~2x detection cost, but detection is offline post-processing and the tracker
    # features are stride-invariant (meters-per-frame). Mark 2026-07-11.
    detect_frame_interval: int = 4
    detect_top_k: int = 24
    detect_min_distance: int = 3
    detect_tile_w: int = 2560
    detect_overlap: int = 256
    # Band geometry: far-side margin above the far touchline (airborne balls) and
    # the optional isotropic band width (cross-camera ball-size normalization;
    # None = native resolution).
    detect_far_margin: float = 400.0
    # Uniform tolerance around ALL field boundaries (end lines behind the goals +
    # dome above the far line) so out-of-play exits — corners popped behind the
    # goal, goal kicks arcing out the top — stay detectable and the OOB/aerial
    # physics can engage. 0 = legacy (far-touchline margin only).
    detect_boundary_margin: float = 0.0
    detect_target_width: int | None = None


NO_FIELD_WARNING = "no field found, so no ball detection ran"
NO_GEOMETRY_WARNING = (
    "the field outline does not give the geometry this model needs, so no ball "
    "detection ran"
)


def _load_field(path: str | None) -> tuple[np.ndarray | None, bool]:
    """(polygon, found). ``found`` is False for field_detect's neutral
    full-frame polygon (``"found": false``)."""
    if not path:
        return None, False
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.warning("detect: field polygon %s unusable (%s)", path, e)
        return None, False
    poly = payload.get("polygon")
    if not poly or len(poly) < 3:
        return None, False
    return np.asarray(poly, float), payload.get("found", True) is not False


def _write_empty_candidates(
    video_path: str,
    output_json_path: str,
    cfg: BallDetectStepConfig,
    reason: str,
    model_info: dict | None = None,
) -> None:
    """A valid candidates/2 artifact with no candidates: "found no ball".

    Carries the video's real size, rate and frame count, so ball_select makes a
    full-length (empty) trajectory and the camera path covers the whole video.
    """
    import av

    with av.open(video_path) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 20.0
        n_frames = int(stream.frames or 0)
        if n_frames <= 0:
            if stream.duration is not None and stream.time_base is not None:
                seconds = float(stream.duration * stream.time_base)
            elif container.duration is not None:
                seconds = container.duration / av.time_base
            else:
                seconds = 0.0
            n_frames = int(round(seconds * fps))
        if n_frames <= 0:
            # No frame count or duration in the metadata: count the packets
            # (no decoding), so the camera path still covers the whole video.
            n_frames = sum(1 for p in container.demux(stream) if p.dts is not None)
        artifact: dict[str, Any] = {
            "schema": "candidates/2",
            "stride": cfg.detect_frame_interval,
            "src_w": int(stream.codec_context.width),
            "src_h": int(stream.codec_context.height),
            "fps": fps,
            "n_frames": max(n_frames, 1),
            "frames": {},
            "skipped": reason,
        }
    if model_info:
        artifact["model"] = model_info
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f)


def _run_detection_with_session(
    video_path: str,
    output_json_path: str,
    session: Any,
    polygon: np.ndarray,
    cfg: BallDetectStepConfig,
    model_info: dict | None = None,
) -> int:
    """Sync helper: detect against a pre-built session, write the candidates/2 artifact."""
    cands, info = detect_video_candidates(
        Path(video_path),
        session,
        polygon,
        stride=cfg.detect_frame_interval,
        box_format=cfg.box_format,
        ball_class=cfg.ball_class,
        top_k=cfg.detect_top_k,
        threshold=cfg.detect_confidence,
        min_distance=cfg.detect_min_distance,
        tile_w=cfg.detect_tile_w,
        overlap=cfg.detect_overlap,
        far_margin=cfg.detect_far_margin,
        boundary_margin=cfg.detect_boundary_margin,
        target_width=cfg.detect_target_width,
    )
    artifact = {
        # candidates/2: rows are (x, y, score, size_px) — size feeds the
        # tracker's size-continuity term + selector size features. ball_select
        # accepts candidates/1 3-tuples too (older artifacts on disk).
        "schema": "candidates/2",
        "stride": cfg.detect_frame_interval,
        "src_w": info["src_w"],
        "src_h": info["src_h"],
        "fps": info["fps"],
        "n_frames": info["n_frames"],
        "frames": {str(g): rows for g, rows in sorted(cands.items())},
    }
    if model_info:
        artifact["model"] = model_info
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f)
    return len(cands)


class BallDetectStep(PipelineStep[BallDetectStepConfig]):
    name = "ball_detect"
    config_model = BallDetectStepConfig
    consumes = ("input_path",)
    produces = ("detections_path",)
    runtime = "service"
    requires = ("onnxruntime", "cv2")
    resources = ("gpu",)

    async def run(self, manifest: PipelineManifest, ctx: StepContext) -> bool:
        cfg = self.config
        # input_path is the immutable source the runner binds before run().
        in_path = Path(cast(str, manifest.get("input_path")))
        detections_path = in_path.with_name("detections.json")

        polygon, found = _load_field(manifest.get("field_polygon_path"))
        if polygon is None:
            # A pipeline without field_detect (or a deleted artifact) is a
            # configuration error, not "no field": field_detect always writes
            # a polygon, the neutral full frame when it finds no field.
            raise RuntimeError("detect: missing field polygon. Run field_detect first.")
        if not found:
            await self._skip(manifest, in_path, detections_path, NO_FIELD_WARNING)
            return True

        session, model_info = await self._open_model(ctx)
        if model_input_channels(session) == 4:
            from video_grouper.inference.world_geometry import build_field_geometry

            if not build_field_geometry(polygon).valid:
                await self._skip(
                    manifest, in_path, detections_path, NO_GEOMETRY_WARNING, model_info
                )
                return True

        count = await asyncio.to_thread(
            _run_detection_with_session,
            str(in_path),
            str(detections_path),
            session,
            polygon,
            cfg,
            model_info,
        )
        logger.info("detect: wrote %d candidate frames to %s", count, detections_path)
        manifest.put("detections_path", str(detections_path))
        return True

    async def _skip(
        self,
        manifest: PipelineManifest,
        in_path: Path,
        detections_path: Path,
        reason: str,
        model_info: dict | None = None,
    ) -> None:
        """Write the empty result and say why: finding no ball is a valid result."""
        await asyncio.to_thread(
            _write_empty_candidates,
            str(in_path),
            str(detections_path),
            self.config,
            reason,
            model_info,
        )
        logger.warning("detect: %s; wrote an empty %s", reason, detections_path)
        manifest.warn(reason)
        manifest.put("detections_path", str(detections_path))

    async def _open_model(self, ctx: StepContext) -> tuple[Any, dict]:
        """Pick the model source and open it -> (session, artifact ``model`` info)."""
        cfg = self.config
        if cfg.model_path:
            use_gpu = cfg.device.startswith(("cuda", "gpu"))
            path = Path(cfg.model_path).resolve()
            session = await asyncio.to_thread(create_session, path, use_gpu)
            selector = embedded_selector(session)
            digest = selector_digest(selector) if selector is not None else None
            if selector is not None:
                ctx.model_payloads[f"sha256:{digest}"] = selector
            return session, {
                "source": "path",
                "path": str(path),
                "selector_sha256": digest,
            }

        model_key = cfg.model_key or DEFAULT_MODEL_KEY
        loaded = await asyncio.to_thread(
            acquire_licensed_model,
            self.name,
            model_key,
            cfg.detect_channel,
            cfg.detect_pipeline_version,
            ctx,
        )

        selector = embedded_selector(loaded.session)
        if selector is not None:
            ctx.model_payloads[payload_key(model_key, loaded.version)] = selector
        return loaded.session, {
            "source": "licensed",
            "has_selector": selector is not None,
            "key": model_key,
            "version": loaded.version,
            "channel": cfg.detect_channel,
            "pipeline_version": cfg.detect_pipeline_version,
        }


register_step(BallDetectStep.name, BallDetectStep, BallDetectStepConfig)
