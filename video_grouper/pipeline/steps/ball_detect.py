"""Detection step — run the selected ball detector on the video.

Wraps :mod:`video_grouper.inference.ball_detector`. Reads ``input_path`` (+ the
``field_detect`` step's polygon), writes a ``candidates/2`` artifact next to it,
and records ``detections_path``. Detection is the expensive step, so it emits the
top-scoring candidates per sampled frame above a low score floor — game-ball
SELECTION happens cheaply downstream in the ``ball_select`` step, where it can be
re-tuned without re-running detection.

Model source, in order of precedence:

1. **Local / bring-your-own:** ``model_path`` loads a plaintext .onnx from disk.
   No account required. Always wins.
2. **Licensed:** an explicit ``model_key`` always asks the signed-in
   entitlements provider for a licence and decrypts the artifact in memory (the
   tier is resolved server-side). With no ``model_key``, a signed-in install
   asks for :data:`DEFAULT_MODEL_KEY` and uses it only when the licence is
   *premium*; nothing is downloaded otherwise.
3. **Public model:** the openly licensed model published with soccer-cam
   (``public_model_url`` + its pinned ``public_model_sha256``), downloaded once,
   verified, cached and loaded as plaintext. No account required. Used when no
   account is signed in or the account has no premium model. Set
   ``public_model_url`` empty to turn it off.

Any other licensing failure (network, signature, download, decrypt) stops the
step rather than silently running a different model.

The artifact records where the model came from (``model``), so ``ball_select``
can find the selector that ships inside the same model version.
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

# The openly licensed default model: a soccer-cam release asset, pinned by hash.
# The release carries the model's licence text and provenance notes.
PUBLIC_MODEL_URL = (
    "https://github.com/mblakley/soccer-cam/releases/download/"
    "public-model-v0.1.0/model.onnx"
)
PUBLIC_MODEL_SHA256 = "07c0b25cd7f22c31b64d20d5d0567487fe735fafc8958271703718c14de58423"


class BallDetectStepConfig(BaseModel):
    # Sources, in precedence order (see the module docstring):
    #   model_path: load a plaintext .onnx from disk (community / bring-your-own)
    #   model_key:  always use the licensed model with this key
    #   (neither):  premium licence if the signed-in account has one, else the
    #               public model below
    model_key: str | None = None
    model_path: str | None = None
    # The public model; set public_model_url to "" to disable it.
    public_model_url: str | None = PUBLIC_MODEL_URL
    public_model_sha256: str | None = PUBLIC_MODEL_SHA256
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


def _load_polygon(path: str | None) -> np.ndarray | None:
    if not path:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.warning("detect: field polygon %s unusable (%s)", path, e)
        return None
    poly = payload.get("polygon")
    if not poly or len(poly) < 3:
        return None
    return np.asarray(poly, float)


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

        polygon = _load_polygon(manifest.get("field_polygon_path"))
        if polygon is None:
            raise RuntimeError("detect: missing field polygon. Run field_detect first.")

        session, model_info = await self._open_model(ctx)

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

        if cfg.model_key:
            loaded = await asyncio.to_thread(
                acquire_licensed_model,
                self.name,
                cfg.model_key,
                cfg.detect_channel,
                cfg.detect_pipeline_version,
                ctx,
            )
            return self._licensed(cfg.model_key, loaded, ctx)

        loaded = await asyncio.to_thread(self._premium_if_entitled, ctx)
        if loaded is not None:
            return self._licensed(DEFAULT_MODEL_KEY, loaded, ctx)

        if not cfg.public_model_url:
            raise RuntimeError(
                "detect: no model available. Sign in to an account with a licensed "
                "model, set model_path to a local .onnx, or set public_model_url."
            )
        return await self._open_public_model(ctx)

    def _premium_if_entitled(self, ctx: StepContext) -> Any:
        """The premium licensed model if a signed-in account has one, else None.

        Runs in a worker thread: asking the provider whether it is signed in can
        block. Only "no premium model here" returns None; every other licensing
        failure propagates.
        """
        from video_grouper.ball_tracking.secure_loader import NoEntitledModelError

        cfg = self.config
        entitlements = ctx.entitlements
        if entitlements is None or not entitlements.available:
            return None
        try:
            return acquire_licensed_model(
                self.name,
                DEFAULT_MODEL_KEY,
                cfg.detect_channel,
                cfg.detect_pipeline_version,
                ctx,
                {"premium"},
            )
        except NoEntitledModelError as exc:
            if not cfg.public_model_url:
                raise
            logger.info("detect: no premium model (%s); using the public model", exc)
            return None

    async def _open_public_model(self, ctx: StepContext) -> tuple[Any, dict]:
        from video_grouper.ball_tracking.model_cache import (
            ModelCache,
            cache_dir,
            fetch_public_model,
            normalize_sha256,
        )

        cfg = self.config
        url = cfg.public_model_url
        sha = normalize_sha256(cfg.public_model_sha256)
        if not url:
            raise RuntimeError("detect: public_model_url is not set")
        if sha is None:
            raise RuntimeError(
                "detect: public_model_url needs public_model_sha256 (64 hex "
                "characters); an unpinned download is never loaded."
            )
        path = await asyncio.to_thread(
            fetch_public_model,
            url,
            sha,
            ModelCache(cache_dir(ctx.storage_path)),
        )
        use_gpu = cfg.device.startswith(("cuda", "gpu"))
        session = await asyncio.to_thread(create_session, path, use_gpu)
        selector = embedded_selector(session)
        digest = selector_digest(selector) if selector is not None else None
        if selector is not None:
            ctx.model_payloads[f"sha256:{digest}"] = selector
        logger.info("detect: public model %s", sha[:12])
        # Recorded as a local file: ball_select reopens it from the cache by path.
        return session, {
            "source": "path",
            "path": str(path),
            "selector_sha256": digest,
            "public_sha256": sha,
        }

    def _licensed(
        self, model_key: str, loaded: Any, ctx: StepContext
    ) -> tuple[Any, dict]:
        cfg = self.config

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
