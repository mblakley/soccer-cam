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
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import Callable
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Any, cast

import numpy as np
from pydantic import BaseModel, Field

from video_grouper.inference import execution_report

# Top-level import: pulls in onnxruntime. In a bundle without the inference
# stack (e.g. the tray bundle) importing this module fails, and register_steps'
# try/except simply omits the step — which is the intended behaviour.
from video_grouper.inference.ball_detector import (
    BoxFormat,
    create_session,
    detect_video_candidates,
    discard_placement_trace,
    execution_status,
    node_placement,
    placement_session_options,
)
from video_grouper.inference.world_geometry import polygon_sha256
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
    # Inference runs every Nth source frame. Every frame is still decoded, but
    # only the frames the detector reads are converted to BGR: the heatmap
    # detector stacks each sampled frame with the 2 before it, so at stride 4
    # it reads 3 of every 4; a box detector reads 1. Stride 4 (0.2s @ 20fps),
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
    # Decoder frame threads for detection. 0 = automatic: decode ahead with 8
    # threads when inference runs on a GPU, serially on the CPU (where decoding
    # ahead slows the PC's other apps). N > 0 decodes ahead with N threads.
    decode_threads: int = Field(default=0, ge=0)
    # The runner uses this to distinguish a new requested detector pass from a resume.
    reprocess_key: str | None = None
    reuse_raw_detections: bool = False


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


#: Settings that change where or how fast detection runs, not what it finds.
_RUN_ONLY_SETTINGS = frozenset(
    {"reprocess_key", "reuse_raw_detections", "decode_threads", "device"}
)


def _detector_sha256(cfg: BallDetectStepConfig) -> str:
    """Fingerprint the detection settings a cached result was made with."""
    settings = cfg.model_dump(mode="json", exclude=set(_RUN_ONLY_SETTINGS))
    return sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def _model_identity(info: Any) -> dict | None:
    """Which model made a set of candidates: a licensed model's key and
    version, or a local model file's SHA-256. None when that is unknown."""
    if not isinstance(info, dict):
        return None
    if info.get("source") == "licensed" and info.get("key") and info.get("version"):
        return {"source": "licensed", "key": info["key"], "version": info["version"]}
    if info.get("source") == "path" and info.get("sha256"):
        return {"source": "path", "sha256": info["sha256"]}
    return None


def _matches_cached_input(
    detections: Path,
    source: Path,
    polygon: np.ndarray,
    cfg: BallDetectStepConfig,
    model_info: dict | None,
) -> bool:
    """Reuse candidates only from the same source bytes, field outline,
    detection settings and model version (*model_info*: the model this run
    opened); anything else is replaced by a normal detector run."""
    try:
        raw = json.loads(detections.read_bytes())
        if not isinstance(raw, dict) or raw.get("schema") not in {
            "candidates/1",
            "candidates/2",
        }:
            return False
        binding = raw.get("input_binding")
        if (
            not isinstance(binding, dict)
            or binding.get("polygon_sha256") != polygon_sha256(polygon)
            or binding.get("detector_sha256") != _detector_sha256(cfg)
            or not isinstance(raw.get("frames"), dict)
            or not raw["frames"]
        ):
            return False
        current = _model_identity(model_info)
        if current is None or _model_identity(raw.get("model")) != current:
            return False
        with source.open("rb") as media:
            return (
                binding.get("video_sha256") == file_digest(media, "sha256").hexdigest()
            )
    except (OSError, ValueError):
        return False


def _file_sha256(path: Path) -> str | None:
    try:
        with path.open("rb") as model:
            return file_digest(model, "sha256").hexdigest()
    except OSError:
        return None  # unknown: its candidates are never reused


def _run_detection_with_session(
    video_path: str,
    output_json_path: str,
    session: Any,
    polygon: np.ndarray,
    cfg: BallDetectStepConfig,
    model_info: dict | None = None,
    use_gpu: bool = True,
    on_status: Callable[[dict], None] | None = None,
) -> int:
    """Sync helper: detect against a pre-built session, write the candidates/2 artifact.

    Where the model runs is checked during the run, not only at the end. After
    the first inferred frame the session's profiling trace gives the provider of
    every node (:func:`node_placement`), so a GPU that was dropped, or that runs
    nothing, is reported minutes into a run that may take a day. Every 100th
    inferred frame and after the run the providers are checked again: a GPU
    provider that fails during the run is replaced by CPU. The first result and
    any change go to ``on_status``; the final one always does, and also goes into
    ``model_info["execution"]`` (and the artifact) with the measured
    ``seconds_per_detected_frame``.
    """
    placement: dict | None = None
    reported: bool | None = None  # gpu_fallback as last sent to on_status

    def progress(n_sampled: int, seconds: float) -> None:
        nonlocal placement, reported
        if n_sampled == 1:
            placement = node_placement(session)
        status = execution_status(session, use_gpu, placement)
        if status["providers"] is None or status["gpu_fallback"] == reported:
            return
        reported = status["gpu_fallback"]
        status["seconds_per_detected_frame"] = round(seconds, 3)
        _log_status(status)
        if on_status is not None:
            on_status(status)

    try:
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
            decode_threads=cfg.decode_threads,
            bind_input=True,
            on_progress=progress,
        )
    finally:
        node_placement(session)  # ends profiling + deletes its trace if not read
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
        # How much of the video's timing was estimated (damaged camera files).
        "timing": info["timing"],
        "frames": {str(g): rows for g, rows in sorted(cands.items())},
    }
    if binding := info.get("input_binding"):
        artifact["input_binding"] = binding | {"detector_sha256": _detector_sha256(cfg)}
    status = execution_status(session, use_gpu, placement)
    status["seconds_per_detected_frame"] = info.get("seconds_per_detected_frame")
    _log_status(status)
    if status["providers"] is not None:
        if model_info is not None:
            model_info["execution"] = status
        if on_status is not None:
            on_status(status)
    if model_info:
        artifact["model"] = model_info
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f)
    return len(cands)


def _log_status(status: dict) -> None:
    if status["gpu_fallback"]:
        logger.warning("detect: %s", status["warning"])
    elif status.get("placement"):
        logger.info(
            "detect: running on %s (nodes per provider %s)",
            status["providers"],
            status["placement"]["nodes"],
        )


# One alert per cause per process: a service that processes many recordings on a
# machine whose GPU cannot run says so once, not once per game. A send that fails
# is forgotten, so a later run tries again.
_alerted: set[tuple] = set()
_alerted_lock = threading.Lock()


def _alert_key(status: dict) -> tuple:
    return (
        tuple(status.get("requested_gpu") or ()),
        tuple(status.get("providers") or ()),
        "placement" if "placement" in status and status.get("providers") else "",
    )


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
        polygon = _load_polygon(manifest.get("field_polygon_path"))
        if polygon is None:
            raise RuntimeError("detect: missing field polygon. Run field_detect first.")

        # The licensed loader always asks for an available GPU provider; where the
        # nodes run is only worth checking when a GPU was asked for.
        use_gpu = bool(not cfg.model_path or cfg.device.startswith(("cuda", "gpu")))
        opts = placement_session_options() if use_gpu else None
        try:
            # Opened first even to reuse candidates: which model version runs now
            # is known only once it is opened, and only candidates from that same
            # version may be reused.
            session, model_info = await self._open_model(ctx, opts)
            if cfg.reuse_raw_detections:
                detections = in_path.with_name("detections.json")
                if await asyncio.to_thread(
                    _matches_cached_input,
                    detections,
                    in_path,
                    polygon,
                    cfg,
                    model_info,
                ):
                    manifest.put("detections_path", str(detections))
                    logger.info(
                        "detect: reused raw candidates bound to %s", in_path.name
                    )
                    return True
                logger.info(
                    "detect: no candidates bound to the current source, field, "
                    "settings and model version; redetecting"
                )
            return await self._detect(
                manifest, ctx, in_path, polygon, use_gpu, session, model_info
            )
        finally:
            discard_placement_trace(opts)

    async def _detect(
        self,
        manifest: PipelineManifest,
        ctx: StepContext,
        in_path: Path,
        polygon: np.ndarray,
        use_gpu: bool,
        session: Any,
        model_info: dict,
    ) -> bool:
        cfg = self.config
        detections_path = in_path.with_name("detections.json")

        loop = asyncio.get_running_loop()
        recording = ctx.group_dir.name

        def on_status(status: dict) -> None:
            # Runs in the detection thread.
            execution_report.record(ctx.storage_path, status, recording)
            if not status["gpu_fallback"] or ctx.notify is None:
                return
            key = _alert_key(status)
            with _alerted_lock:
                if key in _alerted:
                    return
                _alerted.add(key)
            asyncio.run_coroutine_threadsafe(
                _send_alert(ctx, status, recording, key), loop
            )

        count = await asyncio.to_thread(
            _run_detection_with_session,
            str(in_path),
            str(detections_path),
            session,
            polygon,
            cfg,
            model_info,
            use_gpu,
            on_status,
        )
        logger.info("detect: wrote %d candidate frames to %s", count, detections_path)
        manifest.put("detections_path", str(detections_path))
        return True

    async def _open_model(self, ctx: StepContext, opts: Any = None) -> tuple[Any, dict]:
        """Pick the model source and open it -> (session, artifact ``model`` info).

        ``opts`` are the session options (``None`` = onnxruntime's defaults).
        """
        cfg = self.config
        if cfg.model_path:
            use_gpu = cfg.device.startswith(("cuda", "gpu"))
            path = Path(cfg.model_path).resolve()
            session = await asyncio.to_thread(
                create_session, path, use_gpu, sess_options=opts
            )
            selector = embedded_selector(session)
            digest = selector_digest(selector) if selector is not None else None
            if selector is not None:
                ctx.model_payloads[f"sha256:{digest}"] = selector
            return session, {
                "source": "path",
                "path": str(path),
                # The model file's version: candidates are reused only from it.
                "sha256": await asyncio.to_thread(_file_sha256, path),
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
            opts,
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


async def _send_alert(
    ctx: StepContext, status: dict, recording: str, key: tuple
) -> None:
    """Tell the camera manager detection is on the CPU (best-effort). A send that
    fails is forgotten, so the next run with the same cause tries again."""
    assert ctx.notify is not None
    sent = False
    try:
        sent = bool(
            await ctx.notify(
                "Ball detection is running on the CPU",
                f"{recording}: {status['warning']} The dashboard shows the details.",
            )
        )
    except Exception as e:  # noqa: BLE001 - an alert must not fail detection
        logger.warning("detect: could not send the CPU fallback alert: %s", e)
    if not sent:
        with _alerted_lock:
            _alerted.discard(key)


register_step(BallDetectStep.name, BallDetectStep, BallDetectStepConfig)
