"""Field-detect step — find the playing-field boundary polygon once per game.

Runs the in-house field-outline model (10-point boundary polygon) on a few
sampled frames and keeps the highest-confidence polygon. The field is static
for a fixed camera, so one polygon serves the whole game. Writes
``field_polygon.json`` next to the input video and records
``field_polygon_path`` in the manifest, where the downstream steps already
look for it:

- **track** drops off-field ball detections (``track_field_margin``);
- **render** derives mount tilt / leveling roll from the polygon's world-up,
  rejects off-field detections, and bounds the pan to the field's lateral
  extent.

Where the model comes from, first match wins:

1. ``model_path``: a local plaintext ``.onnx`` (community / bring-your-own).
2. ``model_key``: a licensed model from Team Tech Tools (requires sign-in).
3. The public field model (``public_model_url`` + its pinned
   ``public_model_sha256``), downloaded once, verified, cached under
   ``<storage>/model_cache`` and loaded from there. No account needed. Set
   ``public_model_url`` empty to turn it off.

Downstream heatmap detection and world geometry require a complete ten-point
outline.
"""

from __future__ import annotations

import asyncio
import json
import logging
from hashlib import file_digest, sha256
from math import isfinite
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, field_validator

# Top-level import: pulls in onnxruntime/cv2. In a bundle without the inference
# stack importing this module fails and register_steps' try/except omits the
# step — the intended behaviour (same as detect).
from video_grouper.inference.field_detector import (
    _infer_keypoints,
    aggregate_keypoints,
    build_field_polygon,
    create_field_session,
)
from video_grouper.pipeline import register_step
from video_grouper.pipeline.base import PipelineStep, StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps.licensed_model import build_secure_loader_session
from video_grouper.utils.atomic_json import write_json
from video_grouper.utils.video_rotation import refuse_rotated

logger = logging.getLogger(__name__)

# The openly published field model (GPL-3.0), pinned by sha256.
PUBLIC_MODEL_URL = (
    "https://github.com/mblakley/soccer-cam/releases/download/"
    "field-outline-v3.0.0/field_outline_v3.onnx"
)
PUBLIC_MODEL_SHA256 = "88953b77a54261c8e0b9ace8eaf35a48f67467d19a91b5489e058fbb16251203"


class FieldDetectStepConfig(BaseModel):
    # A reviewed outline in native source pixels takes precedence when configured.
    field_calibration_path: str | None = None
    field_calibration_sha256: str | None = None
    # First match wins: model_path, then model_key, then the public model.
    #   model_path: load a plaintext .onnx from disk (community / bring-your-own)
    #   model_key:  ask TTT for a licence + encrypted artifact (requires sign-in)
    model_key: str | None = None
    model_path: str | None = None
    # The public model; set public_model_url to "" to disable it.
    public_model_url: str = PUBLIC_MODEL_URL
    public_model_sha256: str = PUBLIC_MODEL_SHA256
    field_detect_channel: str | None = None  # canary / beta / stable
    field_detect_pipeline_version: str | None = None
    device: str = "cuda:0"
    # Per-keypoint score floor; points below it don't count as "confident".
    field_score_threshold: float = 0.5
    # Require at least this many truly-confident (>= floor) aggregated keypoints
    # before trusting the polygon.
    field_min_keypoints: int = 6
    # Frames sampled across the middle 80% of the video, aggregated per-keypoint
    # (static camera) — more frames => each keypoint is unoccluded in more of them.
    field_sample_frames: int = 12
    # Min frames a keypoint must clear the floor in to be medianed.
    field_min_confident_frames: int = 1
    # Fill never-confident keypoints (occluded near-sideline foreground) from
    # their best frame so the polygon stays complete (10 points).
    field_fallback_to_best: bool = True

    @field_validator("public_model_url", "public_model_sha256", mode="before")
    @classmethod
    def _none_is_empty(cls, value: object) -> object:
        # An explicit None is stored as "" so it survives a config save (which
        # drops None values) instead of reverting to the built-in default.
        return "" if value is None else value


def _load_calibration(
    video_path: Path, calibration_path: Path, expected_sha256: str | None
) -> dict:
    import av

    data = calibration_path.read_bytes()
    observed_sha256 = sha256(data).hexdigest()
    if expected_sha256 and observed_sha256 != expected_sha256.lower():
        raise ValueError("field_detect: reviewed calibration has changed")
    doc = json.loads(data)
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        size = [stream.width, stream.height]
    if doc.get("source_size") != size:
        raise ValueError(
            "field_detect: calibration does not match the native video size"
        )
    if input_sha256 := doc.get("input_sha256"):
        with video_path.open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != input_sha256.lower():
                raise ValueError(
                    "field_detect: calibration belongs to a different recording"
                )
    polygon = doc.get("polygon")
    if (
        not isinstance(polygon, list)
        or len(polygon) != 10
        or any(
            not isinstance(point, list)
            or len(point) != 2
            or any(type(v) not in (int, float) or not isfinite(v) for v in point)
            for point in polygon
        )
    ):
        raise ValueError(
            "field_detect: calibration must contain ten finite source-pixel points"
        )
    payload = {
        "polygon": polygon,
        "source": "reviewed",
        "calibration_sha256": observed_sha256,
        "source_size": size,
    }
    if field_size_m := doc.get("field_size_m"):
        payload["field_size_m"] = field_size_m
    return payload


def _sample_times(duration: float, n: int) -> list[float]:
    """N timestamps spread across the middle 80% of the video."""
    if duration <= 0 or n <= 1:
        return [max(duration, 0.0) / 2.0]
    lo, hi = 0.1 * duration, 0.9 * duration
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)]


def _detect_field_polygon(
    video_path: str,
    session: Any,
    score_threshold: float,
    min_keypoints: int,
    sample_frames: int,
    min_confident_frames: int = 1,
    fallback_to_best: bool = True,
) -> tuple[list[list[float]], float] | None:
    """Sample frames, aggregate keypoints per index, return (polygon, mean_score).

    The camera is fixed per game, so instead of trusting one frame we run the
    model on ``sample_frames`` frames and take each keypoint's **median** over
    the frames where it's confident (:func:`aggregate_keypoints`). A keypoint
    occluded in some frames (players / foreground spectators) is recovered from
    others, so the polygon comes out **complete (10 points)** far more often
    than any single frame. Returns ``None`` only when too few keypoints are
    truly confident across all frames (the field wasn't found).
    """
    import av

    per_frame: list[tuple[Any, Any]] = []
    container = av.open(video_path)
    try:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = container.duration / av.time_base
        else:
            duration = 0.0

        for t in _sample_times(duration, sample_frames):
            try:
                if stream.time_base:
                    container.seek(
                        int(t / stream.time_base), stream=stream, backward=True
                    )
                frame = next(container.decode(stream), None)
            except Exception as e:  # corrupt packet at this offset — skip
                logger.debug("field_detect: seek/decode failed at %.0fs: %s", t, e)
                continue
            if frame is None:
                continue
            refuse_rotated(frame, video_path)
            per_frame.append(
                _infer_keypoints(frame.to_ndarray(format="bgr24"), session)
            )
    finally:
        container.close()

    if not per_frame:
        return None
    agg = aggregate_keypoints(
        per_frame, score_threshold, min_confident_frames, fallback_to_best
    )
    confident = [kp for kp in agg if kp[2] >= score_threshold]
    if len(confident) < min_keypoints:
        logger.warning(
            "field_detect: only %d/10 keypoints cleared the floor across %d frames "
            "(< %d) — not trusting the polygon",
            len(confident),
            len(per_frame),
            min_keypoints,
        )
        return None
    polygon = build_field_polygon(agg)
    if polygon is None:
        return None
    mean_score = sum(kp[2] for kp in confident) / len(confident)
    logger.info(
        "field_detect: aggregated %d-point polygon from %d frames (%d confident kpts)",
        len(polygon),
        len(per_frame),
        len(confident),
    )
    return ([[float(x), float(y)] for x, y in polygon], mean_score)


class FieldDetectStep(PipelineStep[FieldDetectStepConfig]):
    name = "field_detect"
    config_model = FieldDetectStepConfig
    consumes = ("input_path",)
    produces = ("field_polygon_path",)
    runtime = "service"
    requires = ("onnxruntime", "cv2", "av")
    resources = ("gpu",)

    async def run(self, manifest: PipelineManifest, ctx: StepContext) -> bool:
        cfg = self.config
        in_path = Path(cast(str, manifest.get("input_path")))
        polygon_path = in_path.with_name("field_polygon.json")
        if cfg.field_calibration_path:
            payload = await asyncio.to_thread(
                _load_calibration,
                in_path,
                Path(cfg.field_calibration_path),
                cfg.field_calibration_sha256,
            )
            await asyncio.to_thread(write_json, str(polygon_path), payload)
            manifest.put("field_polygon_path", str(polygon_path))
            return True

        use_gpu = cfg.device.startswith(("cuda", "gpu"))
        if cfg.model_path:
            session = await asyncio.to_thread(
                create_field_session, Path(cfg.model_path), use_gpu
            )
            source = "model_path"
        elif cfg.model_key:
            session = await asyncio.to_thread(
                build_secure_loader_session,
                self.name,
                cfg.model_key,
                cfg.field_detect_channel,
                cfg.field_detect_pipeline_version,
                ctx,
            )
            source = "model_key"
        else:
            path = await self._fetch_public_model(ctx)
            session = await asyncio.to_thread(create_field_session, path, use_gpu)
            source = "public"

        result = await asyncio.to_thread(
            _detect_field_polygon,
            str(in_path),
            session,
            cfg.field_score_threshold,
            cfg.field_min_keypoints,
            cfg.field_sample_frames,
            cfg.field_min_confident_frames,
            cfg.field_fallback_to_best,
        )
        if result is None or len(result[0]) != 10:
            raise RuntimeError(
                "field_detect: the field-outline model could not produce the required "
                "10-point field polygon. Check the recording and field model."
            )
        polygon, mean_score = result

        payload = {
            "polygon": polygon,
            "source": source,
            "mean_score": round(mean_score, 4),
        }
        with open(polygon_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        logger.info(
            "field_detect: %d-point polygon (source=%s, mean_score=%.2f) -> %s",
            len(polygon),
            source,
            mean_score,
            polygon_path,
        )
        manifest.put("field_polygon_path", str(polygon_path))
        return True

    async def _fetch_public_model(self, ctx: StepContext) -> Path:
        """The public model's cached path, downloading and verifying it once."""
        from video_grouper.ball_tracking.model_cache import (
            ModelCache,
            cache_dir,
            fetch_public_model,
            normalize_sha256,
        )

        cfg = self.config
        url = cfg.public_model_url
        if not url:
            raise RuntimeError(
                "field_detect: no field model is configured. Set model_path to a "
                "local .onnx, set model_key for a licensed model, or set "
                "public_model_url."
            )
        sha = normalize_sha256(cfg.public_model_sha256)
        if sha is None:
            raise RuntimeError(
                "field_detect: public_model_url needs public_model_sha256 (64 hex "
                "characters); an unpinned download is never loaded."
            )
        path = await asyncio.to_thread(
            fetch_public_model,
            url,
            sha,
            ModelCache(cache_dir(ctx.storage_path)),
            "public-field",
        )
        logger.info("field_detect: public model %s", sha[:12])
        return path


register_step(FieldDetectStep.name, FieldDetectStep, FieldDetectStepConfig)
