"""Measure source-clock camera shake without rewriting or re-encoding the input."""

import asyncio
import math
from contextlib import ExitStack
from hashlib import file_digest
from pathlib import Path
from typing import Literal, cast

import numpy as np
from pydantic import BaseModel

from video_grouper.pipeline import register_step
from video_grouper.pipeline.base import PipelineStep, StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps.render_motion import RenderMotion
from video_grouper.utils.video_rotation import refuse_rotated

type StabilizationStrength = Literal["light", "standard", "heavy", "extreme"]

# Translation at 7680-wide source, rotation in degrees, log-scale, and smoothing seconds.
_PRESETS = {
    "light": (30.0, 0.5, 0.003, 0.40),
    "standard": (60.0, 1.0, 0.005, 0.40),
    "heavy": (80.0, 1.5, 0.005, 0.60),
    "extreme": (100.0, 2.5, 0.008, 0.80),
}


class MotionAnalysisConfig(BaseModel):
    stabilization_strength: StabilizationStrength = "standard"
    # Included in the pipeline fingerprint to give a new request its own analysis.
    request_key: str | None = None


def _regions(width: int, height: int, polygon: np.ndarray):
    """Sample treeline, field and foreground across the source panorama."""
    roi_h = min(280, height // 3)
    roi_w = min(1300, width // 2)
    top, bottom = polygon[:, 1].min(), polygon[:, 1].max()
    rows = (top - roi_h + 50, top + (bottom - top) * 0.35, bottom + 100)
    return [
        (
            min(max(0, int(y)), height - roi_h),
            int(width * column),
            roi_h,
            min(roi_w, width - int(width * column)),
        )
        for y in rows
        for column in (0.19, 0.42, 0.69)
    ]


def _smooth_residual(
    timestamps: np.ndarray, path: np.ndarray, budgets: np.ndarray, smooth_seconds: float
):
    """Use a finite, symmetric filter over source seconds, then bound its corrections."""
    offsets = np.linspace(-2.5, 2.5, 21) * smooth_seconds
    weights = np.exp(-0.5 * (offsets / smooth_seconds) ** 2)
    weights /= weights.sum()
    smoothed = np.zeros_like(path)
    for offset, weight in zip(offsets, weights, strict=True):
        for axis in range(path.shape[1]):
            smoothed[:, axis] += weight * np.interp(
                timestamps + offset, timestamps, path[:, axis]
            )
    return np.clip(path - smoothed, -budgets, budgets)


def analyze_motion(
    input_path: Path, field_path: Path, cfg: MotionAnalysisConfig
) -> RenderMotion:
    """Decode every frame once, recording the measured clock with each correction."""
    import av
    import cv2

    from video_grouper.pipeline.steps.render import _load_field

    polygon = _load_field(str(field_path))
    if polygon is None or polygon.shape != (10, 2) or not np.isfinite(polygon).all():
        raise ValueError("motion analysis: a valid field outline is required")

    points: list[int] = []
    deltas: list[tuple[float, float, float, float]] = []
    sample_scale = 0.5 if cfg.stabilization_strength == "light" else 1.0
    # Hashed and decoded through one open file: the corrections are measured
    # on the very bytes the digest names, even if the path is replaced.
    with input_path.open("rb") as source, ExitStack() as stack:
        digest = file_digest(source, "sha256").hexdigest()
        source.seek(0)
        media = stack.enter_context(av.open(source, mode="r"))
        stream = media.streams.video[0]
        width, height = stream.width, stream.height
        time_base = stream.time_base
        if time_base is None or width < 64 or height < 48:
            raise ValueError("motion analysis: invalid stream geometry or time base")
        regions = _regions(width, height, polygon)
        centers = np.asarray(
            [(x + w / 2.0, y + h / 2.0) for y, x, h, w in regions], dtype=np.float32
        )
        previous: list[np.ndarray] = []
        for frame in media.decode(stream):
            refuse_rotated(frame, str(input_path))
            if (
                frame.pts is None
                or frame.time_base != time_base
                or (points and frame.pts <= points[-1])
                or (frame.width, frame.height) != (width, height)
            ):
                raise ValueError(
                    "motion analysis: changing geometry or invalid frame clock"
                )
            points.append(frame.pts)
            rgb = frame.to_ndarray(format="rgb24")
            current = [
                cv2.cvtColor(rgb[y : y + h, x : x + w], cv2.COLOR_RGB2GRAY).astype(
                    np.float32
                )
                for y, x, h, w in regions
            ]
            if sample_scale < 1.0:
                current = [
                    cv2.resize(
                        patch,
                        None,
                        fx=sample_scale,
                        fy=sample_scale,
                        interpolation=cv2.INTER_AREA,
                    ).astype(np.float32, copy=False)
                    for patch in current
                ]
            delta = (0.0, 0.0, 0.0, 0.0)
            if previous:
                vectors, valid = [], []
                for old, new in zip(previous, current, strict=True):
                    shift, response = cv2.phaseCorrelate(old, new)
                    vectors.append((shift[0] / sample_scale, shift[1] / sample_scale))
                    valid.append(response >= 0.05 and bool(np.isfinite(shift).all()))
                if sum(valid) >= 3:
                    mask = np.asarray(valid, dtype=np.bool_)
                    original = centers[mask]
                    moved = original + np.asarray(vectors, dtype=np.float32)[mask]
                    matrix, inliers = cv2.estimateAffinePartial2D(
                        original, moved, method=cv2.RANSAC, ransacReprojThreshold=2.0
                    )
                    if (
                        matrix is not None
                        and inliers is not None
                        and inliers.sum() >= 3
                    ):
                        a, b = float(matrix[0, 0]), float(matrix[1, 0])
                        if 0.9 <= math.hypot(a, b) <= 1.1:
                            delta = (
                                float(matrix[0, 2]),
                                float(matrix[1, 2]),
                                math.atan2(b, a),
                                math.log(math.hypot(a, b)),
                            )
            deltas.append(delta)
            previous = current
    if not points:
        raise ValueError("motion analysis: source contains no decoded video frames")

    seconds = (np.asarray(points) - points[0]) * float(time_base)
    translation, rotation, scale, smooth_seconds = _PRESETS[cfg.stabilization_strength]
    translation *= width / 7680
    limits = np.asarray([translation, translation, math.radians(rotation), scale])
    residual = _smooth_residual(
        seconds, np.cumsum(deltas, axis=0), limits, smooth_seconds
    )
    # The fit maps earlier positions to the current positions. The residual is
    # therefore already the destination-to-source sampling correction.
    frames = []
    for pts, (x, y, angle, log_scale) in zip(points, residual, strict=True):
        a = math.exp(log_scale) * math.cos(angle)
        b = math.exp(log_scale) * math.sin(angle)
        frames.append({"pts": pts, "sampling_affine": ((a, -b, x), (b, a, y))})
    return RenderMotion.model_validate(
        {
            "format": "render_motion/1",
            "input_sha256": digest,
            "source_size": (width, height),
            "time_base": (time_base.numerator, time_base.denominator),
            "safe_inset": (0, 0),
            "frames": frames,
        }
    )


class MotionAnalysisStep(PipelineStep[MotionAnalysisConfig]):
    name = "motion_analysis"
    config_model = MotionAnalysisConfig
    consumes = ("input_path", "field_polygon_path")
    produces = ("render_motion_path",)
    requires = ("av", "cv2")
    runtime = "service"
    resources = ("ram_heavy",)

    async def run(self, manifest: PipelineManifest, ctx: StepContext) -> bool:
        source = Path(cast(str, manifest.get("input_path")))
        field = Path(cast(str, manifest.get("field_polygon_path")))
        motion = await asyncio.to_thread(analyze_motion, source, field, self.config)
        out_path = ctx.group_dir / "render-motion.json"
        # A sibling file, never a folder: the upload finds the recording's
        # videos as the group folder's only subfolder.
        staged = out_path.with_name(f".{out_path.name}.tmp")
        staged.write_text(motion.model_dump_json(), encoding="utf-8")
        staged.replace(out_path)
        manifest.put("render_motion_path", str(out_path))
        return True


register_step(MotionAnalysisStep.name, MotionAnalysisStep, MotionAnalysisConfig)
