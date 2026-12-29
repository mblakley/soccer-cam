"""Measure source-clock camera shake without rewriting or re-encoding the input."""

import asyncio
import logging
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from fractions import Fraction
from hashlib import file_digest
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from pydantic import BaseModel, ValidationError

from video_grouper.inference.world_geometry import polygon_sha256
from video_grouper.pipeline import register_step
from video_grouper.pipeline.base import PipelineStep, StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps.render_motion import RenderMotion
from video_grouper.utils.intel_video import IntelContainer
from video_grouper.utils.video_rotation import refuse_rotated

if TYPE_CHECKING:
    from av.video.frame import VideoFrame

logger = logging.getLogger(__name__)

type StabilizationStrength = Literal["light", "standard", "heavy", "extreme"]
SHARED_MOTION_KEY = "shared_render_motion_path"
MOTION_WORKERS = 3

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


class SharedMotion(BaseModel):
    """A completed analysis measured while the detector owned the source decode."""

    format: Literal["shared_render_motion/1"] = "shared_render_motion/1"
    config: MotionAnalysisConfig
    polygon_sha256: str
    motion: RenderMotion

    def write(self, path: Path) -> None:
        _write_atomic(path, self.model_dump_json())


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


def _matchable(side: int, scale: float) -> int:
    """The largest patch side up to ``side`` that matches without a half-pixel error at ``scale``.

    ``cv2.phaseCorrelate`` pads each side to a fast size. When that is an odd number, it reports a
    shift of half a pixel for a picture matched with itself: 1300 px at half size is 650, padded to
    675."""
    import cv2

    while side > 1 and cv2.getOptimalDFTSize(round(side * scale)) % 2:
        side -= 1
    return side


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


class MotionEstimator:
    """The native-frame estimator shared by standalone and detector decodes."""

    def __init__(
        self,
        polygon: np.ndarray | None,
        cfg: MotionAnalysisConfig,
        source_name: str,
        *,
        phase_workers: int = 1,
    ) -> None:
        if (
            polygon is None
            or polygon.shape != (10, 2)
            or not np.isfinite(polygon).all()
        ):
            raise ValueError("motion analysis: a valid field outline is required")
        self.polygon = polygon
        self.config = cfg
        self.source_name = source_name
        self.points: list[int] = []
        self.deltas: list[tuple[float, float, float, float]] = []
        self.scale = 0.5 if cfg.stabilization_strength == "light" else 1.0
        self.previous: list[np.ndarray] = []
        self.size = (0, 0)
        self.time_base: Fraction | None = None
        self._phase_pool = (
            ThreadPoolExecutor(max_workers=phase_workers, thread_name_prefix="motion")
            if phase_workers > 1
            else None
        )

    def close(self) -> None:
        if self._phase_pool is not None:
            self._phase_pool.shutdown(cancel_futures=True)

    def _set_geometry(
        self, width: int, height: int, time_base: Fraction | None
    ) -> None:
        if time_base is None or width < 64 or height < 48:
            raise ValueError("motion analysis: invalid stream geometry or time base")
        self.size = width, height
        self.time_base = time_base
        self.regions = [
            (y, x, _matchable(h, self.scale), _matchable(w, self.scale))
            for y, x, h, w in _regions(width, height, self.polygon)
        ]
        self.centers = np.asarray(
            [(x + w / 2.0, y + h / 2.0) for y, x, h, w in self.regions],
            dtype=np.float32,
        )

    def consume(self, frame: "VideoFrame", index: int) -> None:
        import cv2

        refuse_rotated(frame, self.source_name)
        if self.time_base is None:
            self._set_geometry(frame.width, frame.height, frame.time_base)
        if (
            index != len(self.points)
            or frame.pts is None
            or frame.time_base != self.time_base
            or (self.points and frame.pts <= self.points[-1])
            or (frame.width, frame.height) != self.size
        ):
            raise ValueError(
                "motion analysis: changing geometry or invalid frame clock"
            )
        self.points.append(frame.pts)
        rgb = frame.to_ndarray(format="rgb24")
        current = [
            cv2.cvtColor(rgb[y : y + h, x : x + w], cv2.COLOR_RGB2GRAY).astype(
                np.float32
            )
            for y, x, h, w in self.regions
        ]
        if self.scale < 1.0:
            current = [
                cv2.resize(
                    patch,
                    None,
                    fx=self.scale,
                    fy=self.scale,
                    interpolation=cv2.INTER_AREA,
                ).astype(np.float32, copy=False)
                for patch in current
            ]
        self.deltas.append(self._delta(current))
        self.previous = current

    def _delta(self, current: list[np.ndarray]) -> tuple[float, float, float, float]:
        import cv2

        if self.previous:
            vectors, valid = [], []
            # At most one frame pair is queued. Preserve region order for the fit.
            correlations = (
                self._phase_pool.map(cv2.phaseCorrelate, self.previous, current)
                if self._phase_pool is not None
                else (
                    cv2.phaseCorrelate(old, new)
                    for old, new in zip(self.previous, current, strict=True)
                )
            )
            for shift, response in correlations:
                vectors.append((shift[0] / self.scale, shift[1] / self.scale))
                valid.append(response >= 0.05 and bool(np.isfinite(shift).all()))
            if sum(valid) >= 3:
                mask = np.asarray(valid, dtype=np.bool_)
                original = self.centers[mask]
                moved = original + np.asarray(vectors, dtype=np.float32)[mask]
                matrix, inliers = cv2.estimateAffinePartial2D(
                    original, moved, method=cv2.RANSAC, ransacReprojThreshold=2.0
                )
                if matrix is not None and inliers is not None and inliers.sum() >= 3:
                    a, b = float(matrix[0, 0]), float(matrix[1, 0])
                    if 0.9 <= math.hypot(a, b) <= 1.1:
                        return (
                            float(matrix[0, 2]),
                            float(matrix[1, 2]),
                            math.atan2(b, a),
                            math.log(math.hypot(a, b)),
                        )
        return (0.0, 0.0, 0.0, 0.0)

    def finish(self, digest: str) -> RenderMotion:
        time_base = self.time_base
        if not self.points or time_base is None:
            raise ValueError("motion analysis: source contains no decoded video frames")
        seconds = (np.asarray(self.points) - self.points[0]) * float(time_base)
        translation, rotation, scale, smooth_seconds = _PRESETS[
            self.config.stabilization_strength
        ]
        translation *= self.size[0] / 7680
        limits = np.asarray([translation, translation, math.radians(rotation), scale])
        residual = _smooth_residual(
            seconds, np.cumsum(self.deltas, axis=0), limits, smooth_seconds
        )
        # The fitted residual is already the destination-to-source correction.
        frames = []
        for pts, (x, y, angle, log_scale) in zip(self.points, residual, strict=True):
            a = math.exp(log_scale) * math.cos(angle)
            b = math.exp(log_scale) * math.sin(angle)
            frames.append({"pts": pts, "sampling_affine": ((a, -b, x), (b, a, y))})
        return RenderMotion.model_validate(
            {
                "format": "render_motion/1",
                "input_sha256": digest,
                "source_size": self.size,
                "time_base": (time_base.numerator, time_base.denominator),
                "safe_inset": (0, 0),
                "frames": frames,
            }
        )


def analyze_motion(
    input_path: Path,
    field_path: Path,
    cfg: MotionAnalysisConfig,
    *,
    workers: int = MOTION_WORKERS,
    hardware_decode: bool = True,
) -> RenderMotion:
    """Decode every frame once, recording the measured clock with each correction.

    With ``hardware_decode`` an Intel graphics chip or a Mac's video decoder decodes
    where there is one. A chip that fails in the middle costs the time spent: the CPU starts again."""
    import av

    from video_grouper.inference.ball_detector import (
        HARDWARE_DECODER,
        ChipDecodeError,
        HardwareBgr,
        hardware_bgr_for,
    )
    from video_grouper.pipeline.steps.render import _load_field

    # The decoder reads the very bytes named by the digest, even after a path replacement.
    with input_path.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()

        def open_source() -> Any:
            source.seek(0)
            return av.open(source, mode="r")

        def open_chip() -> Any:
            if sys.platform != "darwin":
                return IntelContainer(open_source())
            from av.codec.hwaccel import HWAccel

            source.seek(0)
            apple = HWAccel(HARDWARE_DECODER, allow_software_fallback=False)
            return av.open(source, mode="r", hwaccel=apple)

        def measure(chip: HardwareBgr | None) -> RenderMotion:
            with (
                closing(
                    MotionEstimator(
                        _load_field(str(field_path)),
                        cfg,
                        str(input_path),
                        phase_workers=workers,
                    )
                ) as estimator,
                closing(open_source() if chip is None else open_chip()) as media,
            ):
                stream = media.streams.video[0]
                if chip is None and workers > 1:
                    stream.thread_type = "AUTO"
                    stream.thread_count = workers
                estimator._set_geometry(stream.width, stream.height, stream.time_base)
                for index, frame in enumerate(media.decode(video=0)):
                    # The chip's picture, repacked, is exactly the CPU's.
                    estimator.consume(chip.picture(frame) if chip else frame, index)
            return estimator.finish(digest)

        chip = hardware_bgr_for(open_source, open_chip) if hardware_decode else None
        if chip is not None:
            try:
                return measure(chip)
            except (av.FFmpegError, OSError, ChipDecodeError) as exc:
                logger.warning(
                    "motion analysis: the graphics chip failed (%s); "
                    "starting again on the CPU",
                    exc,
                )
        return measure(None)


def _write_atomic(path: Path, payload: str) -> None:
    staged = path.with_name(f".{path.name}.tmp")
    staged.write_text(payload, encoding="utf-8")
    staged.replace(path)


def _use_shared_or_analyze(
    source: Path, field: Path, cfg: MotionAnalysisConfig, shared_path: str | None
) -> RenderMotion:
    if shared_path is not None:
        from video_grouper.pipeline.steps.render import _load_field

        try:
            shared = SharedMotion.model_validate_json(Path(shared_path).read_bytes())
        except (OSError, ValidationError) as exc:
            logger.info("motion analysis: unable to load shared track: %s", exc)
        else:
            polygon = _load_field(str(field))
            if (
                shared.config == cfg
                and polygon is not None
                and shared.polygon_sha256 == polygon_sha256(polygon)
            ):
                with source.open("rb") as media:
                    digest = file_digest(media, "sha256").hexdigest()
                if shared.motion.input_sha256 == digest:
                    logger.info(
                        "motion analysis: reused source frames decoded by ball detection"
                    )
                    return shared.motion
            logger.info("motion analysis: shared track does not match this input")
    return analyze_motion(source, field, cfg)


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
        motion = await asyncio.to_thread(
            _use_shared_or_analyze,
            source,
            field,
            self.config,
            manifest.get(SHARED_MOTION_KEY),
        )
        out_path = ctx.group_dir / "render-motion.json"
        # A sibling file, never a folder: the upload finds the recording's
        # videos as the group folder's only subfolder.
        _write_atomic(out_path, motion.model_dump_json())
        manifest.put("render_motion_path", str(out_path))
        return True


register_step(MotionAnalysisStep.name, MotionAnalysisStep, MotionAnalysisConfig)
