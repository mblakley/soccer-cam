"""Measure source-clock camera shake without rewriting or re-encoding the input."""

import asyncio
import logging
import math
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from fractions import Fraction
from hashlib import file_digest
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
from pydantic import BaseModel, ValidationError

from video_grouper.inference.world_geometry import polygon_sha256
from video_grouper.pipeline import register_step
from video_grouper.pipeline.base import PipelineStep, StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps.render_motion import Affine, RenderMotion
from video_grouper.utils.video_rotation import refuse_rotated

if TYPE_CHECKING:
    from av.video.frame import VideoFrame

logger = logging.getLogger(__name__)

type StabilizationStrength = Literal["light", "standard", "heavy", "extreme"]
SHARED_MOTION_KEY = "shared_render_motion_path"
MOTION_WORKERS = 3
# 8-bit decoder layouts whose first plane is full-resolution luma.
_LUMA_FIRST_FORMATS = frozenset({"yuv420p", "yuvj420p", "nv12"})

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


def _motion_limits(strength: StabilizationStrength, width: int) -> np.ndarray:
    translation, rotation, scale, _ = _PRESETS[strength]
    translation *= width / 7680
    return np.asarray([translation, translation, math.radians(rotation), scale])


def _smoothing_kernel(smooth_seconds: float) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.linspace(-2.5, 2.5, 21) * smooth_seconds
    weights = np.exp(-0.5 * (offsets / smooth_seconds) ** 2)
    weights /= weights.sum()
    return offsets, weights


def _sampling_affine(residual: np.ndarray) -> Affine:
    # The fitted residual is already the destination-to-source correction.
    x, y, angle, log_scale = residual
    a = math.exp(log_scale) * math.cos(angle)
    b = math.exp(log_scale) * math.sin(angle)
    return ((a, -b, x), (b, a, y))


def _smooth_residual(
    timestamps: np.ndarray, path: np.ndarray, budgets: np.ndarray, smooth_seconds: float
):
    """Use a finite, symmetric filter over source seconds, then bound its corrections."""
    offsets, weights = _smoothing_kernel(smooth_seconds)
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
        native_luma: bool = False,
    ) -> None:
        if (
            polygon is None
            or polygon.shape != (10, 2)
            or not np.isfinite(polygon).all()
        ):
            raise ValueError("motion analysis: a valid field outline is required")
        self.polygon = polygon
        self.config = cfg
        self.native_luma = native_luma
        self.source_name = source_name
        self.points: list[int] = []
        self.deltas: list[tuple[float, float, float, float]] = []
        self.scale = 0.5 if cfg.stabilization_strength == "light" else 1.0
        # Fade each patch to nothing at its edges before matching. Off in the product.
        self.fade_edges = False
        self._fades: dict[tuple[int, int], np.ndarray] = {}
        self.previous: list[np.ndarray] = []
        self.responses: list[float] = []  # how well each patch of the last pair matched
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
        self.regions = _regions(width, height, self.polygon)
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
        if self.native_luma and frame.format.name in _LUMA_FIRST_FORMATS:
            # Crop the decoder's luma plane in place, respecting row padding.
            plane = frame.planes[0]
            luma = np.frombuffer(plane, np.uint8).reshape(plane.height, plane.line_size)
            current = [
                luma[y : y + h, x : x + w].astype(np.float32)
                for y, x, h, w in self.regions
            ]
        else:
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
        if self.fade_edges:
            # Not cv2's own window: it can fade its input in place, so twice in the next pair.
            current = [patch * self._fade(patch) for patch in current]
        self.deltas.append(self._delta(current))
        self.previous = current

    def _fade(self, patch: np.ndarray) -> np.ndarray:
        import cv2

        h, w = patch.shape
        if (h, w) not in self._fades:
            self._fades[h, w] = cv2.createHanningWindow((w, h), cv2.CV_32F)
        return self._fades[h, w]

    def _matches(self, current: list[np.ndarray]):
        """``((x, y) shift, response)`` of each patch since the previous frame."""
        import cv2

        # At most one frame pair is queued. Preserve region order for the fit.
        match = map if self._phase_pool is None else self._phase_pool.map
        return match(cv2.phaseCorrelate, self.previous, current)

    def _delta(self, current: list[np.ndarray]) -> tuple[float, float, float, float]:
        import cv2

        if self.previous:
            vectors, valid = [], []
            self.responses = []
            for shift, response in self._matches(current):
                vectors.append((shift[0] / self.scale, shift[1] / self.scale))
                self.responses.append(response)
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
        strength = self.config.stabilization_strength
        limits = _motion_limits(strength, self.size[0])
        residual = _smooth_residual(
            seconds, np.cumsum(self.deltas, axis=0), limits, _PRESETS[strength][3]
        )
        frames = [
            {"pts": pts, "sampling_affine": _sampling_affine(row)}
            for pts, row in zip(self.points, residual, strict=True)
        ]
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


class StreamingMotion:
    """Release finalized source corrections while a MotionEstimator consumes frames.

    Call ready() after each consume(). At EOF call finish(digest), then ready()
    once more for the right edge of the symmetric filter. The caller owns the
    estimator and the delayed video frames. This helper stores only numbers.
    """

    def __init__(self, estimator: MotionEstimator):
        self._estimator = estimator
        self._strength = estimator.config.stabilization_strength
        self._offsets, self._weights = _smoothing_kernel(_PRESETS[self._strength][3])
        self._time_base: Fraction | None = None
        self._origin = 0
        # Contiguous, append-only doubles allow zero-copy views for interpolation.
        self._times = array("d")
        self._path = [array("d") for _ in range(4)]
        self._emitted = array("d")
        self._next = 0
        self._final: RenderMotion | None = None

    @property
    def lookahead_seconds(self) -> float:
        return float(self._offsets[-1])

    def _extend(self) -> None:
        est = self._estimator
        n = len(est.points)
        if n != len(est.deltas) or n < len(self._times):
            raise ValueError("motion analysis: incomplete native frame measurements")
        if not n:
            return
        if self._time_base is None:
            self._time_base = est.time_base
            self._origin = est.points[0]
        if (
            est.time_base is None
            or est.time_base <= 0
            or est.time_base != self._time_base
            or est.config.stabilization_strength != self._strength
        ):
            raise ValueError("motion analysis: invalid clock or changed settings")
        for i in range(len(self._times), n):
            seconds = (est.points[i] - self._origin) * float(est.time_base)
            if not math.isfinite(seconds) or (i and seconds <= self._times[-1]):
                raise ValueError("motion analysis: invalid frame clock")
            self._times.append(seconds)
            for axis, step in zip(self._path, est.deltas[i], strict=True):
                axis.append(axis[-1] + step if i else step)

    def ready(self) -> list[tuple[int, Affine]]:
        """Return each correction once, in native frame order, without predicting."""
        if self._final is not None:
            frames = self._final.frames
            if len(self._estimator.points) != len(frames):
                raise ValueError("motion analysis: frames consumed after finish")
            start, self._next = self._next, len(frames)
            return [(i, frames[i].sampling_affine) for i in range(start, len(frames))]

        self._extend()
        result = []
        times = np.frombuffer(self._times, dtype=np.float64)
        path = [np.frombuffer(axis, dtype=np.float64) for axis in self._path]
        limits = _motion_limits(self._strength, self._estimator.size[0])
        while self._next < len(times):
            i = self._next
            taps = times[i] + self._offsets
            if taps[-1] > times[-1]:
                break
            # Include the bracketing samples on irregular clocks. Interpolate
            # only this row's taps and accumulate in the same order as finish.
            left = max(0, int(times.searchsorted(taps[0])) - 1)
            right = int(times.searchsorted(taps[-1])) + 1
            window = slice(left, right)
            samples = np.asarray(
                [np.interp(taps, times[window], axis[window]) for axis in path]
            )
            smooth = np.cumsum(samples * self._weights, axis=1)[:, -1]
            residual = np.asarray([axis[i] for axis in path]) - smooth
            affine = _sampling_affine(np.clip(residual, -limits, limits))
            self._emitted.extend(affine[0])
            self._emitted.extend(affine[1])
            result.append((i, affine))
            self._next += 1
        return result

    def finish(self, digest: str) -> RenderMotion:
        """Check the streamed prefix and use the canonical track for the EOF tail."""
        if self._final is not None:
            raise RuntimeError("motion analysis: stream already finished")
        self._extend()
        if self._time_base is not None:
            clock = (np.asarray(self._estimator.points) - self._origin) * float(
                self._time_base
            )
            if not np.array_equal(clock, self._times):
                raise ValueError("motion analysis: source clock changed during replay")
        track = self._estimator.finish(digest)
        if self._next:
            prefix = np.frombuffer(self._emitted, dtype=np.float64).reshape(-1, 2, 3)
            expected = [row.sampling_affine for row in track.frames[: self._next]]
            if not np.allclose(prefix, expected, atol=1e-12, rtol=0):
                raise ValueError(
                    "motion analysis: streamed corrections differ from finish"
                )
        self._final = track
        return track


def analyze_motion(
    input_path: Path,
    field_path: Path,
    cfg: MotionAnalysisConfig,
    *,
    workers: int = MOTION_WORKERS,
) -> RenderMotion:
    """Decode every frame once, recording the measured clock with each correction."""
    import av

    from video_grouper.pipeline.steps.render import _load_field

    # The decoder reads the very bytes named by the digest, even after a path replacement.
    with (
        closing(
            MotionEstimator(
                _load_field(str(field_path)),
                cfg,
                str(input_path),
                phase_workers=workers,
            )
        ) as estimator,
        input_path.open("rb") as source,
    ):
        digest = file_digest(source, "sha256").hexdigest()
        source.seek(0)
        with av.open(source, mode="r") as media:
            stream = media.streams.video[0]
            if workers > 1:
                stream.thread_type = "AUTO"
                stream.thread_count = workers
            estimator._set_geometry(stream.width, stream.height, stream.time_base)
            for index, frame in enumerate(media.decode(stream)):
                estimator.consume(frame, index)
    return estimator.finish(digest)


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
