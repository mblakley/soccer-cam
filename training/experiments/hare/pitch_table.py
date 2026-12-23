"""Reuse leveled-panorama pitch limits across fixed-lens Hare windows."""

import numpy as np

from video_grouper.inference import experiment_framer as framer
from video_grouper.inference.cylindrical_view import field_world_up


class PitchTable:
    """Pass one instance per recording as RollingCamera's pitch_bounds.

    The 66-degree guide uses a 16:9 output and a 180-degree, 32:9 panorama.
    Other settings use the ordinary per-window measurement. A collapsed
    interval keeps the planner's fallback and cannot guarantee a blank limit.
    """

    def __init__(self):
        self._yaw = np.arange(-55.0, 56.0, 2.0)
        self._key = None
        self._geometry = {}
        self._bounds = None

    def __call__(
        self,
        polygon,
        width,
        height,
        pan,
        lens,
        lo,
        hi,
        max_blank,
        step=4,
        *,
        reference_projection=True,
        geometry_cache=None,
    ):
        def original():
            return framer.blank_bounds(
                polygon,
                width,
                height,
                pan,
                lens,
                lo,
                hi,
                max_blank,
                step,
                reference_projection=reference_projection,
                geometry_cache=geometry_cache,
            )

        angles = np.asarray(pan, dtype=float)
        limit = framer.SRC_HFOV * height / width / 2
        if (
            reference_projection
            or max_blank != 0.004
            or (lo, hi) != (-limit, limit)
            or width * 9 != height * 32
            or step < 1
            or not len(angles)
            or not np.all(np.abs(angles) <= self._yaw[-1])
            or np.shape(lens) != angles.shape
            or not np.allclose(lens, 66.0, atol=1e-6, rtol=0)
        ):
            return original()

        poly = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        key = width, height, poly.tobytes()
        cache = self._geometry if geometry_cache is None else geometry_cache

        def measure(yaw):
            # blank_bounds tightens each sample against its next neighbour.
            # Pair identical yaws to obtain independent limits at even indices.
            pairs = np.repeat(yaw, 2)
            lower, upper = framer.blank_bounds(
                poly,
                width,
                height,
                pairs,
                np.full_like(pairs, 66.0),
                lo,
                hi,
                max_blank,
                step=1,
                reference_projection=False,
                geometry_cache=cache,
            )
            # The renderer's cap correction can jump between disconnected
            # feasible intervals at high pitches. Stay within the vertical
            # slack of a full 66-degree view before interpolating.
            slack = limit - 66.0 * 9 / 16 / 2
            return lower[::2], np.minimum(upper[::2], slack)

        if key != self._key:
            self._geometry.clear()
            self._bounds = (
                None
                if field_world_up(poly, width, height, framer.SRC_HFOV) is None
                else measure(self._yaw)
            )
            self._key = key
        if self._bounds is None:
            return original()

        lower, upper = self._bounds
        n = len(angles)
        idx = np.unique(np.r_[np.arange(0, n, step), n - 1])
        yaw = angles[idx]
        low = np.interp(yaw, self._yaw, lower)
        high = np.interp(yaw, self._yaw, upper)
        # A collapsed interval means the original solver found no feasible
        # pitch. Never interpolate through the boundary of such a region.
        if np.any(upper < lower):
            return original()
        collapsed = np.interp(yaw, self._yaw, upper == lower)
        # Two collapsed neighbours already give the same [0, 0] fallback.
        edge = (collapsed > 0) & (collapsed < 1)
        if edge.any():
            distinct, inverse = np.unique(yaw[edge], return_inverse=True)
            a, b = measure(distinct)
            if np.any(b < a):
                return original()
            low[edge], high[edge] = a[inverse], b[inverse]

        # Leave room for the 384x216 planning samples to differ from the
        # 1920x1080 output, plus command rounding and interpolation error.
        inset = np.minimum(0.12, (high - low) / 2)
        low += inset
        high -= inset

        # Match blank_bounds' temporal tightening, including a short final step.
        counts = np.diff(np.r_[idx, n])
        low[:-1] = np.maximum(low[:-1], low[1:])
        high[:-1] = np.minimum(high[:-1], high[1:])
        return np.repeat(low, counts), np.repeat(np.maximum(high, low), counts)
