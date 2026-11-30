"""Ground-truth-free motion metrics for a planned camera path.

Computed from the per-frame pose log (``camera_path/1`` frames ``[cx, cy, hfov]``)
and, for lead/lag, the ball trajectory the planner followed. Everything is in
angular units (degrees, seconds) so Reolink 7680-wide and Dahua 4096-wide
sources compare directly. Differences are never taken across a frame where the
trajectory has no estimate (halftime / warm-up gaps), so a gap's re-seed is not
counted as camera motion.

Metrics (pan = horizontal; the follow is dominated by pan):

- ``vel_std`` / ``vel_p95``: spread / 95th pct of |pan velocity| (deg/s)
- ``acc_std`` / ``acc_p95``: spread / 95th pct of |pan acceleration| (deg/s^2)
- ``jerk_p95``: 95th pct of |pan jerk| (deg/s^3)
- ``reversals_per_min``: direction changes of pan velocity, counting only
  motion above ``moving_degps`` (hysteresis: a reversal needs the velocity to
  pass the threshold on the other side)
- ``idle_ratio``: fraction of frames with |pan velocity| < ``moving_degps``
- ``zoom_rate_p95``: 95th pct of |hfov change| (deg/s)
- ``lag_s``: delay of the camera behind the ball (s, positive = camera
  behind) at the peak of the cross-correlation of their pan velocities
  (ball velocity smoothed over 0.5 s to remove detection jitter)
"""

from __future__ import annotations

import numpy as np

MOVING_DEGPS = 1.0  # below this the camera reads as still to a viewer
LAG_SEARCH_S = 3.0


def _runs(valid: np.ndarray) -> list[tuple[int, int]]:
    """[lo, hi) index runs where ``valid`` is True."""
    out: list[tuple[int, int]] = []
    i, n = 0, len(valid)
    while i < n:
        if valid[i]:
            j = i
            while j < n and valid[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def _seg_diff(x: np.ndarray, runs: list[tuple[int, int]], fps: float) -> np.ndarray:
    parts = [np.diff(x[lo:hi]) * fps for lo, hi in runs if hi - lo >= 2]
    return np.concatenate(parts) if parts else np.zeros(0)


def _reversals(v: np.ndarray, thr: float) -> int:
    last = 0
    n = 0
    for s in v:
        if s > thr:
            cur = 1
        elif s < -thr:
            cur = -1
        else:
            continue
        if last and cur != last:
            n += 1
        last = cur
    return n


def _lag(ball_x: np.ndarray, cam_x: np.ndarray, runs, fps: float) -> float | None:
    """Lag (s) maximizing the pooled correlation of ball vs camera velocity."""
    k = max(1, int(round(0.5 * fps)))
    ker = np.ones(k) / k
    maxlag = int(round(LAG_SEARCH_S * fps))
    pairs = []
    for lo, hi in runs:
        if hi - lo < 4 * maxlag:
            continue
        bv = np.diff(np.convolve(ball_x[lo:hi], ker, mode="same"))
        cv = np.diff(cam_x[lo:hi])
        pairs.append((bv - bv.mean(), cv - cv.mean()))
    if not pairs:
        return None
    best, best_c = 0, -np.inf
    for lag in range(-maxlag, maxlag + 1):
        num = den_b = den_c = 0.0
        for bv, cv in pairs:
            if lag >= 0:
                b, c = bv[: len(bv) - lag], cv[lag:]
            else:
                b, c = bv[-lag:], cv[: len(cv) + lag]
            num += float(b @ c)
            den_b += float(b @ b)
            den_c += float(c @ c)
        corr = num / max(np.sqrt(den_b * den_c), 1e-12)
        if corr > best_c:
            best, best_c = lag, corr
    return best / fps


def motion_metrics(
    plan: list[tuple[float, float, float]] | np.ndarray,
    trajectory: list[tuple[float, float] | None],
    *,
    src_w: int,
    fps: float,
    moving_degps: float = MOVING_DEGPS,
) -> dict:
    """Motion metrics of ``plan`` over the frames where ``trajectory`` has an
    estimate (both are indexed by the same source frame)."""
    arr = np.asarray(plan, float)
    if len(arr) != len(trajectory):
        raise ValueError(
            f"motion_metrics: {len(arr)} plan frames vs {len(trajectory)} trajectory"
        )
    deg = 180.0 / float(src_w)
    valid = np.asarray([p is not None for p in trajectory])
    runs = _runs(valid)
    pan = arr[:, 0] * deg
    v = _seg_diff(pan, runs, fps)
    a = np.concatenate(
        [np.diff(np.diff(pan[lo:hi])) * fps**2 for lo, hi in runs if hi - lo >= 3]
        or [np.zeros(0)]
    )
    j = np.concatenate(
        [
            np.diff(np.diff(np.diff(pan[lo:hi]))) * fps**3
            for lo, hi in runs
            if hi - lo >= 4
        ]
        or [np.zeros(0)]
    )
    z = _seg_diff(arr[:, 2], runs, fps)
    n_valid = int(valid.sum())
    minutes = n_valid / fps / 60.0
    rev = sum(_reversals(np.diff(pan[lo:hi]) * fps, moving_degps) for lo, hi in runs)
    bx = np.asarray([p[0] if p is not None else np.nan for p in trajectory]) * deg

    def p95(x: np.ndarray) -> float | None:
        return float(np.percentile(np.abs(x), 95)) if len(x) else None

    return {
        "n_frames": n_valid,
        "vel_std": float(np.std(v)) if len(v) else None,
        "vel_p95": p95(v),
        "acc_std": float(np.std(a)) if len(a) else None,
        "acc_p95": p95(a),
        "jerk_p95": p95(j),
        "reversals_per_min": rev / minutes if minutes > 0 else None,
        "idle_ratio": float(np.mean(np.abs(v) < moving_degps)) if len(v) else None,
        "zoom_rate_p95": p95(z),
        "hfov_mean": float(arr[valid, 2].mean()) if n_valid else None,
        "lag_s": _lag(bx, pan, runs, fps),
    }
