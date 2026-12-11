"""EXP-RAY-02: the tracker's state slice on the ray camera model (an experiment, not in the framer).

``track_ball`` reads every candidate as a ground point through the flat homography. Here each
candidate is a ray of the camera model:

- **ground**: the ray meets the ground inside the field or within ``APRON_M`` of it; the
  candidate is that ground point;
- **off-plane**: otherwise. The candidate is the ray's cut through the dome over the field and
  apron, ``0..DOME_TOP_M`` up; a ray that never enters the dome cannot be the ball in play.

A link's distance is the least 3-D distance between the two candidates' cuts (a ground point is a
cut of length zero), so ground-to-ground links are exactly the ground metres of the ray model and a
ball in the air links by the bound its ray allows. The link cost, speed cap, emission, miss and
restart costs are ``track_ball``'s, except that a restart into a candidate within ``TOUCHLINE_M``
of a touchline (either side) costs ``TOUCHLINE_RESTART`` of the restart cost: play restarts there.

Metres are those of the pose's declared field width; the scale is not certified.

EXP-RAY-04 takes the slice apart (``VARIANTS``, ``track``): ``ground`` is ``track_ball`` itself on
the ray model's ground points; ``dome`` adds the off-plane cuts and their links; ``slice`` adds the
touchline restarts (EXP-RAY-02 as run); ``field-cut`` is the slice with the off-plane cuts kept over
the field rectangle only and the touchline restart only along the field's length.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from training.cli.clip_framer import TrackConfig, track_ball
from video_grouper.inference.camera_model import CameraModel, Lens, Pose

APRON_M = 4.0
DOME_TOP_M = 30.0
TOUCHLINE_M = 4.0
TOUCHLINE_RESTART = 0.5


class RayGround:
    """Ray-model geometry with the flat geometry's ``image_to_world`` interface (ground points)."""

    def __init__(self, model: CameraModel):
        self.model = model
        self.field_length_m = float(model.pose.length_m)
        self.field_width_m = float(model.pose.width_m)

    @classmethod
    def from_calibration(cls, path, game, width, height) -> "RayGround":
        """A game's ``pose_ideal`` from a camera-calibration report, on the ideal panorama."""
        cal = json.loads(Path(path).read_bytes())[game]["pose_ideal"]
        pose = Pose(
            tuple(cal["rotvec"]),
            tuple(cal["centre_m"]),
            float(cal["length_m"]),
            float(cal.get("width_m", 60.0)),
        )
        return cls(CameraModel(Lens(), pose, int(width), int(height)))

    def image_to_world(self, pts) -> np.ndarray:
        return self.model.ground(pts)

    def inside_m(self, ground) -> np.ndarray:
        """Signed distance inside the field rectangle (negative outside; NaN without a ground point)."""
        g = np.asarray(ground, dtype=np.float64).reshape(-1, 2)
        L, W = self.field_length_m, self.field_width_m
        return np.minimum.reduce([g[:, 0], L - g[:, 0], g[:, 1], W - g[:, 1]])

    def expected_diameter(self, pts) -> np.ndarray:
        """Apparent diameter of a ball resting at each pixel's ground point (NaN without one)."""
        g = self.image_to_world(pts)
        out = np.full(len(g), np.nan)
        ok = np.all(np.isfinite(g), axis=1)
        if ok.any():
            out[ok] = self.model.expected_diameter_px(g[ok])
        return out

    def cuts(self, pts, margin_m: float = APRON_M):
        """Per pixel: ``(a, b, ground)``. ``a``-``b`` is the 3-D segment the ball can occupy (equal
        for a ground candidate), NaN when the ray never enters the dome. ``margin_m``: how far the
        dome reaches past the field rectangle for an off-plane cut; a candidate is ground within
        ``APRON_M`` whatever it is."""
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        n = len(p)
        a = np.full((n, 3), np.nan)
        b = np.full((n, 3), np.nan)
        if not n:
            return a, b, np.zeros(0, bool)
        g = self.image_to_world(p)
        ins = self.inside_m(g)
        ground = np.isfinite(ins) & (ins >= -APRON_M)
        a[ground] = np.c_[g[ground], np.zeros(ground.sum())]
        b[ground] = a[ground]
        off = ~ground
        if off.any():
            c = np.asarray(self.model.pose.centre, dtype=np.float64)
            r = self.model.rays(p[off])
            L, W = self.field_length_m, self.field_width_m
            lo = np.array([-margin_m, -margin_m, 0.0])
            hi = np.array([L + margin_m, W + margin_m, DOME_TOP_M])
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (lo - c) / r
                t2 = (hi - c) / r
            tmin = np.where(np.isfinite(t1), np.minimum(t1, t2), -np.inf)
            tmax = np.where(np.isfinite(t1), np.maximum(t1, t2), np.inf)
            # a ray parallel to a slab is inside it only if the camera is
            par = ~np.isfinite(t1)
            outside = par & ((c < lo) | (c > hi))
            tmin[outside], tmax[outside] = np.inf, -np.inf
            t0 = np.maximum(tmin.max(axis=1), 0.0)
            t9 = tmax.min(axis=1)
            hit = t9 > t0
            idx = np.flatnonzero(off)[hit]
            a[idx] = c + t0[hit, None] * r[hit]
            b[idx] = c + t9[hit, None] * r[hit]
        return a, b, ground

    def near_touchline(self, pts, within_length: bool = False) -> np.ndarray:
        """Ground point within ``TOUCHLINE_M`` of a touchline; with ``within_length`` only where it
        lies between the goal lines (not behind a goal near a corner)."""
        g = self.image_to_world(pts)
        W, L = self.field_width_m, self.field_length_m
        x, y = g[:, 0], g[:, 1]
        with np.errstate(invalid="ignore"):
            near = np.isfinite(y) & (
                (np.abs(y) <= TOUCHLINE_M) | (np.abs(W - y) <= TOUCHLINE_M)
            )
            if within_length:
                near &= (x >= 0) & (x <= L)
        return near


def segment_distances(a1, b1, a2, b2) -> np.ndarray:
    """Least distance between every segment ``a1[i]-b1[i]`` and every ``a2[j]-b2[j]`` (``(n, m)``)."""
    p1, q1 = a1[:, None, :], b1[:, None, :]
    p2, q2 = a2[None, :, :], b2[None, :, :]
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    aa = np.sum(d1 * d1, -1)
    ee = np.sum(d2 * d2, -1)
    ff = np.sum(d2 * r, -1)
    cc = np.sum(d1 * r, -1)
    bb = np.sum(d1 * d2, -1)
    eps = 1e-12
    pa, pe = aa > eps, ee > eps  # segment 1 / 2 has length
    with np.errstate(divide="ignore", invalid="ignore"):
        safe_a, safe_e = np.where(pa, aa, 1.0), np.where(pe, ee, 1.0)
        denom = aa * ee - bb * bb
        s = np.where(
            denom > eps,
            np.clip((bb * ff - cc * ee) / np.where(denom > eps, denom, 1.0), 0, 1),
            0.0,
        )
        t = (bb * s + ff) / safe_e
        # t outside [0, 1]: clamp it and recompute s for the clamped t
        t_c = np.clip(t, 0, 1)
        s = np.where(
            t < 0,
            np.clip(-cc / safe_a, 0, 1),
            np.where(t > 1, np.clip((bb - cc) / safe_a, 0, 1), s),
        )
        # degenerate segments (points)
        s = np.where(pe, s, np.clip(-cc / safe_a, 0, 1))
        t_c = np.where(pe, t_c, 0.0)
        t_c = np.where(pa, t_c, np.clip(ff / safe_e, 0, 1))
        s = np.where(pa, s, 0.0)
    c1 = p1 + s[..., None] * d1
    c2 = p2 + t_c[..., None] * d2
    return np.linalg.norm(c1 - c2, axis=-1)


def _point_segment_2d(pts, a, b) -> np.ndarray:
    """Least horizontal distance from each point ``(m, 2)`` to each segment ``(n,)`` -> ``(n, m)``."""
    a2, b2 = a[:, None, :2], b[:, None, :2]
    d = b2 - a2
    ll = np.sum(d * d, -1)
    q = pts[None, :, :] - a2
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ll > 1e-12, np.clip(np.sum(q * d, -1) / ll, 0, 1), 0.0)
    return np.linalg.norm(q - t[..., None] * d, axis=-1)


@dataclass(frozen=True)
class SliceConfig:
    """What of the slice is on (EXP-RAY-04). The defaults are the slice as EXP-RAY-02 ran it."""

    cut_margin_m: float = APRON_M  # dome margin past the field for off-plane cuts
    touchline_restart: float = TOUCHLINE_RESTART  # 1.0: no touchline prior
    touchline_within_length: bool = False


# None: ``track_ball`` on the ray model's ground points (no cuts, no touchline prior)
VARIANTS = {
    "ground": None,
    "dome": SliceConfig(touchline_restart=1.0),
    "slice": SliceConfig(),
    "field-cut": SliceConfig(cut_margin_m=0.0, touchline_within_length=True),
}


def track(
    variant: str,
    times,
    rows,
    geo: RayGround,
    feet_world=None,
    cfg: TrackConfig = TrackConfig(),
):
    """Track with one of ``VARIANTS``; returns ``track_ball``'s ``(choice, is_link)``."""
    sc = VARIANTS[variant]
    if sc is None:
        return track_ball(times, rows, geo, feet_world, cfg)
    return track_ball_ray(times, rows, geo, feet_world, cfg, sc)


def track_ball_ray(
    times,
    rows,
    geo: RayGround,
    feet_world=None,
    cfg: TrackConfig = TrackConfig(),
    sc: SliceConfig = SliceConfig(),
):
    """``clip_framer.track_ball`` on ray cuts (see the module docstring). Same return value."""
    n = len(times)
    step = float(np.median(np.diff(times))) if n > 1 else 0.2
    K = max(1, int(round(cfg.max_link_s / step)))
    cut_a, cut_b, restart_k = [], [], []
    emit = []
    for r in rows:
        a, b, _ground = (
            geo.cuts(r[:, :2], sc.cut_margin_m)
            if len(r)
            else (np.zeros((0, 3)),) * 2 + (None,)
        )
        cut_a.append(a)
        cut_b.append(b)
        restart_k.append(
            cfg.restart_cost
            * np.where(
                geo.near_touchline(r[:, :2], sc.touchline_within_length),
                sc.touchline_restart,
                1.0,
            )
            if len(r)
            else np.zeros(0)
        )
    for k, r in enumerate(rows):
        e = -np.log(np.clip(r[:, 2], 1e-3, 1.0)) if len(r) else np.zeros(0)
        bad = ~np.all(np.isfinite(cut_a[k]), axis=1)
        e = np.where(bad, np.inf, e)
        if feet_world is not None and len(r):
            feet = feet_world[k]
            if len(feet):
                ok = ~bad
                dist = np.full(len(r), np.inf)
                if ok.any():
                    dist[ok] = _point_segment_2d(feet, cut_a[k][ok], cut_b[k][ok]).min(
                        axis=1
                    )
                lonely = (dist > cfg.lonely_m) & (r[:, 2] < 0.5)
                e = e + cfg.lonely_cost * lonely
        emit.append(e)
    cost = [np.full(len(r), np.inf) for r in rows]
    back = [np.full((len(r), 2), -1, dtype=np.int64) for r in rows]
    linked = [np.zeros(len(r), dtype=bool) for r in rows]
    best = np.full(n, np.inf)
    best_arg = np.full(n, -1, dtype=np.int64)
    run_min, run_arg = np.inf, -1
    for k in range(n):
        m = len(rows[k])
        start_cost = cfg.miss_cost * k
        if m:
            restart = (
                run_min + cfg.miss_cost * (k - 1) + restart_k[k]
                if run_arg >= 0
                else np.full(m, np.inf)
            )
            from_start = start_cost <= restart
            c = np.where(from_start, start_cost, restart) + emit[k]
            bk = np.c_[np.where(from_start, -1, run_arg), np.full(m, -1)].astype(
                np.int64
            )
            lk = np.zeros(m, dtype=bool)
            ok_k = np.all(np.isfinite(cut_a[k]), axis=1)
            for kp in range(max(0, k - K), k):
                if not len(rows[kp]):
                    continue
                dt = times[k] - times[kp]
                ok_p = np.all(np.isfinite(cut_a[kp]), axis=1)
                d = np.full((m, len(rows[kp])), np.inf)
                if ok_k.any() and ok_p.any():
                    d[np.ix_(ok_k, ok_p)] = segment_distances(
                        cut_a[k][ok_k], cut_b[k][ok_k], cut_a[kp][ok_p], cut_b[kp][ok_p]
                    )
                sigma = cfg.speed_sigma_mps * dt + cfg.position_sigma_m
                tr = 0.5 * (d / sigma) ** 2
                tr = np.where(
                    d > cfg.max_speed_mps * dt + cfg.position_sigma_m, np.inf, tr
                )
                total = cost[kp][None, :] + cfg.miss_cost * (k - kp - 1) + tr
                j = np.argmin(total, axis=1)
                v = total[np.arange(m), j] + emit[k]
                better = v < c
                c = np.where(better, v, c)
                bk[better] = np.c_[np.full(better.sum(), kp), j[better]]
                lk = np.where(better, True, lk)
            cost[k], back[k], linked[k] = c, bk, lk
            if np.isfinite(c).any():
                best[k] = c.min()
                best_arg[k] = int(c.argmin())
        if np.isfinite(best[k]):
            val = best[k] - cfg.miss_cost * k
            if val < run_min:
                run_min, run_arg = val, k
    finish = best + cfg.miss_cost * (n - 1 - np.arange(n))
    choice = np.full(n, -1, dtype=np.int64)
    is_link = np.zeros(n, dtype=bool)
    if n and np.isfinite(finish).any() and finish.min() < cfg.miss_cost * n:
        k = int(np.argmin(finish))
        i = int(best_arg[k])
        while k >= 0 and i >= 0:
            choice[k] = i
            is_link[k] = linked[k][i]
            kp, j = back[k][i]
            if kp >= 0 and j < 0:
                k, i = int(kp), int(best_arg[kp])
            else:
                k, i = int(kp), int(j)
    return choice, is_link
