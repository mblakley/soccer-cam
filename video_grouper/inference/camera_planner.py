"""Camera PLANNER: turn the tracked ball path into an explicit per-frame camera path.

Architecture decision (Mark, 2026-07-09): the renderer is DUMB — it executes
``{frame, center_px, hfov_deg}`` commands and enforces only hard projection
feasibility (source-edge clamps). Everything intelligent about the camera lives
HERE, upstream, where the ball-state machine's information is: a second control
system inside the renderer would double-filter the track and reopen the
validation gap between what we score and what viewers see.

Behavioral spec: AutoCam's rendering FEEL (we improved the input, not the
cinematography). The aesthetic tunables are ported from the calibrated
``feat/broadcast-camera-render`` camera modes (zoom curve vision-matched to
AutoCam's framing on the Reolink Duo 3; smoothing/lead-room constants tuned on
real footage there). What is deliberately NOT ported is that branch's defensive
input-cleaning — detection teleport gates (700 px), reacquisition timers,
recency-window averaging — which exists to survive raw noisy detections. Our
input is the Viterbi + Kalman + ball-state track: teleports are already gone,
misses are already coasted with INFORMED positions (ballistic landings,
out-of-bounds restart pins), so the planner follows its input honestly.

The camera path is a first-class artifact: score it with the same viewport
benchmark as the track BEFORE any pixel is rendered.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PlannerConfig:
    """Aesthetic tunables (defaults = the AutoCam-calibrated render-branch values)."""

    fps: float = 20.0
    # pan/tilt follow: EMA whose gain rises with normalized error (steady when on
    # target, responsive when the play breaks away) — render-branch smoothing range
    pan_smoothing_min: float = 0.04
    pan_smoothing_max: float = 0.12
    pitch_smoothing: float = 0.05  # vertical follow — slower than pan
    # velocity lead room: aim ahead of a moving ball, capped as a fraction of the
    # current view width
    velocity_ema: float = 0.3
    lead_frames: float = 8.0  # aim this many frames ahead along the velocity
    max_lead_room_fraction: float = 0.20
    # calibrated zoom curve (degrees of view HFOV): far/slow -> tight, near OR
    # fast -> wide; 0.90 scale vision-matched to AutoCam's framing (cmp3 study)
    zoom_base_deg: float = 47.0
    zoom_min_deg: float = 46.0
    zoom_max_deg: float = 58.0
    # angular units so the feel is camera-independent (15 px/f on the 7680-wide
    # Reolink calibration = 0.35 deg/f; a 4096-wide Dahua frame maps px differently)
    zoom_speed_norm_degf: float = 0.35
    zoom_speed_gain_deg: float = 8.0
    zoom_depth_gain_deg: float = 5.0
    zoom_scale: float = 0.90
    zoom_smoothing: float = 0.03  # incremental zoom (AutoCam's slow ease)
    # dead ball: sustained slow ball -> ease wider (restarts, keeper holds)
    deadball_speed_degf: float = 0.094  # 4 px/f at the Reolink calibration
    deadball_frames: int = 15
    deadball_hfov_deg: float = 52.0
    # no input at all (outside the track span): hold bearing, ease to widest
    missing_hfov_deg: float = 58.0
    # soft dead zone: half-width as a fraction of the view width (vertical uses
    # the 16:9 view height). Pan error inside it is attenuated smoothly
    # (e - dz*tanh(e/dz)), so small ball motion barely moves the camera while a
    # large error is followed at the full gain minus a constant offset.
    # 0 = off (the pre-existing behaviour, bit-identical).
    deadzone_frac: float = 0.0
    # keep the ball in the picture: widen the zoom target so the ball (or
    # ``keep_xy``) sits within this fraction of the half-width (0 = off)
    keep_ball_frac: float = 0.0


@dataclass(frozen=True)
class GroupBlendConfig:
    """Player-group safety net: aim at a blend of the ball and the densest group
    of players, trusting the ball while it is confidently tracked and decaying
    toward the group while it is not (seconds, so frame-rate independent)."""

    rise_s: float = 0.5  # time constant for the ball weight to rise to 1
    decay_half_s: float = 1.5  # half-life of the ball weight while doubtful
    min_prob: float = 0.0  # selector probability below this counts as doubtful
    hold_s: float = 0.25  # a pick within this time counts as "tracked"
    # a tracked ball that stays still this long while far from the group is
    # doubtful (a parked distractor: corner flag, cone, bag)
    park_s: float = 3.0
    park_move_frac: float = 0.02  # "still" = moved < this fraction of src_w
    far_frac: float = 0.15  # "far from the group" = > this fraction of src_w


@dataclass(frozen=True)
class RefineConfig:
    """Offline refinement of a planned path (the whole ball path is known in
    advance, so smoothing can look at future poses as well as past ones).

    All values are in seconds / degrees so they do not depend on the frame
    rate. Every stage is off at its default; ``RefineConfig()`` returns the
    input unchanged.
    """

    # zero-phase Gaussian smoothing of pan, tilt and zoom (sigma, seconds)
    smooth_s: float = 0.0
    # pan/tilt speed cap (deg/s) and acceleration cap (deg/s^2): a second-order
    # follower that eases in (acceleration cap) and out (proportional approach)
    # toward the pose ``ease_lookahead_s`` ahead, so it starts moving early
    # instead of lagging. 0 = off.
    max_pan_degps: float = 0.0
    max_pan_accel_degps2: float = 0.0
    ease_lookahead_s: float = 0.5


def _gaussian_zero_phase(x: np.ndarray, sigma_frames: float) -> np.ndarray:
    """Symmetric (zero-lag) Gaussian smoothing with edge reflection."""
    if sigma_frames <= 0 or len(x) < 2:
        return x.copy()
    r = max(1, int(round(3.0 * sigma_frames)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_frames) ** 2)
    k /= k.sum()
    pad = min(r, len(x) - 1)
    xp = np.pad(x, (pad, pad), mode="reflect")
    if pad < r:  # very short input: edge-extend the remainder
        xp = np.pad(xp, (r - pad, r - pad), mode="edge")
    return np.convolve(xp, k, mode="valid")


def _eased_follow(
    ref: np.ndarray, vmax: float, amax: float, lookahead: int
) -> np.ndarray:
    """Second-order follower of ``ref`` (per-frame units): velocity capped at
    ``vmax``, velocity change per frame capped at ``amax`` (ease in), desired
    velocity proportional to the remaining distance to ``ref[t + lookahead]``
    (ease out). ``vmax``/``amax`` <= 0 disable their cap."""
    n = len(ref)
    out = np.empty(n)
    if n == 0:
        return out
    L = max(1, int(lookahead))
    x, v = float(ref[0]), 0.0
    for t in range(n):
        tgt = float(ref[min(t + L, n - 1)])
        v_des = (tgt - x) / L
        if vmax > 0:
            v_des = float(np.clip(v_des, -vmax, vmax))
        dv = v_des - v
        if amax > 0:
            dv = float(np.clip(dv, -amax, amax))
        v += dv
        x += v
        out[t] = x
    return out


def refine_camera_path(
    plan: list[tuple[float, float, float]],
    *,
    src_w: int,
    fps: float,
    config: RefineConfig | None = None,
) -> list[tuple[float, float, float]]:
    """Offline refinement of a :func:`plan_camera` output: zero-phase smoothing,
    then (optionally) a speed/acceleration-capped eased follower on pan and tilt.
    Zoom gets the smoothing only."""
    cfg = config or RefineConfig()
    if not plan:
        return []
    if fps <= 0:
        raise ValueError(f"refine_camera_path: non-positive fps {fps}")
    arr = np.asarray(plan, float)
    cx, cy, hf = arr[:, 0], arr[:, 1], arr[:, 2]
    sig = cfg.smooth_s * fps
    cx, cy, hf = (_gaussian_zero_phase(c, sig) for c in (cx, cy, hf))
    if cfg.max_pan_degps > 0 or cfg.max_pan_accel_degps2 > 0:
        px_per_deg = src_w / 180.0
        vmax = cfg.max_pan_degps * px_per_deg / fps
        amax = cfg.max_pan_accel_degps2 * px_per_deg / fps**2
        look = int(round(cfg.ease_lookahead_s * fps))
        cx = _eased_follow(cx, vmax, amax, look)
        cy = _eased_follow(cy, vmax, amax, look)
    return [(float(a), float(b), float(c)) for a, b, c in zip(cx, cy, hf, strict=True)]


def player_groups(
    players: dict[int, list[list[float]]],
    polygon,
    n_frames: int,
    *,
    sigma_m: float = 10.0,
    member_m: float = 15.0,
    max_gap_frames: int = 120,
) -> tuple[list[tuple[float, float] | None], list[tuple[float, float] | None]]:
    """Per-frame centroid and horizontal extent (source px) of the densest group
    of in-field players, from sparse per-frame person boxes
    (``{frame: [[x1, y1, x2, y2, conf], ...]}``, e.g. every keyframe).

    Density is measured on the field plane (meters): each in-field player's
    density is the sum of Gaussian weights to every other player; members are
    players within ``member_m`` of the densest one. Centroid = members' mean
    foot point; extent = their 10th and 90th percentile x. Values between
    sampled frames are interpolated; gaps longer than ``max_gap_frames`` stay
    ``None``."""
    import cv2

    from video_grouper.inference.world_geometry import build_field_geometry

    poly = np.asarray(polygon, float)
    geom = build_field_geometry(poly)
    polyf = poly.astype(np.float32).reshape(-1, 1, 2)
    keys: list[int] = []
    cents: list[np.ndarray] = []
    exts: list[np.ndarray] = []
    for g in sorted(players):
        feet = []
        for b in players[g]:
            fx, fy = (b[0] + b[2]) / 2.0, float(b[3])
            if cv2.pointPolygonTest(polyf, (fx, fy), True) >= -20.0:
                feet.append((fx, fy))
        if len(feet) < 2:
            continue
        fp = np.asarray(feet, float)
        wp = geom.image_to_world(fp) if geom.valid else fp
        d2 = ((wp[:, None, :] - wp[None, :, :]) ** 2).sum(-1)
        k = int(np.argmax(np.exp(-d2 / (2 * sigma_m**2)).sum(1)))
        m = fp[np.sqrt(d2[k]) <= member_m] if geom.valid else fp
        keys.append(int(g))
        cents.append(m.mean(0))
        exts.append(np.percentile(m[:, 0], [10, 90]))
    cent: list[tuple[float, float] | None] = [None] * n_frames
    ext: list[tuple[float, float] | None] = [None] * n_frames
    for a in range(len(keys) - 1):
        g0, g1 = keys[a], keys[a + 1]
        if g1 - g0 > max_gap_frames:
            continue
        for g in range(max(g0, 0), min(g1, n_frames)):
            u = (g - g0) / (g1 - g0)
            c = (1 - u) * cents[a] + u * cents[a + 1]
            e = (1 - u) * exts[a] + u * exts[a + 1]
            cent[g] = (float(c[0]), float(c[1]))
            ext[g] = (float(e[0]), float(e[1]))
    return cent, ext


def blend_with_group(
    trajectory: list[tuple[float, float] | None],
    picked: dict[int, float],
    group: list[tuple[float, float] | None],
    *,
    src_w: int,
    fps: float,
    config: GroupBlendConfig | None = None,
) -> tuple[list[tuple[float, float] | None], list[float]]:
    """Aim point per frame: ``w * ball + (1 - w) * group``.

    ``picked`` maps the frames where the tracker held a real candidate to the
    selector's probability for it. ``w`` rises toward 1 while the ball is
    confidently tracked and is not a still object far from the group; otherwise
    it decays toward 0, blending the last ball estimate out toward the group.
    Frames without a group keep the ball (or ``None``). Returns the aim
    trajectory and the per-frame ball weight."""
    cfg = config or GroupBlendConfig()
    n = len(trajectory)
    a_rise = 1.0 - math.exp(-1.0 / max(cfg.rise_s * fps, 1e-6))
    a_decay = math.exp(-math.log(2.0) / max(cfg.decay_half_s * fps, 1e-6))
    hold = max(1, int(round(cfg.hold_s * fps)))
    park = max(1, int(round(cfg.park_s * fps)))
    out: list[tuple[float, float] | None] = []
    ws: list[float] = []
    w = 1.0
    last_pick, last_prob = -(10**9), 0.0
    last_ball: tuple[float, float] | None = None
    for t in range(n):
        if t in picked:
            last_pick, last_prob = t, picked[t]
        b = trajectory[t]
        if b is not None:
            last_ball = (float(b[0]), float(b[1]))
        g = group[t]
        if g is None:
            out.append(b)
            ws.append(1.0)
            if b is not None:
                w = 1.0
            continue
        tracked = b is not None and t - last_pick <= hold and last_prob >= cfg.min_prob
        if tracked and b is not None and t >= park:
            pb = trajectory[t - park]
            if pb is not None and abs(b[0] - g[0]) > cfg.far_frac * src_w:
                if math.hypot(b[0] - pb[0], b[1] - pb[1]) < cfg.park_move_frac * src_w:
                    tracked = False
        w = w + a_rise * (1.0 - w) if tracked else w * a_decay
        ws.append(w)
        if last_ball is None:
            out.append(g)
        else:
            out.append(
                (w * last_ball[0] + (1 - w) * g[0], w * last_ball[1] + (1 - w) * g[1])
            )
    return out, ws


def plan_camera(
    trajectory: list[tuple[float, float] | None],
    *,
    src_w: int,
    src_h: int,
    depth01: list[float | None] | None = None,
    config: PlannerConfig | None = None,
    spread_hfov: list[float | None] | None = None,
    keep_xy: list[tuple[float, float] | None] | None = None,
) -> list[tuple[float, float, float]]:
    """Per-frame camera commands ``[(cx, cy, hfov_deg), ...]`` for ``trajectory``
    (source-px ball positions per SOURCE frame; ``None`` = no information).

    ``depth01`` optionally gives the ball's field depth per frame (0 = far
    touchline, 1 = near) for the calibrated depth-zoom term; ``None`` entries
    (or the whole argument) fall back to mid-depth.

    ``spread_hfov`` optionally gives, per frame, the view width (deg, before
    ``zoom_scale``) that frames the players' group; where present it replaces
    the ball speed/depth zoom curve. ``keep_xy`` optionally gives the point that
    must stay in the picture (the ball estimate, when ``trajectory`` is a
    blended aim point); with ``config.keep_ball_frac > 0`` the view is widened
    so that point sits inside that fraction of the half-width.
    """
    cfg = config or PlannerConfig()
    n = len(trajectory)
    out: list[tuple[float, float, float]] = []
    if n == 0:
        return out

    # seed on the first known position (or frame centre)
    first = next((p for p in trajectory if p is not None), None)
    cx, cy = (
        (float(first[0]), float(first[1]))
        if first is not None
        else (src_w / 2.0, src_h / 2.0)
    )
    hfov = cfg.zoom_base_deg * cfg.zoom_scale
    vx = vy = 0.0
    prev: tuple[float, float] | None = None
    slow_run = 0

    for t in range(n):
        p = trajectory[t]
        if p is not None:
            x, y = float(p[0]), float(p[1])
            if prev is not None:
                vx = cfg.velocity_ema * (x - prev[0]) + (1 - cfg.velocity_ema) * vx
                vy = cfg.velocity_ema * (y - prev[1]) + (1 - cfg.velocity_ema) * vy
            prev = (x, y)
            speed = float(np.hypot(vx, vy))
            slow = speed / (src_w / 180.0) < cfg.deadball_speed_degf
            slow_run = slow_run + 1 if slow else 0

            # ---- zoom target: calibrated curve, then dead-ball override ----
            d = 0.5
            if depth01 is not None:
                dv = depth01[t]
                if dv is not None:
                    d = float(dv)
            speed_degf = speed / (src_w / 180.0)
            target_hfov = cfg.zoom_base_deg + (
                min(speed_degf / cfg.zoom_speed_norm_degf, 1.0)
                * cfg.zoom_speed_gain_deg
            )
            target_hfov += d * cfg.zoom_depth_gain_deg
            if spread_hfov is not None and spread_hfov[t] is not None:
                target_hfov = float(spread_hfov[t])  # type: ignore[arg-type]
            target_hfov = float(
                np.clip(target_hfov, cfg.zoom_min_deg, cfg.zoom_max_deg)
            )
            target_hfov *= cfg.zoom_scale
            if slow_run >= cfg.deadball_frames:
                target_hfov = max(target_hfov, cfg.deadball_hfov_deg)

            # ---- pan target: ball + capped velocity lead room ----
            view_w_px = src_w * (hfov / 180.0)  # approx px width of the view
            lead_cap = cfg.max_lead_room_fraction * view_w_px
            tx = x + float(np.clip(vx * cfg.lead_frames, -lead_cap, lead_cap))
            ty = y + float(np.clip(vy * cfg.lead_frames, -lead_cap, lead_cap))

            # error-adaptive follow: steady on target, responsive when far behind
            err = float(np.hypot(tx - cx, ty - cy))
            resp = min(1.0, err / max(view_w_px / 2.0, 1.0))
            a_pan = cfg.pan_smoothing_min + resp * (
                cfg.pan_smoothing_max - cfg.pan_smoothing_min
            )
            ex, ey = tx - cx, ty - cy
            if cfg.deadzone_frac > 0:
                dzx = cfg.deadzone_frac * view_w_px
                dzy = dzx * (1080.0 / 1920.0)
                ex -= dzx * float(np.tanh(ex / dzx))
                ey -= dzy * float(np.tanh(ey / dzy))
            cx += a_pan * ex
            cy += cfg.pitch_smoothing * ey
            if cfg.keep_ball_frac > 0:
                kp = keep_xy[t] if keep_xy is not None else (x, y)
                if kp is not None:
                    need_px = 2.0 * abs(float(kp[0]) - cx) / cfg.keep_ball_frac
                    need = min(need_px * 180.0 / src_w, cfg.zoom_max_deg)
                    target_hfov = max(target_hfov, need)
        else:
            # no information at all: hold bearing, ease to the widest view. Reset
            # the velocity/prev state: upsample_track emits None across a wide
            # blanked gap (e.g. halftime), and without this the first real frame
            # after the gap reads the whole-break displacement (x - prev[0]) as a
            # single frame's velocity and lurches the lead term to its cap.
            prev = None
            vx = vy = 0.0
            target_hfov = cfg.missing_hfov_deg
        hfov += cfg.zoom_smoothing * (target_hfov - hfov)
        out.append((float(cx), float(cy), float(hfov)))
    return out


def upsample_track(
    track: dict[int, tuple[float, float]],
    ef: list[int],
    g_start: int,
    g_end: int,
    *,
    max_gap: int = 24,
) -> list[tuple[float, float] | None]:
    """Expand a stride-N track (keyed by ef INDEX) to per-source-frame positions on
    ``[g_start, g_end)`` by linear interpolation between consecutive tracked
    entries. Frames outside the tracked span — or inside a grid DISCONTINUITY
    wider than ``max_gap`` source frames (active-play range boundaries: halftime,
    warmup gaps) — are ``None``: interpolating across minutes of dead time would
    hand the planner a fake linear pan bridging the break."""
    pts = sorted((ef[i], xy) for i, xy in track.items() if 0 <= i < len(ef))
    out: list[tuple[float, float] | None] = [None] * (g_end - g_start)
    if not pts:
        return out
    gs = np.asarray([g for g, _ in pts], int)
    xs = np.asarray([xy[0] for _, xy in pts], float)
    ys = np.asarray([xy[1] for _, xy in pts], float)
    lo, hi = int(gs[0]), int(gs[-1])
    for g in range(max(g_start, lo), min(g_end, hi + 1)):
        x = float(np.interp(g, gs, xs))
        y = float(np.interp(g, gs, ys))
        out[g - g_start] = (x, y)
    # blank the interiors of wide grid gaps (exclusive: endpoints stay tracked)
    for k in range(1, len(gs)):
        if int(gs[k]) - int(gs[k - 1]) > max_gap:
            for g in range(int(gs[k - 1]) + 1, int(gs[k])):
                if g_start <= g < g_end:
                    out[g - g_start] = None
    return out


def save_camera_path(
    path: Path | str,
    plan: list[tuple[float, float, float]],
    *,
    g_start: int,
    src_w: int,
    src_h: int,
    fps: float,
) -> None:
    payload = {
        "schema": "camera_path/1",
        "g_start": int(g_start),
        "src_w": int(src_w),
        "src_h": int(src_h),
        "fps": float(fps),
        "frames": [[round(cx, 1), round(cy, 1), round(h, 2)] for cx, cy, h in plan],
    }
    Path(path).write_text(json.dumps(payload))
