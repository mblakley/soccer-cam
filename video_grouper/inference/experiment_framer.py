"""Plan the broadcast camera from ball and player observations.

The whole clip is known before the camera moves, so the camera is planned as a whole:

1. **Rows.** Ball rows come from detector B (native tiles) and, in the hybrid, from the
   near-band detector. The field geometry estimates the apparent size at each row. With a
   calibrated canvas the crossover is measured in model input pixels and B also covers
   outside the Near canvas and backs up Near where local evidence is missing. Responses that
   sit at one spot longer than a ball rests are removed first (``fixed_response_rows``).
2. **Track.** One ball position per detected frame, or none, chosen by a shortest path over
   all rows: a row costs ``-log(score)``, a frame with no row costs ``MISS_COST``, a step
   between rows costs by its speed on the field (a ball cannot teleport), and a jump costs
   ``RESTART_COST``. Gaps up to ``INTERP_MAX_S`` between two linked rows are bridged in
   field coordinates; longer gaps are "lost". A bridged gap whose own weak candidates show
   the ball in the air gets a gravity arc in the ball track (``flight_arc``); the camera
   still plans from the straight fill, so it does not bob with the flight.
3. **Path.** Pan, tilt and lens are each solved as one L1-regularised fit (scipy HiGHS):
   the ball must sit inside a dead zone in the middle of the view (a penalty grows with the
   distance outside it, ten times faster past the frame edge), and the sum of absolute
   first, second and third differences is minimised, with hard caps on speed and
   acceleration. The result holds still, moves at steady speeds and eases in and out,
   instead of following every wobble. While the ball is lost the camera is only weakly drawn
   toward the players, with a wide lens.

Output: a camera_path/1 artifact (one ``[cx_px, cy_px, hfov_deg]`` per source frame) that
``video_grouper.pipeline.steps.render`` executes.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields, replace

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from video_grouper.inference.cylindrical_view import (
    pixel_to_yaw_pitch,
    yaw_pitch_to_pixel,
)
from video_grouper.inference.field_size import FieldSize
from video_grouper.inference.find_cost import BALL_M, find_costs, find_signs
from video_grouper.inference.fixed_responses import fixed_response_rows
from video_grouper.inference.flight_arc import arc_offsets_px, flight_supported
from video_grouper.inference.near_detector import NATIVE, NearCanvas
from video_grouper.inference.world_geometry import build_field_geometry

NEAR_PX = 14.0
FLOOR = 0.05
SRC_HFOV = 180.0


@dataclass(frozen=True)
class TrackConfig:
    miss_cost: float = (
        2.1  # -log(0.12): a row scoring under ~0.12 is worth less than a miss
    )
    restart_cost: float = 6.0
    max_link_s: float = 2.0  # a step between rows may skip at most this long
    speed_sigma_mps: float = 8.0
    position_sigma_m: float = 1.0
    max_speed_mps: float = 40.0
    lonely_m: float = 10.0  # no player feet this close ...
    lonely_cost: float = 0.7  # ... costs this much, unless the row scores at least 0.5
    interp_max_s: float = (
        3.0  # confidence decay scale; links already cap gaps at max_link_s
    )
    pad_s: float = 10.0  # track context outside the clip
    angular_link: bool = False
    angular_speed_sigma_deg_s: float = 25.0
    angular_pos_sigma_deg: float = 1.5
    angular_max_speed_deg_s: float = 90.0
    # Limit unobserved angular travel by the ball's apparent size at the link endpoints.
    angular_scale_gaps_by_size: bool = False
    play_zone_cost: float = 0.0
    play_lonely_deg: float = 12.0
    play_center_deg: float = 30.0
    play_zone_kth: int = 1
    play_zone_scale_by_field: bool = False
    # Waive the player prior on strong near rows independently confirmed by detector B.
    play_zone_detector_agreement: bool = False
    # Above 0, "far from the players" is measured on the ground in metres and not in degrees, which reach
    # 9 m along the near touchline and 21 m along the far one. The degrees still judge a find with no place on the field.
    play_lonely_m: float = 0.0
    play_center_m: float = 0.0
    # Only a find outside the field outline can be "far from the players"; one on the field never is.
    play_only_beside: bool = False
    # Above 0, and only with ``play_only_beside``: a find on the field is "far from the players" too, if something has
    # stayed within ``play_alone_px`` of one place for this many seconds and was far from them, by these two
    # distances on the ground, at every look all that time (``staying_alone``).
    play_alone_s: float = 0.0
    play_alone_px: float = 24.0
    play_alone_m: float = 15.0
    play_alone_center_m: float = 35.0
    # One weight for each of ``find_cost.SIGNS``. Not empty: every find costs what these say, in place of
    # ``-log(score)`` and the play zone. They belong to the detector whose finds they were fitted on. ``find_link_m_s``
    # is how fast a thing may be for its finds to be linked from look to look.
    find_weights: tuple = ()
    find_link_m_s: float = 30.0
    restart_deg_cost: float = 0.0
    # Angles the tracker links and zones in (only with angular_link). Empty: the ideal
    # equirectangular panorama (pixel_to_yaw_pitch), which is also the adopted camera model
    # (DECISIONS 2026-12-10 (f): fitted distortion is not adopted). Fourteen numbers: a
    # camera_model.Lens vector (Lens.to_vector order) for one camera model; each row's ray in
    # that lens, as yaw and pitch in the camera frame. The camera path keeps the renderer's
    # ideal angles either way, so only linking, the restart cost and the play zone change.
    angle_lens: tuple = ()
    # Distances between angles: False, plain difference of (yaw, pitch); True, the angle
    # between the two rays on the sphere (yaw differences shrink by cos(pitch)).
    great_circle: bool = False
    # Optional second fixed-response pass with a tighter radius (fraction of height, e.g. 0.004)
    # and longer gap tolerance so sub-pixel static objects (sideline bags/cones/spare balls)
    # temporarily occluded by players/coaches are still stripped without catching live play.
    fixed_tight_radius: float = 0.0
    fixed_tight_max_gap_s: float = 45.0
    fixed_wide_pass: bool = True
    # Lift a bridged gap onto a gravity arc in the ball track when its candidates show a
    # flight (``flight_arc.flight_supported``).
    flight_arc: bool = True


@dataclass(frozen=True)
class PathConfig:
    # lens (degrees of the panorama): either hardcoded table (view_width_m == 0)
    # or physics-based constant field width in metres at the ball's depth (view_width_m > 0).
    view_width_m: float = 0.0
    # Where the ball's expected size (and so the zoom) comes from: "flat", the flat field
    # geometry's expected_ball_diameter_px (DECISIONS 2026-12-10 (g) retired it for metric
    # work); "camera_model", the calibrated camera model's apparent diameter of a ball on the
    # ground at the row's ray (plan_clip's camera_model, from a calibration report's pose).
    zoom_size_source: str = "flat"
    lens_diam_px: tuple = (6.0, 10.0, 14.0, 22.0)
    lens_deg: tuple = (40.0, 44.0, 50.0, 56.0)
    lens_uncertain_deg_per_s: float = 4.0
    lens_lost_deg: float = 60.0
    lens_min_deg: float = 36.0
    lens_max_deg: float = 66.0
    lens_rate_deg_s: float = 6.0
    lens_accel_deg_s2: float = 12.0
    # pan / tilt: dead zone as a fraction of the half view, then the frame edge
    pan_dead_zone: float = 0.45
    pan_edge: float = 0.9
    tilt_dead_zone: float = 0.35
    tilt_edge: float = 0.85
    # Aim this share of the half view below the ball, so the ball sits above the middle.
    tilt_aim: float = 0.0
    # The same for play near the camera, reached where the view is 1.5 times its narrowest and
    # wider; negative aims above the ball, so that players behind it show. None: as far away.
    tilt_aim_near: float | None = None
    pan_speed_deg_s: float = 30.0
    pan_accel_deg_s2: float = 40.0
    tilt_speed_deg_s: float = 8.0
    tilt_accel_deg_s2: float = 20.0
    # L1 weights on first, second, third differences (per frame units)
    smooth: tuple = (2.0, 60.0, 600.0)
    lens_smooth: tuple = (4.0, 200.0, 2000.0)
    lens_dead_zone_deg: float = 2.5
    max_blank: float = 0.04  # planning margin under the 0.05 limit
    # Stay this far inside that range: stabilization moves the picture a little afterwards.
    blank_margin_deg: float = 0.0
    # Aim the camera at the ball track's flight arcs instead of their straight fill. Off: the
    # camera only has to keep a flight in view, and the arc would make it bob.
    camera_follows_flight_arc: bool = False
    blank_weight: float = 100.0
    side_margin_deg: float = 0.5
    edge_weight: float = 10.0
    lost_weight: float = 0.05
    chunk_frames: int = 3000
    chunk_overlap: int = 600
    # A camera axis no HiGHS algorithm can solve within the speed / acceleration caps fails
    # the plan unless this is set; then the caps are relaxed step by step (x2, x4, uncapped)
    # and each relaxation is listed in diagnostics.json "path_solve_fallbacks".
    relax_caps_on_failure: bool = False


@dataclass
class Rows:
    """Per detected frame: source-px rows ``(x, y, score)``, and which detector made each."""

    frames: np.ndarray
    times: np.ndarray
    rows: list
    source: list = field(default_factory=list)


def track_angles(xy, width, height, cfg: TrackConfig = TrackConfig()) -> np.ndarray:
    """Source pixels ``(M, 2)`` -> ``(M, 2)`` (yaw_deg, pitch_deg) the tracker works in.

    Ideal panorama by default; with ``cfg.angle_lens`` the ray of each pixel in that lens
    (per-half field of view, distortion and seam rotation), in the camera frame, so no pose
    or scale is needed. NaN where the lens has no ray (past its fold)."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if not len(xy):
        return np.zeros((0, 2))
    if not cfg.angle_lens:
        return np.array(
            [
                pixel_to_yaw_pitch(float(x), float(y), width, height, SRC_HFOV)
                for x, y in xy
            ],
            dtype=np.float64,
        ).reshape(-1, 2)
    from video_grouper.inference.camera_model import (  # noqa: PLC0415
        CameraModel,
        Lens,
        Pose,
    )

    if len(cfg.angle_lens) != 14:
        raise ValueError(f"angle_lens needs 14 numbers, got {len(cfg.angle_lens)}")
    cam = CameraModel(Lens.from_vector(cfg.angle_lens), Pose(), int(width), int(height))
    half = cam._half(xy[:, 0])
    r = cam._ideal_to_cam(cam.undistort(xy), half)
    right = half == 1
    if right.any():
        r[right] = r[right] @ cam._seam().T
    yaw = np.degrees(np.arctan2(r[:, 0], r[:, 2]))
    pitch = np.degrees(np.arctan2(r[:, 1], np.hypot(r[:, 0], r[:, 2])))
    return np.column_stack([yaw, pitch])


def angle_distance(a, b, great_circle: bool = False) -> np.ndarray:
    """Pairwise distance in degrees between angle rows ``a (M, 2)`` and ``b (N, 2)``."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 2)
    if not great_circle:
        return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)

    def unit(v):
        y, p = np.radians(v[:, 0]), np.radians(v[:, 1])
        return np.column_stack(
            [np.cos(p) * np.sin(y), np.sin(p), np.cos(p) * np.cos(y)]
        )

    dot = np.clip(unit(a) @ unit(b).T, -1.0, 1.0)
    return np.degrees(np.arccos(dot))


def expected_diameter(geometry, xy) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if not len(xy):
        return np.zeros(0)
    return np.asarray(geometry.expected_ball_diameter_px(xy), dtype=np.float64)


def camera_model_diameter(model, xy, ball_diameter_m) -> np.ndarray:
    """Apparent diameter (source px) of a ball resting at each pixel's ground point under a
    calibrated camera model; NaN where the ray does not meet the ground."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    out = np.full(len(xy), np.nan)
    if not len(xy):
        return out
    g = model.ground(xy)
    ok = np.all(np.isfinite(g), axis=1)
    if ok.any():
        out[ok] = model.expected_diameter_px(g[ok], diameter_m=float(ball_diameter_m))
    return out


def candidate_rows(balls, width, height) -> np.ndarray:
    """Stored normalised ball rows ``[x, y, score, diameter, flag]`` to source px rows."""
    arr = np.asarray(balls, dtype=np.float64).reshape(-1, 5)
    arr = arr[arr[:, 2] >= FLOOR]
    return np.c_[arr[:, 0] * width, arr[:, 1] * height, arr[:, 2]]


def route(b_rows, near_rows, geometry, hybrid: bool, canvas: NearCanvas | None = None):
    """Route by apparent size and retain strong B rows without nearby Near evidence."""
    out, src = [], []
    diameter_px = canvas.routing_diameter if canvas else NEAR_PX
    for b, n in zip(b_rows, near_rows if hybrid else [None] * len(b_rows), strict=True):
        b = np.asarray(b, dtype=np.float64).reshape(-1, 3)
        if hybrid:
            d = expected_diameter(geometry, b[:, :2])
            n = np.asarray(n, dtype=np.float64).reshape(-1, 3)
            n = n[n[:, 2] >= FLOOR]
            n = n[expected_diameter(geometry, n[:, :2]) >= diameter_px]
            in_near_band = d >= diameter_px  # unknown size stays with B
            if canvas is not None:
                top, bottom = canvas.band_rows
                in_near_band &= (b[:, 1] >= top) & (b[:, 1] < bottom)
                backup = np.flatnonzero(in_near_band & (b[:, 2] >= 0.30))
                reliable_near = n[n[:, 2] >= 0.30, :2]
                if not len(reliable_near):
                    # An empty or weak Near frame gives no evidence for suppressing B.
                    in_near_band[:] = False
                elif len(backup):
                    distance = np.linalg.norm(
                        b[backup, None, :2] - reliable_near[None, :, :], axis=2
                    )
                    backup = backup[~np.any(distance <= 2 * diameter_px, axis=1)]
                    b = b.copy()
                    b[backup, 2] *= 0.70
                    in_near_band[backup] = False
            b = b[~in_near_band]
        else:
            n = np.zeros((0, 3))
        out.append(np.r_[b, n])
        src.append(np.r_[np.zeros(len(b), int), np.ones(len(n), int)])
    return out, src


def corroborated_near_rows(b_rows, rows, sources, geometry, diameter_px=NEAR_PX):
    """Mark strong routed near detections that agree with a B detection in the same frame."""
    supported = []
    for b, candidates, source in zip(b_rows, rows, sources, strict=True):
        strong_b = b[b[:, 2] >= 0.30, :2]
        near = np.flatnonzero((source == 1) & (candidates[:, 2] >= 0.50))
        mask = np.zeros(len(candidates), dtype=bool)
        if len(strong_b) and len(near):
            xy = candidates[near, :2]
            distance = np.linalg.norm(xy[:, None, :] - strong_b[None, :, :], axis=2)
            diameter = expected_diameter(geometry, xy)
            # The field projection can extrapolate to very large sizes off the field.
            radius = np.minimum(diameter, 2 * diameter_px)
            mask[near] = np.isfinite(diameter) & np.any(
                distance <= radius[:, None], axis=1
            )
        supported.append(mask)
    return supported


def remove_fixed(
    times,
    rows,
    height,
    *,
    tight_radius: float = 0.0,
    tight_max_gap_s: float = 45.0,
    wide_pass: bool = True,
):
    marks = (
        fixed_response_rows(times, rows, height)
        if wide_pass
        else [np.zeros(len(r), dtype=bool) for r in rows]
    )
    if tight_radius > 0.0:
        tight = fixed_response_rows(
            times, rows, height, radius=tight_radius, max_gap_s=tight_max_gap_s
        )
        marks = [a | b for a, b in zip(marks, tight, strict=True)]
    kept = [r[~m] for r, m in zip(rows, marks, strict=True)]
    return kept, int(sum(m.sum() for m in marks))


def away_from_play(
    xy,
    angles,
    player_angles,
    geometry,
    cfg,
    field_yaw_span_deg=None,
    player_feet=None,
    outline=None,
):
    """Which finds lie far from the players: the ``play_zone_kth`` nearest is far off, and so is their middle.

    ``xy`` are the finds in source pixels and ``angles`` their ``track_angles``; the players are those on the
    field, ``player_feet`` in pixels. With fewer than 12 nothing can be said, and nothing is far. With
    ``play_only_beside`` nothing within ``outline``, the field in source pixels, or on its line is far."""
    if cfg.play_only_beside and outline is None:
        raise ValueError("play_only_beside needs the field outline")
    if len(player_angles) < 12 or not len(xy):
        return np.zeros(len(xy), dtype=bool)
    if cfg.play_only_beside:
        import cv2  # noqa: PLC0415

        field_px = np.asarray(outline, dtype=np.float32).reshape(-1, 1, 2)
        beside = np.array(
            [
                cv2.pointPolygonTest(field_px, (float(p[0]), float(p[1])), False) < 0
                for p in xy
            ]
        )
        anywhere = replace(cfg, play_only_beside=False)
        return beside & away_from_play(
            xy,
            angles,
            player_angles,
            geometry,
            anywhere,
            field_yaw_span_deg,
            player_feet,
        )
    scale = 1.0
    if (
        cfg.play_zone_scale_by_field
        and field_yaw_span_deg is not None
        and field_yaw_span_deg > 10.0
    ):
        scale = float(np.clip(field_yaw_span_deg / 135.0, 0.5, 1.5))
    kth = min(max(1, cfg.play_zone_kth), len(player_angles)) - 1
    distance = angle_distance(angles, player_angles, bool(cfg.great_circle))
    alone = np.partition(distance, kth, axis=1)[:, kth] > cfg.play_lonely_deg * scale
    middle = float(np.median(player_angles[:, 0]))
    away = alone & (np.abs(angles[:, 0] - middle) > cfg.play_center_deg * scale)
    if cfg.play_lonely_m <= 0.0 or player_feet is None:
        return away
    ground = geometry.image_to_world(np.asarray(xy, dtype=np.float64))
    players = geometry.image_to_world(np.asarray(player_feet, dtype=np.float64))
    size = np.array([geometry.field_length_m, geometry.field_width_m])
    # a ball in the air, or beyond the field, has no place on the ground here
    known = np.all((ground > -20.0) & (ground < size + 20.0), axis=1)
    metres = np.linalg.norm(ground[:, None, :] - players[None, :, :], axis=2)
    alone = np.partition(metres, kth, axis=1)[:, kth] > cfg.play_lonely_m
    along = np.abs(ground[:, 0] - float(np.median(players[:, 0])))
    return np.where(known, alone & (along > cfg.play_center_m), away)


def alone_on_the_field(
    rows,
    angles,
    player_angles,
    player_feet,
    geometry,
    cfg,
    outline,
    field_yaw_span_deg=None,
):
    """For every look, which finds within ``outline`` are far from the players on the ground (``play_alone_m``)."""
    import cv2  # noqa: PLC0415

    field_px = np.asarray(outline, dtype=np.float32).reshape(-1, 1, 2)
    ground = replace(
        cfg,
        play_only_beside=False,
        play_lonely_m=cfg.play_alone_m,
        play_center_m=cfg.play_alone_center_m,
    )
    out = []
    for k, r in enumerate(rows):
        within = [
            cv2.pointPolygonTest(field_px, (float(x), float(y)), False) >= 0
            for x, y in r[:, :2]
        ]
        out.append(
            np.array(within, dtype=bool)
            & away_from_play(
                r[:, :2],
                angles[k],
                player_angles[k],
                geometry,
                ground,
                field_yaw_span_deg,
                player_feet[k],
            )
        )
    return out


def lasting_stays(times, rows, alone, cfg):
    """Every stay of ``play_alone_s`` or longer, as ``[(look, its finds)]``, from each find it can begin with.

    Something stays while a next find within ``play_alone_px`` of the first one comes at most a second later.
    A look at which it is found there and is not ``alone`` ends it."""
    for k, first in enumerate(alone):
        for i in np.flatnonzero(first):
            held, last = [(k, np.array([i]))], k
            for j in range(k + 1, len(rows)):
                if times[j] - times[last] > 1.0:
                    break
                away = np.linalg.norm(rows[j][:, :2] - rows[k][i, :2], axis=1)
                there = away <= cfg.play_alone_px
                if not there.any():
                    continue
                if not (there & alone[j]).any():
                    break
                held.append((j, np.flatnonzero(there & alone[j])))
                last = j
            if times[last] - times[k] >= cfg.play_alone_s:
                yield held


def staying_alone(times, rows, alone, cfg):
    """For every look, which finds belong to something that stays in one place, alone, for ``play_alone_s``
    or longer. The seconds after a look count like those before it."""
    out = [np.zeros(len(r), dtype=bool) for r in rows]
    for held in lasting_stays(times, rows, alone, cfg):
        for j, which in held:
            out[j][which] = True
    return out


def signs_of_finds(
    times,
    rows,
    angles,
    player_angles,
    geometry,
    cfg,
    outline,
    field_yaw_span_deg=None,
):
    """The signs of ``find_cost`` for every find, from the same field, players and limits as the play zone."""
    import cv2  # noqa: PLC0415

    field_px = np.asarray(outline, dtype=np.float32).reshape(-1, 1, 2)
    scale = 1.0
    if cfg.play_zone_scale_by_field and (field_yaw_span_deg or 0.0) > 10.0:
        scale = float(np.clip(field_yaw_span_deg / 135.0, 0.5, 1.5))
    metre_px, metres_out, away = [], [], []
    for k, r in enumerate(rows):
        px = np.clip(expected_diameter(geometry, r[:, :2]), 3.0, 80.0) / BALL_M
        beyond = [
            -cv2.pointPolygonTest(field_px, (float(x), float(y)), True)
            for x, y in r[:, :2]
        ]
        metre_px.append(px)
        metres_out.append(np.asarray(beyond, dtype=float) / px)
        players = player_angles[k]
        if len(players) < 12 or not len(r):
            away.append(np.zeros(len(r)))
            continue
        kth = min(max(1, cfg.play_zone_kth), len(players)) - 1
        near = np.partition(
            angle_distance(angles[k], players, bool(cfg.great_circle)), kth, axis=1
        )[:, kth]
        middle = np.abs(angles[k][:, 0] - float(np.median(players[:, 0])))
        away.append(
            np.minimum(near / cfg.play_lonely_deg, middle / cfg.play_center_deg) / scale
        )
    return find_signs(times, rows, metre_px, metres_out, away, cfg.find_link_m_s)


def track_ball(
    times,
    rows,
    geometry,
    feet_world=None,
    cfg: TrackConfig = TrackConfig(),
    image_size=None,
    player_angles=None,
    field_yaw_span_deg=None,
    play_zone_support=None,
    gap_diameter_px=NEAR_PX,
    player_feet=None,
    outline=None,
):
    """Shortest path over rows. Return the index (or -1) and link flag per frame.

    ``play_zone_support`` marks candidates whose detector agreement waives the player prior.
    """
    n = len(times)
    step = float(np.median(np.diff(times))) if n > 1 else 0.2
    K = max(1, int(round(cfg.max_link_s / step)))
    use_angular = bool(cfg.angular_link and image_size is not None)
    pts = []
    gc = bool(use_angular and cfg.great_circle)

    def pair_dist(a, b):
        if use_angular:
            return angle_distance(a, b, gc)
        return np.linalg.norm(
            np.asarray(a)[:, None, :] - np.asarray(b)[None, :, :], axis=2
        )

    for r in rows:
        if use_angular:
            w_px, h_px = image_size
            pts.append(track_angles(r[:, :2] if len(r) else [], w_px, h_px, cfg))
        else:
            w = (
                geometry.image_to_world(np.asarray(r[:, :2], dtype=np.float64))
                if len(r)
                else np.zeros((0, 2))
            )
            pts.append(np.asarray(w, dtype=np.float64).reshape(-1, 2))
    angular_scales = None
    gap_support = None
    if use_angular and cfg.angular_scale_gaps_by_size:
        # At comparable physical speeds, a small, distant ball subtends less angular travel.
        # Bound the size prior, and retain the original allowance when size is unavailable.
        angular_scales = [
            np.clip(
                np.nan_to_num(
                    expected_diameter(geometry, r[:, :2]) / gap_diameter_px, nan=1.0
                ),
                0.30,
                1.0,
            )
            for r in rows
        ]
        gap_support = [np.zeros(len(r), dtype=int) for r in rows]
    graded = None
    if cfg.find_weights:
        if not use_angular or player_angles is None or outline is None:
            raise ValueError("find_weights needs angles, the players and the outline")
        graded = find_costs(
            signs_of_finds(
                times,
                rows,
                pts,
                player_angles,
                geometry,
                cfg,
                outline,
                field_yaw_span_deg,
            ),
            cfg.find_weights,
        )
    lasting = None
    if cfg.play_alone_s > 0.0 and cfg.play_zone_cost > 0.0:
        if not (use_angular and cfg.play_only_beside) or player_feet is None:
            raise ValueError("play_alone_s needs angles, play_only_beside and the feet")
        alone = alone_on_the_field(
            rows,
            pts,
            player_angles,
            player_feet,
            geometry,
            cfg,
            outline,
            field_yaw_span_deg,
        )
        lasting = staying_alone(times, rows, alone, cfg)
    emit = []
    for k, r in enumerate(rows):
        e = -np.log(np.clip(r[:, 2], 1e-3, 1.0)) if len(r) else np.zeros(0)
        bad = ~np.all(np.isfinite(pts[k]), axis=1)
        if graded is not None:
            e = graded[k]
        e = np.where(bad, np.inf, e)
        if graded is not None:
            pass
        elif not use_angular and feet_world is not None and len(r):
            feet = feet_world[k]
            if len(feet):
                dist = np.min(
                    np.linalg.norm(pts[k][:, None, :] - feet[None], axis=2), axis=1
                )
                lonely = (dist > cfg.lonely_m) & (r[:, 2] < 0.5)
                e = e + cfg.lonely_cost * lonely
        elif (
            use_angular
            and cfg.play_zone_cost > 0.0
            and player_angles is not None
            and len(r)
        ):
            out_of_play = away_from_play(
                r[:, :2],
                pts[k],
                player_angles[k],
                geometry,
                cfg,
                field_yaw_span_deg,
                None if player_feet is None else player_feet[k],
                outline,
            )
            if lasting is not None:
                out_of_play |= lasting[k]
            if play_zone_support is not None:
                out_of_play &= ~play_zone_support[k]
            e = e + cfg.play_zone_cost * out_of_play
        emit.append(e)
    speed_sigma = cfg.angular_speed_sigma_deg_s if use_angular else cfg.speed_sigma_mps
    pos_sigma = cfg.angular_pos_sigma_deg if use_angular else cfg.position_sigma_m
    max_speed = cfg.angular_max_speed_deg_s if use_angular else cfg.max_speed_mps
    cost = [np.full(len(r), np.inf) for r in rows]
    back = [np.full((len(r), 2), -1, dtype=np.int64) for r in rows]
    linked = [np.zeros(len(r), dtype=bool) for r in rows]
    best = np.full(n, np.inf)  # best path cost ending at a row of frame k
    best_arg = np.full(n, -1, dtype=np.int64)
    # A row is entered fresh (every earlier frame missed), by a restart after the best path
    # ending at any earlier frame k' (run_min = min of best[k'] - miss * k'), or by a link.
    run_min, run_arg = np.inf, -1
    for k in range(n):
        m = len(rows[k])
        start_cost = cfg.miss_cost * k
        restart = (
            run_min + cfg.miss_cost * (k - 1) + cfg.restart_cost
            if run_arg >= 0
            else np.inf
        )
        base = min(start_cost, restart)
        base_from = -1 if start_cost <= restart else run_arg
        if m:
            if (
                use_angular
                and cfg.restart_deg_cost > 0.0
                and run_arg >= 0
                and best_arg[run_arg] >= 0
                and restart < start_cost
            ):
                prev_pt = pts[run_arg][best_arg[run_arg]]
                dt_r = max(float(times[k] - times[run_arg]), 0.0)
                d_r = pair_dist(pts[k], prev_pt[None, :])[:, 0]
                restart_speed = max_speed
                if angular_scales is not None:
                    restart_speed = max_speed * np.maximum(
                        angular_scales[k], angular_scales[run_arg][best_arg[run_arg]]
                    )
                excess = np.maximum(0.0, d_r - restart_speed * dt_r)
                r_vec = restart + cfg.restart_deg_cost * excess
                use_r = r_vec < start_cost
                c = np.where(use_r, r_vec, start_cost) + emit[k]
                bk = np.column_stack(
                    [
                        np.where(use_r, run_arg, -1).astype(np.int64),
                        np.full(m, -1, dtype=np.int64),
                    ]
                )
            else:
                c = base + emit[k]
                bk = np.tile([base_from, -1], (m, 1))
            lk = np.zeros(m, dtype=bool)
            for kp in range(max(0, k - K), k):
                if not len(rows[kp]):
                    continue
                dt = times[k] - times[kp]
                d = pair_dist(pts[k], pts[kp])
                gap_scale: float | np.ndarray = 1.0
                if angular_scales is not None and k - kp > 1:
                    gap_scale = np.maximum(
                        angular_scales[k][:, None], angular_scales[kp][None, :]
                    )
                travel_time = dt * gap_scale
                sigma = speed_sigma * travel_time + pos_sigma
                tr = 0.5 * (d / sigma) ** 2
                tr = np.where(d > max_speed * travel_time + pos_sigma, np.inf, tr)
                if gap_support is not None:
                    nearby = d <= 2 * pos_sigma
                    if k - kp > 1:
                        # A long link cannot skip two detections that support staying
                        # near its source, then use those frames to justify a jump away.
                        tr = np.where(
                            ~nearby & (gap_support[kp][None, :] >= 2), np.inf, tr
                        )
                    gap_support[kp] += np.any(
                        nearby & (rows[k][:, 2][:, None] >= 0.30), axis=0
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
        # update the restart source with this frame's best end
        if np.isfinite(best[k]):
            val = best[k] - cfg.miss_cost * k
            if val < run_min:
                run_min, run_arg = val, k
    # end: best row end plus misses to the clip end, or all misses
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
            if kp >= 0 and j < 0:  # restart from the best end of frame kp
                k, i = int(kp), int(best_arg[kp])
            else:
                k, i = int(kp), int(j)
    return choice, is_link


def ball_series(
    times, rows, choice, is_link, geometry, cfg: TrackConfig = TrackConfig()
):
    """Per detected frame: ball source px (NaN if lost) and confidence in [0, 1]."""
    n = len(times)
    xy = np.full((n, 2), np.nan)
    conf = np.zeros(n)
    for k in range(n):
        if choice[k] >= 0:
            xy[k] = rows[k][choice[k], :2]
            conf[k] = 1.0
    have = np.flatnonzero(choice >= 0)
    for a, b in zip(have[:-1], have[1:], strict=True):
        gap = times[b] - times[a]
        if b - a > 1 and is_link[b] and gap <= cfg.interp_max_s:
            if cfg.angular_link:
                for k in range(a + 1, b):
                    f = (times[k] - times[a]) / gap
                    xy[k] = xy[a] + f * (xy[b] - xy[a])
                    conf[k] = max(
                        0.3,
                        1.0
                        - min(times[k] - times[a], times[b] - times[k])
                        / cfg.interp_max_s,
                    )
            else:
                wa = geometry.image_to_world(xy[a][None])[0]
                wb = geometry.image_to_world(xy[b][None])[0]
                for k in range(a + 1, b):
                    f = (times[k] - times[a]) / gap
                    w = wa + f * (wb - wa)
                    xy[k] = geometry.world_to_image(w[None])[0]
                    conf[k] = max(
                        0.3,
                        1.0
                        - min(times[k] - times[a], times[b] - times[k])
                        / cfg.interp_max_s,
                    )
    return xy, conf


def lift_flights(
    times, rows, choice, is_link, xy, geometry, cfg: TrackConfig, image_size=None
):
    """The ball track with each bridged gap that was a flight lifted onto its gravity arc.

    ``xy`` is :func:`ball_series`'s straight fill. Returns the lifted copy and a per-frame flag.
    A gap is lifted only when its own candidates show the ball in the air
    (:func:`~video_grouper.inference.flight_arc.flight_supported`).
    """
    out = np.array(xy, dtype=np.float64, copy=True)
    lifted = np.zeros(len(times), dtype=bool)
    if not cfg.flight_arc:
        return out, lifted
    have = np.flatnonzero(choice >= 0)
    for a, b in zip(have[:-1], have[1:], strict=True):
        gap = times[b] - times[a]
        if b - a <= 1 or not is_link[b] or gap > cfg.interp_max_s:
            continue
        ks = np.arange(a + 1, b)
        chord = out[ks]
        if not np.all(np.isfinite(chord)):
            continue
        offsets = arc_offsets_px(geometry, chord, times[ks] - times[a], gap, image_size)
        diameter = expected_diameter(geometry, chord)
        if flight_supported(chord, offsets, [rows[k] for k in ks], diameter):
            out[ks] = chord + offsets
            lifted[ks] = True
    return out, lifted


def players_center(boxes, width, height, polygon_px=None) -> np.ndarray:
    """Median feet x and y of the detected players per detected frame (NaN if none).

    When ``polygon_px`` is given, prefers players whose feet lie within 80 px of the
    field outline (falling back to all boxes if fewer than 4 are in-field).
    """
    poly = (
        np.asarray(polygon_px, dtype=np.float32).reshape(-1, 1, 2)
        if polygon_px is not None
        else None
    )
    out = np.full((len(boxes), 2), np.nan)
    for k, b in enumerate(boxes):
        b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
        if len(b):
            fx = (b[:, 0] + b[:, 2]) / 2 * width
            fy = b[:, 3] * height
            if poly is not None:
                import cv2  # noqa: PLC0415

                margin_px = -0.037 * height
                keep = [
                    i
                    for i in range(len(b))
                    if cv2.pointPolygonTest(poly, (float(fx[i]), float(fy[i])), True)
                    > margin_px
                ]
                if len(keep) >= 4:
                    fx, fy = fx[keep], fy[keep]
            out[k] = [np.median(fx), np.median(fy)]
    return out


def infield_player_feet(boxes, width, height, polygon_px) -> list:
    """Per frame: the source pixels (x, y) of player feet within 80 px of the polygon."""
    import cv2  # noqa: PLC0415

    poly = np.asarray(polygon_px, dtype=np.float32).reshape(-1, 1, 2)
    margin_px = -0.037 * height
    out = []
    for b in boxes:
        b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
        pts = []
        for row in b:
            fx = float((row[0] + row[2]) * 0.5 * width)
            fy = float(row[3] * height)
            if cv2.pointPolygonTest(poly, (fx, fy), True) > margin_px:
                pts.append((fx, fy))
        out.append(pts)
    return out


def infield_player_angles(boxes, width, height, polygon_px, cfg=None) -> list:
    """Per frame: (M, 2) panorama (yaw_deg, pitch_deg) of player feet within 80 px of polygon
    (in ``cfg.angle_lens`` angles when given, as :func:`track_angles`)."""
    out = []
    for pts in infield_player_feet(boxes, width, height, polygon_px):
        if cfg is not None and cfg.angle_lens:
            ang = track_angles(pts, width, height, cfg)
            ang = ang[np.all(np.isfinite(ang), axis=1)]
        else:
            ang = np.asarray(
                [pixel_to_yaw_pitch(x, y, width, height, SRC_HFOV) for x, y in pts],
                dtype=np.float64,
            ).reshape(-1, 2)
        out.append(ang)
    return out


def feet_world(boxes, width, height, geometry):
    out = []
    for b in boxes:
        b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
        feet = (
            np.c_[(b[:, 0] + b[:, 2]) / 2 * width, b[:, 3] * height]
            if len(b)
            else np.zeros((0, 2))
        )
        w = geometry.image_to_world(feet) if len(feet) else np.zeros((0, 2))
        w = np.asarray(w).reshape(-1, 2)
        out.append(w[np.all(np.isfinite(w), axis=1)])
    return out


def _diff(n, order):
    d = sp.eye(n, format="csr")
    for _ in range(order):
        d = d[1:] - d[:-1]
    return d


# Tried in order when a solve fails: ``(method, options, cap_scale, relaxes_caps)``. The first
# three re-solve the same problem with another HiGHS algorithm (the default dual simplex can
# stop with a numerical "Solve error" on a feasible problem), so their answer is the exact
# optimum. The rest relax the hard speed and acceleration caps and are tried only when the
# caller allows it (``PathConfig.relax_caps_on_failure``). The last leaves only the box bounds
# and the chunk head; the head holds values the previous chunk solved inside the same bounds,
# so it always has a solution, and the head is never freed (that would jump at the seam).
SOLVE_LADDER: tuple[tuple[str, dict[str, bool], float | None, bool], ...] = (
    ("highs", {}, 1.0, False),
    ("highs-ipm", {}, 1.0, False),
    ("highs-ds", {"presolve": False}, 1.0, False),
    ("highs-ipm", {}, 2.0, True),
    ("highs-ipm", {}, 4.0, True),
    ("highs-ipm", {}, None, True),
)


def l1_path(
    tiers,
    lo,
    hi,
    smooth,
    speed,
    accel,
    fixed_head=None,
    log=None,
    label="",
    relax_caps=False,
):
    """Solve one axis.

    ``tiers``: list of ``(target, half_width, weight, side)`` arrays/scalars; each adds a
    slack ``s >= 0`` with ``target - half - s <= y <= target + half + s`` (``side`` +1 keeps
    only the lower bound ``y >= target - half - s``, -1 only the upper) at cost
    ``weight * s``. ``smooth``: weights on |D1|, |D2|, |D3|. ``speed``/``accel``: caps per
    frame. ``fixed_head``: values for the first few frames (chunk continuity).

    A failed solve is retried down ``SOLVE_LADDER``: other algorithms first, then (only with
    ``relax_caps``) looser caps. A solve that needed a retry is appended to ``log`` (a list)
    as ``{"axis": label, "failed": [...], "solved_with": {...}}``. Without ``relax_caps`` a
    problem no algorithm solves raises, so caps are never broken unasked."""
    failures = []
    for method, options, cap_scale, relaxes in SOLVE_LADDER:
        if relaxes and not relax_caps:
            break
        c, a, b, var_bounds, n = _l1_problem(
            tiers,
            lo,
            hi,
            smooth,
            None if cap_scale is None else speed * cap_scale,
            None if cap_scale is None else accel * cap_scale,
            fixed_head,
        )
        res = linprog(
            c, A_ub=a, b_ub=b, bounds=var_bounds, method=method, options=options
        )
        step = {
            "method": method,
            "presolve": options.get("presolve", True),
            "cap_scale": cap_scale,
        }
        if res.status == 0:
            if failures and log is not None:
                log.append({"axis": label, "failed": failures, "solved_with": step})
            return res.x[:n]
        failures.append(
            {**step, "status": int(res.status), "message": str(res.message)}
        )
    hint = (
        "" if relax_caps else " (PathConfig.relax_caps_on_failure allows looser caps)"
    )
    raise RuntimeError(f"camera path solve failed ({label}){hint}: {failures}")


def _l1_problem(tiers, lo, hi, smooth, speed, accel, fixed_head):
    """The linear program of ``l1_path``: ``(c, A_ub, b_ub, bounds, n)``. A cap of None
    leaves that difference order uncapped."""
    n = len(lo)
    blocks_c, rows_a, rows_b = [], [], []
    nvar = n
    var_bounds = [(lo[i], hi[i]) for i in range(n)]
    if fixed_head is not None:
        for i, v in enumerate(fixed_head):
            var_bounds[i] = (v, v)
    cols = []  # (offset, size)
    for target, half, weight, side in tiers:
        target = np.broadcast_to(np.asarray(target, dtype=float), (n,))
        half = np.broadcast_to(np.asarray(half, dtype=float), (n,))
        weight = np.broadcast_to(np.asarray(weight, dtype=float), (n,))
        use = np.flatnonzero((weight > 0) & np.isfinite(target))
        if not len(use):
            continue
        m = len(use)
        off = nvar
        nvar += m
        cols.append((off, m))
        blocks_c.append(weight[use])
        var_bounds += [(0, None)] * m
        sel = sp.csr_matrix((np.ones(m), (np.arange(m), use)), shape=(m, n))
        slack = sp.identity(m, format="csr")
        if side >= 0:  # y >= target - half - s  ->  -y - s <= -(target - half)
            rows_a.append(("y", -sel, off, -slack))
            rows_b.append(-(target[use] - half[use]))
        if side <= 0:  # y <= target + half + s
            rows_a.append(("y", sel, off, -slack))
            rows_b.append(target[use] + half[use])
    caps = (speed, accel, None)
    for order, (w, cap) in enumerate(zip(smooth, caps, strict=True), start=1):
        if n <= order:
            continue
        d = _diff(n, order)
        m = d.shape[0]
        off = nvar
        nvar += m
        blocks_c.append(np.full(m, w))
        var_bounds += [(0, cap)] * m
        rows_a.append(("y", d, off, -sp.identity(m, format="csr")))
        rows_b.append(np.zeros(m))
        rows_a.append(("y", -d, off, -sp.identity(m, format="csr")))
        rows_b.append(np.zeros(m))
    mats = []
    for _, ymat, off, aux in rows_a:
        m = ymat.shape[0]
        left = sp.csr_matrix((m, off - n)) if off > n else None
        right = (
            sp.csr_matrix((m, nvar - off - aux.shape[1]))
            if nvar - off - aux.shape[1]
            else None
        )
        parts = (
            [ymat]
            + ([left] if left is not None else [])
            + [aux]
            + ([right] if right is not None else [])
        )
        mats.append(sp.hstack(parts, format="csr"))
    a = sp.vstack(mats, format="csr")
    b = np.concatenate(rows_b)
    c = np.concatenate([np.zeros(n)] + blocks_c)
    return c, a, b, var_bounds, n


def l1_path_chunked(
    tiers,
    lo,
    hi,
    smooth,
    speed,
    accel,
    chunk,
    overlap,
    log=None,
    label="",
    relax_caps=False,
):
    if not 0 <= overlap < chunk - 3:
        raise ValueError(f"chunk overlap {overlap} must be below chunk {chunk} - 3")
    n = len(lo)
    if n <= chunk:
        return l1_path(
            tiers,
            lo,
            hi,
            smooth,
            speed,
            accel,
            log=log,
            label=label,
            relax_caps=relax_caps,
        )
    out = np.zeros(n)
    start, head = 0, None
    while start < n:
        end = min(n, start + chunk)
        sl = slice(start, end)
        sub = [
            tuple(
                np.broadcast_to(np.asarray(v, dtype=float), (n,))[sl] if i < 3 else v
                for i, v in enumerate(t)
            )
            for t in tiers
        ]
        y = l1_path(
            sub,
            lo[sl],
            hi[sl],
            smooth,
            speed,
            accel,
            fixed_head=head,
            log=log,
            label=f"{label} updates {start}-{end}",
            relax_caps=relax_caps,
        )
        keep = end if end == n else end - overlap
        out[start:keep] = y[: keep - start]
        if keep == n:
            break
        head = out[keep - 3 : keep].copy()
        start = keep - 3
    return out


# Threads for the blank-edge checks in :func:`blank_bounds`.
BLANK_THREADS = max(1, min(8, os.cpu_count() or 1))


def blank_bounds(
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
    """Per frame, the pitch range whose rendered view samples at most ``max_blank`` outside
    the source, for the solved pan and lens. Measured on every ``step``-th frame with the
    renderer's own view at low output resolution; a frame takes the tighter bound of its
    two measured neighbours. Aiming higher than the low bound shows sky past the top cap."""
    from video_grouper.inference.field_geometry import field_lateral_yaw_extent
    from video_grouper.pipeline.steps.render import (
        RenderStepConfig,
        _frame_view,
        _project_maps,
        _resolve_geometry,
    )

    cfg = RenderStepConfig(render_experiment_projection=reference_projection)
    polygon = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    if geometry_cache is None:
        geometry = _resolve_geometry(width, height, cfg, polygon)
    else:
        # A rolling caller owns this cache for one recording. Keep the large,
        # constant leveling maps out of global state and across window solves.
        key = (width, height, reference_projection, polygon.tobytes())
        if key not in geometry_cache:
            geometry_cache[key] = _resolve_geometry(width, height, cfg, polygon)
        geometry = geometry_cache[key]
    low, high = field_lateral_yaw_extent(polygon, width, geometry.src_hfov_deg)
    half = geometry.src_hfov_deg / 2
    yaw_min = max(low - cfg.render_yaw_padding_deg, -half)
    yaw_max = min(high + cfg.render_yaw_padding_deg, half)
    cfg.render_output_width, cfg.render_output_height = 384, 216
    n = len(pan)
    idx = np.unique(np.r_[np.arange(0, n, step), n - 1])

    def blank(i, pitch):
        x, y = yaw_pitch_to_pixel(float(pan[i]), float(pitch), width, height, SRC_HFOV)
        command = (round(x, 1), round(y, 1), round(float(lens[i]), 2))
        params, yaw = _frame_view(
            command,
            geometry,
            cfg,
            yaw_min,
            yaw_max,
            width,
            height,
            cfg.render_output_width,
            cfg.render_output_height,
        )
        map_x, map_y = _project_maps(geometry, cfg, params, yaw)
        valid = (map_x >= 0) & (map_x <= width - 1)
        valid &= (map_y >= 0) & (map_y <= height - 1)
        return float(np.count_nonzero(~valid) / valid.size)

    def bounds_at(i) -> tuple[float, float]:
        mid = 0.0 if blank(i, 0.0) <= max_blank else None
        if mid is None:  # find any feasible pitch on a coarse scan
            grid = np.linspace(lo, hi, 25)
            ok = [p for p in grid if blank(i, p) <= max_blank]
            mid = float(np.median(ok)) if ok else 0.0
        a, b = lo, mid  # lowest feasible pitch: blank(a) > max, blank(b) <= max
        if blank(i, a) <= max_blank:
            low_i = a
        else:
            for _ in range(10):
                m = (a + b) / 2
                a, b = (a, m) if blank(i, m) <= max_blank else (m, b)
            low_i = b
        a, b = mid, hi
        if blank(i, b) <= max_blank:
            high_i = b
        else:
            for _ in range(10):
                m = (a + b) / 2
                a, b = (m, b) if blank(i, m) <= max_blank else (a, m)
            high_i = a
        return low_i, high_i

    # Each measured frame is independent and the warp maps release the GIL, so
    # frames run on threads; the result is the same as one after another.
    with ThreadPoolExecutor(BLANK_THREADS, thread_name_prefix="blank-bounds") as pool:
        bounds = list(pool.map(bounds_at, idx))
    low = np.array([pair[0] for pair in bounds], dtype=float)
    high = np.array([pair[1] for pair in bounds], dtype=float)
    low_f = np.full(n, lo)
    high_f = np.full(n, hi)
    for j in range(len(idx)):
        a = idx[j]
        b = idx[j + 1] if j + 1 < len(idx) else n
        nxt = min(j + 1, len(idx) - 1)
        low_f[a:b] = max(low[j], low[nxt])
        high_f[a:b] = min(high[j], high[nxt])
    high_f = np.maximum(high_f, low_f)
    return low_f, high_f


def to_frames(update_frames, values, frames):
    """Linear interpolation of per-update values onto every source frame (NaN-aware)."""
    values = np.asarray(values, dtype=float)
    out = np.full((len(frames),) + values.shape[1:], np.nan)
    for c in range(values.shape[1] if values.ndim > 1 else 1):
        v = values[:, c] if values.ndim > 1 else values
        ok = np.isfinite(v)
        if ok.sum() < 2:
            continue
        col = np.interp(frames, update_frames[ok], v[ok])
        # NaN where the nearest update on either side is NaN
        idx = np.searchsorted(update_frames, frames, side="right") - 1
        idx = np.clip(idx, 0, len(v) - 1)
        nxt = np.clip(idx + 1, 0, len(v) - 1)
        col[~(ok[idx] & ok[nxt])] = np.nan
        if values.ndim > 1:
            out[:, c] = col
        else:
            out[:] = col
    return out


def plan_clip(
    obs,
    near,
    g_start,
    g_end,
    *,
    field_size: FieldSize,
    hybrid=True,
    track_cfg=TrackConfig(),
    path_cfg=PathConfig(),
    override_rows=None,
    camera_model=None,
    near_canvas: NearCanvas | None = None,
    recover_camera_track: bool = False,
    limit_camera_holds: bool = False,
    reference_projection: bool = True,
    axis_solver=None,
    geometry_cache=None,
    play_center=None,
    pitch_bounds=None,
):
    """Plan a camera path for global frames ``[g_start, g_end)``.

    ``obs``: observation window (``frames``, ``times``, ``balls``, ``player_boxes``,
    ``field``, ``width``, ``height``), the stored B and person rows of a whole half.
    ``near``: ``{frame: [[x_px, y_px, score], ...]}`` near-band rows (hybrid only).
    ``near_canvas``: calibrated Near crop and scale, if recorded by the detector.
    ``recover_camera_track``: guard unsupported transfers before camera planning.
    ``limit_camera_holds``: expire camera hints from the original departure
    even when a later proposal causes a retrospective hold.
    The caller resolves the field and ball dimensions from recording metadata before planning.
    Set reference_projection to the renderer's projection mode for the planned output.
    Rolling windows can supply an axis_solver with the l1_path_chunked signature
    to fix prior samples, and a per-recording geometry_cache for blank_bounds.
    An optional play_center supplies a framing preference in source pixels for
    each picture. It replaces the aim only, preserving the original ball track
    for scoring. A fixed-lens caller can supply a cached pitch_bounds solver.
    ``camera_model``: a :class:`~video_grouper.inference.camera_model.CameraModel` with the
    game's pose, needed when ``path_cfg.zoom_size_source == "camera_model"``."""
    if path_cfg.zoom_size_source not in ("flat", "camera_model"):
        raise ValueError(f"unknown zoom_size_source {path_cfg.zoom_size_source!r}")
    if path_cfg.zoom_size_source == "camera_model" and camera_model is None:
        raise ValueError('zoom_size_source "camera_model" needs a camera_model')
    started = time.monotonic()
    width, height = obs["width"], obs["height"]
    if near_canvas is not None and (
        not hybrid or near_canvas.source_size != (width, height)
    ):
        raise ValueError("Near detector calibration does not match the hybrid source")
    polygon = np.asarray(obs["field"], dtype=np.float32).reshape(-1, 2) * [
        width,
        height,
    ]
    geometry = build_field_geometry(
        polygon.astype(np.float32),
        field_length_m=field_size.length_m,
        field_width_m=field_size.width_m,
        ball_diameter_m=field_size.ball_diameter_m,
        image_size=(width, height) if near_canvas else None,
    )
    if not geometry.valid:
        raise ValueError("Invalid field geometry")
    frames = np.asarray(obs["frames"])
    times = np.asarray(obs["times"], dtype=float)
    b_candidates = [candidate_rows(b, width, height) for b in obs["balls"]]
    # fixed responses are found over the whole half, then the clip is cut
    b_all, removed = remove_fixed(
        times,
        b_candidates,
        height,
        tight_radius=track_cfg.fixed_tight_radius,
        tight_max_gap_s=track_cfg.fixed_tight_max_gap_s,
        wide_pass=track_cfg.fixed_wide_pass,
    )
    inside = (frames >= g_start) & (frames < g_end)
    if not inside.any():
        raise ValueError("No detected frames in the clip")
    # The track is found over the clip plus a margin on each side, so its ends have the
    # same context as the middle. Both arms see the same rows in the margin: the hybrid arm
    # needs near rows for every detected frame of the padded span.
    pad = int(round(track_cfg.pad_s / max(float(np.median(np.diff(times))), 1e-6)))
    first, last = np.flatnonzero(inside)[[0, -1]]
    span = np.arange(max(0, first - pad), min(len(frames), last + pad + 1))
    in_clip = inside[span]
    b_span = [b_all[k] for k in span]
    near_candidates = None
    near_rows = None
    near_removed = 0
    play_zone_support = None
    if override_rows is not None:
        rows = [
            np.asarray(override_rows[k], dtype=np.float64).reshape(-1, 3) for k in span
        ]
        sources = [np.zeros(len(r), int) for r in rows]
    else:
        if hybrid:
            missing = [int(f) for f in frames[span] if str(int(f)) not in near]
            if missing:
                raise ValueError(
                    f"Near rows missing for {len(missing)} detected frames of the padded span "
                    f"{int(frames[span[0]])}..{int(frames[span[-1]])}, first {missing[0]}"
                )
            near_candidates = [
                np.asarray(near[str(int(frames[k]))], dtype=np.float64).reshape(-1, 3)
                for k in span
            ]
            # the same fixed-response rule as for B, over the span the near rows cover
            near_rows, near_removed = remove_fixed(
                times[span],
                near_candidates,
                height,
                tight_radius=track_cfg.fixed_tight_radius,
                tight_max_gap_s=track_cfg.fixed_tight_max_gap_s,
                wide_pass=track_cfg.fixed_wide_pass,
            )
        rows, sources = route(b_span, near_rows, geometry, hybrid, near_canvas)
        if (
            hybrid
            and track_cfg.play_zone_detector_agreement
            and track_cfg.play_zone_cost > 0.0
        ):
            diameter_px = near_canvas.routing_diameter if near_canvas else NEAR_PX
            play_zone_support = corroborated_near_rows(
                b_span, rows, sources, geometry, diameter_px
            )
    span_boxes = [obs["player_boxes"][k] for k in span]
    feet = feet_world(span_boxes, width, height, geometry)
    p_angles = (
        infield_player_angles(span_boxes, width, height, polygon, track_cfg)
        if track_cfg.angular_link
        and (track_cfg.play_zone_cost > 0.0 or track_cfg.find_weights)
        else None
    )
    p_feet = (
        infield_player_feet(span_boxes, width, height, polygon)
        if p_angles is not None
        and (track_cfg.play_lonely_m > 0.0 or track_cfg.play_alone_s > 0.0)
        else None
    )
    f_yaw_span = None
    if track_cfg.play_zone_scale_by_field:
        from video_grouper.inference.field_geometry import (  # noqa: PLC0415
            field_lateral_yaw_extent,
        )

        lo_y, hi_y = field_lateral_yaw_extent(polygon, width, SRC_HFOV)
        f_yaw_span = float(hi_y - lo_y)
    choice, is_link = track_ball(
        times[span],
        rows,
        geometry,
        feet,
        track_cfg,
        image_size=(width, height),
        player_angles=p_angles,
        field_yaw_span_deg=f_yaw_span,
        play_zone_support=play_zone_support,
        gap_diameter_px=NEAR_PX * width / NATIVE[0] if near_canvas else NEAR_PX,
        player_feet=p_feet,
        outline=polygon,
    )
    ball_xy, conf = ball_series(times[span], rows, choice, is_link, geometry, track_cfg)
    straight = ball_xy.copy()
    arc_xy, lifted = lift_flights(
        times[span],
        rows,
        choice,
        is_link,
        straight,
        geometry,
        track_cfg,
        image_size=(width, height),
    )
    recovery = None
    if recover_camera_track:
        from video_grouper.inference.continuity_recovery import (
            expire_camera_hints,
            recover_track,  # noqa: PLC0415
        )

        recovery_b = (
            rows if override_rows is not None else [b_candidates[k] for k in span]
        )
        ball_xy, conf, recovery = recover_track(
            frames[span],
            times[span],
            in_clip,
            ball_xy,
            conf,
            raw_b=recovery_b,
            raw_near=near_candidates,
            filtered_b=rows if override_rows is not None else b_span,
            filtered_near=near_rows,
            track_cfg=track_cfg,
            path_cfg=path_cfg,
            image_size=(width, height),
            polygon=polygon,
            geometry=geometry,
        )
        if limit_camera_holds:
            ball_xy, conf, expired = expire_camera_hints(
                frames[span],
                times[span],
                ball_xy,
                conf,
                recovery,
                4 * track_cfg.interp_max_s,
            )
            recovery["expired_frames"] = expired

    # the arc stands where the recovery left the straight fill as it was
    lifted &= np.all(ball_xy == straight, axis=1)
    ball_est = np.where(lifted[:, None], arc_xy, ball_xy)
    if path_cfg.camera_follows_flight_arc:
        ball_xy = ball_est
    sel = span[in_clip]
    f_upd, t_upd = frames[sel], times[sel]
    rows = [r for r, c in zip(rows, in_clip, strict=True) if c]
    sources = [s for s, c in zip(sources, in_clip, strict=True) if c]
    choice, is_link = choice[in_clip], is_link[in_clip]
    ball_xy, conf = ball_xy[in_clip], conf[in_clip]
    ball_est, lifted = ball_est[in_clip], lifted[in_clip]
    boxes = [obs["player_boxes"][k] for k in sel]
    crowd = players_center(
        boxes,
        width,
        height,
        polygon_px=polygon if track_cfg.play_zone_cost > 0.0 else None,
    )

    # --- per update targets, then onto every frame
    diam = np.full(len(sel), np.nan)
    have = np.all(np.isfinite(ball_xy), axis=1)
    if path_cfg.zoom_size_source == "camera_model":
        diam[have] = camera_model_diameter(
            camera_model, ball_xy[have], field_size.ball_diameter_m
        )
    else:
        diam[have] = expected_diameter(geometry, ball_xy[have])
    if path_cfg.view_width_m > 0.0:
        ball_d_m = max(float(field_size.ball_diameter_m), 0.05)
        diam_fill = np.nan_to_num(
            diam, nan=float(np.nanmedian(diam)) if np.isfinite(diam).any() else 10.0
        )
        lens = (
            (diam_fill / float(width)) * SRC_HFOV * (path_cfg.view_width_m / ball_d_m)
        )
        lens = np.clip(lens, path_cfg.lens_min_deg, path_cfg.lens_max_deg)
    else:
        lens = np.interp(
            np.nan_to_num(diam, nan=path_cfg.lens_diam_px[1]),
            path_cfg.lens_diam_px,
            path_cfg.lens_deg,
        )
    # widen while the ball position is bridged, wide while lost
    since = np.zeros(len(sel))
    last = -np.inf
    for k in range(len(sel)):
        if conf[k] >= 1.0:
            last = t_upd[k]
        since[k] = t_upd[k] - last
    lens = np.where(
        conf >= 1.0,
        lens,
        lens + path_cfg.lens_uncertain_deg_per_s * np.minimum(since, 3.0),
    )
    lens = np.where(have, lens, path_cfg.lens_lost_deg)
    all_frames = np.arange(g_start, g_end)
    fps = (
        (f_upd[-1] - f_upd[0]) / max(t_upd[-1] - t_upd[0], 1e-9)
        if len(f_upd) > 1
        else 20.0
    )
    bf = to_frames(f_upd, ball_xy, all_frames)
    cf = np.nan_to_num(to_frames(f_upd, conf, all_frames), nan=0.0)
    lf = to_frames(f_upd, lens, all_frames)
    lf = np.where(np.isfinite(lf), lf, path_cfg.lens_lost_deg)
    pf = to_frames(f_upd, crowd, all_frames)
    n = len(all_frames)
    if play_center is not None:
        pf = np.asarray(play_center, dtype=float)
        if pf.shape != (n, 2) or not np.isfinite(pf).all():
            raise ValueError("Expected one finite play center per picture")
        bf = np.full_like(pf, np.nan)
        lf = np.full(n, path_cfg.lens_lost_deg)

    def angles(xy):
        yaw = np.full(len(xy), np.nan)
        pitch = np.full(len(xy), np.nan)
        ok = np.all(np.isfinite(xy), axis=1)
        for i in np.flatnonzero(ok):
            yaw[i], pitch[i] = pixel_to_yaw_pitch(
                float(xy[i, 0]), float(xy[i, 1]), width, height, SRC_HFOV
            )
        return yaw, pitch

    ball_yaw, ball_pitch = angles(bf)
    crowd_yaw, crowd_pitch = angles(pf)
    # fill any crowd gaps by holding the nearest value
    for arr in (crowd_yaw, crowd_pitch):
        ok = np.isfinite(arr)
        if ok.any():
            arr[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), arr[ok])
        else:
            arr[:] = 0.0
    ball_ok = np.isfinite(ball_yaw)
    w_ball = np.where(ball_ok, cf, 0.0)
    w_lost = np.where(ball_ok, 0.0, path_cfg.lost_weight)

    # --- lens: never narrower than asked (strongly), and as narrow as asked (weakly)
    per_s = 1.0 / fps
    solve_log: list[dict] = []  # solves that needed another algorithm or relaxed caps
    solve_axis = l1_path_chunked if axis_solver is None else axis_solver
    lens_path = solve_axis(
        [
            (lf, path_cfg.lens_dead_zone_deg, 1.0, 0),
            (lf, path_cfg.lens_dead_zone_deg, 10.0, +1),
        ],
        np.full(n, path_cfg.lens_min_deg),
        np.full(n, path_cfg.lens_max_deg),
        path_cfg.lens_smooth,
        path_cfg.lens_rate_deg_s * per_s,
        path_cfg.lens_accel_deg_s2 * per_s * per_s,
        path_cfg.chunk_frames,
        path_cfg.chunk_overlap,
        log=solve_log,
        label="lens",
        relax_caps=path_cfg.relax_caps_on_failure,
    )
    half_h = lens_path / 2
    half_v = half_h * 9 / 16
    pan = solve_axis(
        [
            (ball_yaw, path_cfg.pan_dead_zone * half_h, w_ball, 0),
            (ball_yaw, path_cfg.pan_edge * half_h, path_cfg.edge_weight * w_ball, 0),
            (crowd_yaw, path_cfg.pan_dead_zone * half_h, w_lost, 0),
            # keep the view's sides inside the panorama (soft, like the blank range)
            (
                SRC_HFOV / 2 - half_h - path_cfg.side_margin_deg,
                0.0,
                path_cfg.blank_weight,
                -1,
            ),
            (
                -SRC_HFOV / 2 + half_h + path_cfg.side_margin_deg,
                0.0,
                path_cfg.blank_weight,
                +1,
            ),
        ],
        np.full(n, -SRC_HFOV / 2),
        np.full(n, SRC_HFOV / 2),
        path_cfg.smooth,
        path_cfg.pan_speed_deg_s * per_s,
        path_cfg.pan_accel_deg_s2 * per_s * per_s,
        path_cfg.chunk_frames,
        path_cfg.chunk_overlap,
        log=solve_log,
        label="pan",
        relax_caps=path_cfg.relax_caps_on_failure,
    )
    pitch_lim = SRC_HFOV * height / width / 2
    solve_bounds = blank_bounds if pitch_bounds is None else pitch_bounds
    tilt_lo, tilt_hi = solve_bounds(
        polygon,
        width,
        height,
        pan,
        lens_path,
        -pitch_lim,
        pitch_lim,
        path_cfg.max_blank,
        reference_projection=reference_projection,
        geometry_cache=geometry_cache,
    )
    aim = np.full(n, path_cfg.tilt_aim)
    if path_cfg.tilt_aim_near is not None:
        narrowest = path_cfg.lens_min_deg
        aim = np.interp(
            lens_path,
            [narrowest, 1.5 * narrowest],
            [path_cfg.tilt_aim, path_cfg.tilt_aim_near],
        )
    if path_cfg.blank_margin_deg:
        spare = np.clip((tilt_hi - tilt_lo) / 2, 0.0, path_cfg.blank_margin_deg)
        tilt_lo, tilt_hi = tilt_lo + spare, tilt_hi - spare
    tilt = solve_axis(
        [
            (
                ball_pitch + aim * half_v,
                path_cfg.tilt_dead_zone * half_v,
                w_ball,
                0,
            ),
            (ball_pitch, path_cfg.tilt_edge * half_v, path_cfg.edge_weight * w_ball, 0),
            (crowd_pitch, path_cfg.tilt_dead_zone * half_v, w_lost, 0),
            # the blank-share range is soft: hard bounds that move faster than the
            # tilt caps would make the fit infeasible
            (tilt_lo, 0.0, path_cfg.blank_weight, +1),
            (tilt_hi, 0.0, path_cfg.blank_weight, -1),
        ],
        np.full(n, -pitch_lim),
        np.full(n, pitch_lim),
        path_cfg.smooth,
        path_cfg.tilt_speed_deg_s * per_s,
        path_cfg.tilt_accel_deg_s2 * per_s * per_s,
        path_cfg.chunk_frames,
        path_cfg.chunk_overlap,
        log=solve_log,
        label="tilt",
        relax_caps=path_cfg.relax_caps_on_failure,
    )
    commands = []
    for i in range(n):
        x, y = yaw_pitch_to_pixel(
            float(pan[i]), float(tilt[i]), width, height, SRC_HFOV
        )
        commands.append([float(x), float(y), float(lens_path[i])])
    diag = {
        "hybrid": hybrid,
        "field_size_m": {
            "length": field_size.length_m,
            "width": field_size.width_m,
            "source": field_size.source,
            "ball_diameter": field_size.ball_diameter_m,
        },
        "detected_frames": int(len(sel)),
        "fixed_rows_removed_whole_half": removed,
        "fixed_near_rows_removed_span": near_removed,
        "rows_by_detector": {
            "b": int(sum((s == 0).sum() for s in sources)),
            "near": int(sum((s == 1).sum() for s in sources)),
        },
        "tracked_frames": int((choice >= 0).sum()),
        "tracked_near_rows": int(
            sum(sources[k][choice[k]] == 1 for k in range(len(sel)) if choice[k] >= 0)
        ),
        "bridged_frames": int(((conf > 0) & (conf < 1)).sum()),
        "flight_arc_frames": int(lifted.sum()),
        "lost_frames": int((~have).sum()),
        "restarts": int(((choice >= 0) & ~is_link).sum()),
        "fps": fps,
        "seconds": time.monotonic() - started,
        "track_config": asdict(track_cfg),
        "path_config": asdict(path_cfg),
        "path_solve_fallbacks": solve_log,
    }
    if recovery is not None:
        diag["camera_track_recovery"] = recovery
    track = {
        "frames": f_upd.tolist(),
        "ball_xy": [
            None if not np.all(np.isfinite(p)) else [float(p[0]), float(p[1])]
            for p in ball_est
        ],
        "confidence": conf.tolist(),
    }
    return commands, diag, track


def config_from_overrides(overrides):
    """``TrackConfig`` and ``PathConfig`` with the given field overrides
    (``{"track": {...}, "path": {...}}``). An unknown section or field is an error, so a
    misspelt setting cannot silently fall back to its default."""
    unknown = set(overrides) - {"track", "path"}
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    out = []
    for name, cls in (("track", TrackConfig), ("path", PathConfig)):
        given = dict(overrides.get(name, {}))
        bad = set(given) - {f.name for f in fields(cls)}
        if bad:
            raise ValueError(f"unknown {name} settings: {sorted(bad)}")
        given = {k: tuple(v) if isinstance(v, list) else v for k, v in given.items()}
        out.append(replace(cls(), **given))
    return tuple(out)
