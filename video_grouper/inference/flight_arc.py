"""Gravity arc for a ball flight the detector lost.

When the ball is in the air the detector often loses it, and a tracker that knows the launch
and the landing (the framer works offline) used to fill the gap with a straight line. A real
flight between two observed points at times ``0`` and ``T`` follows that straight line plus a
vertical lift of ``g * t * (T - t) / 2`` metres, whatever the heights of its two ends (a
header, a volley or a keeper's hands): the parabola minus its chord. Horizontal motion is the
straight fill the caller already has.

The lift is turned into image pixels without a fitted camera height (the fitted heights are
not trusted, ``training/docs/BALL_GEOMETRY_PHYSICS.md`` G8):

- **How many pixels a metre is** comes from the field geometry's expected ball diameter at
  the chord's point on the image, divided by the ball's real diameter.
- **Which way is up** comes from the field outline. Fitting the outline on viewing rays gives
  the ground plane's normal in the camera's frame; a world vertical is drawn along that
  normal, so a tilted or rolled camera lifts the ball along its own vertical, not straight
  up the image.

Only gaps whose own weak detector candidates sit on the arc are lifted
(:func:`flight_supported`): a ball hidden behind a player or rolling keeps the straight fill.

The arc is an estimate of where the ball is, for the track and for finding the ball again. The
framer's camera keeps planning from the straight fill (``experiment_framer.plan_clip``).
"""

import numpy as np

from video_grouper.inference.world_geometry import (
    PANORAMA_SRC_HFOV_DEG,
    FieldGeometry,
    PanoramaProjection,
    _fit_ray_homography,
    _touchline_world_points,
)

GRAVITY_MPS2 = 9.81
_IMAGE_UP = np.array([0.0, -1.0])


def lift_m(t: np.ndarray, duration: float, g: float = GRAVITY_MPS2) -> np.ndarray:
    """Height (m) of a ballistic flight above its chord at elapsed times ``t`` of ``duration``."""
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, max(float(duration), 0.0))
    return 0.5 * g * t * (float(duration) - t)


def _ground_down(
    geom: FieldGeometry, image_size: tuple[int, int] | None, src_hfov_deg: float
) -> tuple[PanoramaProjection, np.ndarray] | None:
    """The panorama and the ground plane's unit normal (camera frame, pointing at the ground)
    from the outline fitted on viewing rays, or ``None``."""
    if geom.polygon is None or image_size is None:
        return None
    proj = PanoramaProjection(int(image_size[0]), int(image_size[1]), src_hfov_deg)
    h = _fit_ray_homography(
        proj.pixels_to_rays(np.asarray(geom.polygon, dtype=np.float64)),
        _touchline_world_points(geom.field_length_m, geom.field_width_m),
        geom.field_length_m,
        geom.field_width_m,
    )
    if h is None or not np.all(np.isfinite(h[2])) or not np.linalg.norm(h[2]):
        return None
    # The third row of a ray-to-ground homography is the plane's normal, and the fit fixes
    # its sign so every ground ray has a positive product with it: it points at the ground.
    return proj, h[2] / np.linalg.norm(h[2])


def up_directions(
    geom: FieldGeometry,
    pts_xy: np.ndarray,
    image_size: tuple[int, int] | None,
    src_hfov_deg: float = PANORAMA_SRC_HFOV_DEG,
) -> np.ndarray:
    """Unit image vector (``(M, 2)``, y down) along which a world vertical rises at each pixel.

    Straight up the image when the outline or the image size is missing or the fit fails.
    """
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    out = np.tile(_IMAGE_UP, (len(pts), 1))
    fit = _ground_down(geom, image_size, src_hfov_deg) if len(pts) else None
    if fit is None:
        return out
    proj, down = fit
    rays = proj.pixels_to_rays(pts)
    step = proj.rays_to_pixels(rays - 1e-3 * down) - proj.rays_to_pixels(rays)
    norm = np.linalg.norm(step, axis=1, keepdims=True)
    ok = np.isfinite(norm[:, 0]) & (norm[:, 0] > 0)
    out[ok] = step[ok] / norm[ok]
    return out


def arc_offsets_px(
    geom: FieldGeometry,
    chord_xy: np.ndarray,
    t: np.ndarray,
    duration: float,
    image_size: tuple[int, int] | None,
    g: float = GRAVITY_MPS2,
) -> np.ndarray:
    """Pixel offsets (``(M, 2)``) that lift the straight fill ``chord_xy`` onto a flight's arc.

    ``t`` is each point's time since the launch row and ``duration`` the launch-to-landing time,
    both in seconds from real frame times. Zero where the geometry gives no scale.
    """
    chord = np.asarray(chord_xy, dtype=np.float64).reshape(-1, 2)
    if not len(chord) or not geom.valid:
        return np.zeros_like(chord)
    px_per_m = geom.expected_ball_diameter_px(chord) / float(geom.ball_diameter_m)
    px_per_m = np.where(np.isfinite(px_per_m) & (px_per_m > 0), px_per_m, 0.0)
    rise = lift_m(t, duration, g) * px_per_m
    return up_directions(geom, chord, image_size) * rise[:, None]


def flight_supported(
    chord_xy: np.ndarray,
    offsets_px: np.ndarray,
    candidates: list[np.ndarray],
    diameter_px: np.ndarray,
) -> bool:
    """Whether a gap's own detector candidates show a flight rather than a ball on the ground.

    A gap the tracker bridges is just as often a ball hidden behind a player or rolling past
    weak detections, and lifting those makes them worse. The detector keeps weak candidates on
    a ball in the air (they score too low to be chosen), so the gap is lifted only when, on the
    frames where the arc stands clear of the chord (by two match radii), more frames hold a
    candidate on the arc's side of the chord, at 0.4 to 2.5 times the predicted rise, than hold
    one on the chord. A match radius is 1.5 expected diameters, at least 6 px.

    ``candidates[k]`` is frame ``k``'s ``(M, >=2)`` candidate pixels; ``offsets_px`` comes from
    :func:`arc_offsets_px` and ``diameter_px`` is the expected ball diameter at the chord.
    """
    on_arc = on_chord = 0
    for c, o, rows, d in zip(
        chord_xy, offsets_px, candidates, diameter_px, strict=True
    ):
        rise = float(np.linalg.norm(o))
        radius = max(1.5 * float(d), 6.0) if np.isfinite(d) else 6.0
        rows = np.asarray(rows, dtype=np.float64)
        if rise < 2 * radius or rows.ndim != 2 or not len(rows):
            continue
        up = o / rise
        rel = rows[:, :2] - c
        along = rel @ up
        across = np.abs(rel @ np.array([-up[1], up[0]]))
        near = across <= radius
        on_arc += bool(np.any(near & (along >= 0.4 * rise) & (along <= 2.5 * rise)))
        on_chord += bool(np.any(near & (np.abs(along) <= radius)))
    return on_arc >= 1 and on_arc > on_chord
