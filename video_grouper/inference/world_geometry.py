"""Zero-touch field-plane geometry: image <-> world meters from the field polygon.

Everything the world-model needs about *where the ball can be* is derived from
the auto-detected 10-point field polygon — no user marking, no calibration:

1. **Ground-plane homography** mapping image pixels <-> field-plane metric
   coordinates, fit from the 10 boundary points (the two touchlines) against a
   field rectangle of known/assumed dimensions.
2. **Geometric ball-size(location) prior** — the apparent pixel diameter of a
   real 0.22 m ball at any field location, computed by projecting a ball-sized
   ground segment through the homography. This is the size-consistency
   discriminator that geometrically rejects the look-alikes the appearance
   detector false-fires on (a 50 px player blob *cannot* be the ball in the far
   field where the ball must be ~8 px). Unlike ``field_warp.build_field_warp``
   it needs **no measured detections** — pure geometry, so it works zero-touch
   on a brand-new game the moment the field is detected.
3. **Field + dome support** — the in-bounds region (polygon + margin) plus an
   upward image margin for the airborne "dome" above the field.

When the field polygon is missing or degenerate this degrades **gracefully** to
a neutral geometry: support accepts everywhere and the size prior is a uniform
fallback, so a poor field detection never breaks ball detection outright (the
manual polygon-refine + re-render path is the rare escape hatch, handled
upstream).

Polygon layout (from ``video_grouper.inference.field_detector``)::

       9---8---7---6---5     far sideline  (top of image, world_y = field_width)
      /                 \\
     0---1---2---3---4         near sideline (bottom of image, world_y = 0)

near sideline: index 0 (left) .. 4 (right);  far sideline: index 5 (right) .. 9 (left).

**Panorama fallback.** The source is an equirectangular ~180 degree panorama
(``cylindrical_view``), not a pinhole image, so straight touchlines bow. Seen from
a moderate distance the bow is mild and one planar homography on pixels fits well
enough (the usual case, kept exactly as it was). When the camera stands close to
the near touchline, the near line bows so hard that no planar homography on pixels
fits it. Then, and only when the caller passes the frame size, the homography is
fit on viewing rays instead: each pixel becomes a unit ray under the same
equirectangular model the framer uses, and rays to a ground plane map to it by an
exact homography. ``FieldGeometry.panorama`` records which space the homography
is in; callers use ``image_to_world`` / ``world_to_image`` and never the matrices.

Pure numpy + cv2 (no torch / onnxruntime) so it imports at both training and
inference time.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import cv2
import numpy as np


def polygon_sha256(polygon: np.ndarray) -> str:
    """Fingerprint the ordered field coordinates for media-bound artifacts."""
    points = np.asarray(polygon, dtype="<f8")
    return sha256(points.tobytes(order="C")).hexdigest()


# Real-world ball diameter. Size 5 (regulation, U12+) = 0.22 m; size 4 ~ 0.20 m.
SOCCER_BALL_DIAMETER_M = 0.22

# Assumed field dimensions when metric scale has not been auto-estimated from
# markings (goal width 7.32 m, penalty box, center circle). Reasonable youth
# 11v11 defaults; the homography *topology* is independent of these, only the
# metric outputs (and the physics thresholds downstream) scale with them.
DEFAULT_FIELD_LENGTH_M = 95.0
DEFAULT_FIELD_WIDTH_M = 60.0

# Neutral fallback apparent ball size (px) used when there is no valid polygon.
DEFAULT_FALLBACK_BALL_PX = 8.0

# Minimum polygon area (px^2) to be considered a real field, not a degenerate
# sliver from a bad detection.
MIN_POLYGON_AREA_PX = 50_000.0

# Max acceptable mean reprojection error (px) of the assumed equal-spaced world
# rectangle mapped back through the fitted homography vs the actual polygon; above
# this the fit is rejected as unusable and geometry degrades to neutral.
#
# CALIBRATION (measured on real held-out polygons, 2026-07-11): the detector's 10
# touchline points are NOT at exact 0.25 intervals, so even a GOOD polygon fits the
# idealized equal-spaced rectangle only coarsely — ~250-500 px mean error — and
# least-squares absorbs moderate corruption (heavy jitter still ~350-450 px). The
# reprojection error therefore cannot separate a good polygon from a subtly-bad one;
# it is a CATASTROPHE gate only. The threshold is set well above the good+corrupted
# band so a real polygon is never wrongly rejected (which would collapse the whole
# metric tracker), while singular / non-finite / absurd (>1000 px) fits still fall
# back gracefully. A precise geometric sanity check (polygon ordering/convexity) is
# a possible future upgrade if stronger rejection is needed.
MAX_REPROJ_ERROR_PX = 1000.0

# Horizontal field of view of the source panorama, as the framer assumes
# (``render_src_hfov_deg`` in pipeline/steps/render.py). Used only by the panorama
# fallback fit; pixels are square, so the vertical field of view is
# ``hfov * src_h / src_w``.
PANORAMA_SRC_HFOV_DEG = 180.0


def _apply_homography(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to ``(M, 2)`` points in float64.

    Done by hand (not ``cv2.perspectiveTransform``) to keep full float64
    precision for round-trip tests.
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    hom = np.concatenate([pts, np.ones((pts.shape[0], 1))], axis=1) @ h.T
    w = hom[:, 2:3]
    # Guard against division by ~0 at the horizon (points on the field never hit
    # this, but a caller may probe outside the field). Preserve sign: for a small
    # NEGATIVE w, np.sign(w)*1e-12 + 1e-12 collapsed to exactly 0.0 -> inf/nan,
    # the very failure this guard exists to prevent.
    w = np.where(np.abs(w) < 1e-12, np.where(w < 0.0, -1e-12, 1e-12), w)
    return hom[:, :2] / w


def _apply_ray_homography(h: np.ndarray, rays: np.ndarray) -> np.ndarray:
    """Map ``(M, 3)`` viewing rays through a ray->world homography to ``(M, 2)``.

    The same divide-by-w guard as :func:`_apply_homography`.
    """
    hom = np.asarray(rays, dtype=np.float64).reshape(-1, 3) @ h.T
    w = hom[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, np.where(w < 0.0, -1e-12, 1e-12), w)
    return hom[:, :2] / w


@dataclass(frozen=True)
class PanoramaProjection:
    """Equirectangular source panorama: pixel <-> unit viewing ray.

    Same model as ``cylindrical_view.pixel_to_yaw_pitch``: column is linear in
    yaw over ``hfov_deg``, row is linear in pitch over ``hfov_deg * src_h /
    src_w``, both centered on the frame. Rays are ``(x right, y down, z forward)``.
    """

    src_w: int
    src_h: int
    hfov_deg: float = PANORAMA_SRC_HFOV_DEG

    def __post_init__(self) -> None:
        if self.src_w <= 0 or self.src_h <= 0 or not 0.0 < self.hfov_deg <= 360.0:
            raise ValueError(f"invalid panorama projection: {self}")

    @property
    def _deg_per_px(self) -> float:
        return self.hfov_deg / self.src_w

    def pixels_to_rays(self, pts_xy: np.ndarray) -> np.ndarray:
        """``(M, 2)`` source pixels -> ``(M, 3)`` unit rays."""
        pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
        yaw = np.deg2rad((pts[:, 0] - self.src_w / 2.0) * self._deg_per_px)
        pitch = np.deg2rad((pts[:, 1] - self.src_h / 2.0) * self._deg_per_px)
        cp = np.cos(pitch)
        return np.column_stack([cp * np.sin(yaw), np.sin(pitch), cp * np.cos(yaw)])

    def rays_to_pixels(self, rays: np.ndarray) -> np.ndarray:
        """``(M, 3)`` rays (any length) -> ``(M, 2)`` source pixels."""
        r = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
        yaw = np.degrees(np.arctan2(r[:, 0], r[:, 2]))
        pitch = np.degrees(np.arctan2(r[:, 1], np.hypot(r[:, 0], r[:, 2])))
        return np.column_stack(
            [
                yaw / self._deg_per_px + self.src_w / 2.0,
                pitch / self._deg_per_px + self.src_h / 2.0,
            ]
        )


def _fit_ray_homography(
    rays: np.ndarray, world: np.ndarray, length_m: float, width_m: float
) -> np.ndarray | None:
    """Least-squares (DLT) homography from ``(N, 3)`` rays to ``(N, 2)`` world.

    World is scaled to a unit square for conditioning; rays are unit already.
    The sign is fixed so every input ray maps with a positive scale (the rays
    point at the ground in front of the camera); returns ``None`` when the fit
    is degenerate or the input rays do not agree on that sign.
    """
    wn = world / np.array([length_m, width_m])
    rows = []
    for (a, b, c), (x, y) in zip(rays, wn, strict=True):
        rows.append([a, b, c, 0.0, 0.0, 0.0, -x * a, -x * b, -x * c])
        rows.append([0.0, 0.0, 0.0, a, b, c, -y * a, -y * b, -y * c])
    try:
        hn = np.linalg.svd(np.asarray(rows))[2][-1].reshape(3, 3)
    except np.linalg.LinAlgError:
        return None
    h = np.diag([length_m, width_m, 1.0]) @ hn
    scale = rays @ h[2]
    if not np.all(np.isfinite(scale)) or np.any(np.abs(scale) < 1e-12):
        return None
    if np.all(scale < 0):
        h = -h
    elif not np.all(scale > 0):
        return None
    return h


def _polygon_ordering_ok(poly: np.ndarray) -> bool:
    """True iff the 10-point polygon matches the near/far index convention.

    Convention (field_detector, _touchline_world_points): points 0-4 = NEAR
    touchline (bottom of image, left->right), 5-9 = FAR touchline (top,
    right->left). A near/far flip still fits a perfectly valid homography, so
    the reprojection catastrophe-gate cannot catch it — but it silently INVERTS
    ``field_depth`` and the size prior (found the hard way: 4 flipped 2024
    polygons, EXP-BALL-66 / DECISIONS 2026-07-22). Checks, all from perspective
    geometry of a ground-level camera:

    - near line is LOWER in the image than the far line (greater image y);
    - near line is WIDER than the far line (foreshortening: far_w < near_w);
    - near chain runs left->right, far chain right->left.
    """
    near, far = poly[0:5], poly[5:10]
    if near[:, 1].mean() <= far[:, 1].mean():
        return False  # near touchline above far -> flipped / raw-rotation space
    near_w = abs(near[4, 0] - near[0, 0])
    far_w = abs(far[0, 0] - far[4, 0])
    if near_w <= 0 or far_w >= near_w:
        return False  # far line wider than near -> near/far swapped
    if near[0, 0] >= near[4, 0] or far[0, 0] <= far[4, 0]:
        return False  # chain direction violates the index convention
    return True


def _touchline_world_points(length_m: float, width_m: float) -> np.ndarray:
    """World coords of the 10 boundary points (equally spaced on each touchline).

    Near touchline at ``world_y = 0`` (index 0 left .. 4 right), far touchline at
    ``world_y = width`` (index 5 right .. 9 left). World X runs 0..length along
    the touchline.
    """
    near_x = np.array([0.0, 0.25, 0.5, 0.75, 1.0]) * length_m
    far_x = np.array([1.0, 0.75, 0.5, 0.25, 0.0]) * length_m  # right -> left
    near = np.column_stack([near_x, np.zeros(5)])
    far = np.column_stack([far_x, np.full(5, width_m)])
    return np.concatenate([near, far], axis=0)  # (10, 2)


@dataclass(frozen=True)
class FieldGeometry:
    """Zero-touch field geometry derived from the field polygon.

    Build once per game (the camera is fixed) via :func:`build_field_geometry`
    and reuse across all frames. When ``valid`` is False the object is a neutral
    fallback (no homography) whose support accepts everywhere and whose size
    prior is uniform.

    Attributes:
        polygon: ``(10, 2)`` field polygon in source pixels, or ``None``.
        h_img2world: ``3x3`` image->world homography, or ``None`` if neutral.
        h_world2img: ``3x3`` world->image homography, or ``None`` if neutral.
        field_length_m: Assumed/estimated field length (world X extent).
        field_width_m: Assumed/estimated field width (world Y extent).
        ball_diameter_m: Real ball diameter used for the size prior.
        valid: True if a usable homography was fit; False = neutral fallback.
        fallback_ball_px: Uniform apparent ball size used when neutral.
        panorama: ``None`` when the homographies map image pixels (the usual
            planar fit). Set when the planar fit failed and the panorama
            fallback was used: the homographies then map viewing rays under
            this projection, so read positions only through
            ``image_to_world`` / ``world_to_image``.
    """

    polygon: np.ndarray | None
    h_img2world: np.ndarray | None
    h_world2img: np.ndarray | None
    field_length_m: float
    field_width_m: float
    ball_diameter_m: float
    valid: bool
    fallback_ball_px: float
    panorama: PanoramaProjection | None = None

    # ---- coordinate transforms --------------------------------------------

    def image_to_world(self, pts_xy: np.ndarray) -> np.ndarray:
        """Map source pixel ``(x, y)`` to field-plane metric ``(X, Y)``.

        Assumes the points lie on the ground plane. ``(M, 2)`` in, ``(M, 2)``
        out. Raises if the geometry is neutral (no homography).
        """
        if not self.valid or self.h_img2world is None:
            raise ValueError("image_to_world requires a valid (non-neutral) geometry")
        if self.panorama is not None:
            rays = self.panorama.pixels_to_rays(pts_xy)
            return _apply_ray_homography(self.h_img2world, rays)
        return _apply_homography(self.h_img2world, pts_xy)

    def world_to_image(self, pts_xy: np.ndarray) -> np.ndarray:
        """Map field-plane metric ``(X, Y)`` to source pixel ``(x, y)``."""
        if not self.valid or self.h_world2img is None:
            raise ValueError("world_to_image requires a valid (non-neutral) geometry")
        if self.panorama is not None:
            pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
            hom = np.concatenate([pts, np.ones((pts.shape[0], 1))], axis=1)
            return self.panorama.rays_to_pixels(hom @ self.h_world2img.T)
        return _apply_homography(self.h_world2img, pts_xy)

    def _world_to_image_beside(self, ref_rays: np.ndarray):
        """``world_to_image`` taking each ray on the side of ``ref_rays``.

        A homography fixes a ray only up to sign. ``world_to_image`` takes the
        side that looks at the ground, which for a pixel above the horizon is the
        opposite direction (``image_to_world`` gives the ground point behind the
        camera), so the size prior there would be measured half a turn away, and
        across the yaw wrap. Like the planar fit, which maps such a pixel back
        to itself, this keeps the round trip on the pixel's own side.
        """
        assert self.panorama is not None and self.h_world2img is not None
        proj, h = self.panorama, self.h_world2img

        def to_image(pts_xy: np.ndarray) -> np.ndarray:
            pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
            hom = np.concatenate([pts, np.ones((pts.shape[0], 1))], axis=1)
            rays = hom @ h.T
            rays = np.where(
                np.sum(rays * ref_rays, axis=1, keepdims=True) < 0, -rays, rays
            )
            return proj.rays_to_pixels(rays)

        return to_image

    # ---- size prior (the geometric discriminator) -------------------------

    def expected_ball_diameter_px(self, pts_xy: np.ndarray) -> np.ndarray:
        """Apparent ball diameter (px) at each source pixel location.

        Projects a ``ball_diameter_m`` ground segment centered at each point
        (averaged over the world-X and world-Y orientations) back to image
        pixels. Larger near the camera (bottom of image), smaller in the far
        field (top) — the perspective gradient, derived purely from geometry.

        ``(M, 2)`` or ``(2,)`` in; returns ``(M,)``. Neutral geometry returns
        the uniform ``fallback_ball_px`` for every point.
        """
        pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
        if not self.valid:
            return np.full(pts.shape[0], self.fallback_ball_px)

        world = self.image_to_world(pts)  # (M, 2)
        to_image = self.world_to_image
        if self.panorama is not None:
            to_image = self._world_to_image_beside(self.panorama.pixels_to_rays(pts))
        half = self.ball_diameter_m / 2.0
        sizes = np.empty(pts.shape[0], dtype=np.float64)
        for axis in (0, 1):  # world-X then world-Y oriented segment
            off = np.zeros((1, 2))
            off[0, axis] = half
            img_plus = to_image(world + off)
            img_minus = to_image(world - off)
            seg = np.linalg.norm(img_plus - img_minus, axis=1)
            sizes = seg if axis == 0 else (sizes + seg)
        return sizes / 2.0

    def size_consistency_logprob(
        self,
        pts_xy: np.ndarray,
        observed_diameter_px: np.ndarray,
        rel_sigma: float = 0.5,
    ) -> np.ndarray:
        """Log-likelihood that a blob of ``observed_diameter_px`` is the ball.

        Gaussian in log-size: a candidate whose apparent size grossly mismatches
        the geometric expectation at its location (e.g. a player-sized blob in
        the far field) is heavily penalized. ``rel_sigma`` is the std of
        ``log(observed/expected)`` (0.5 ~ a factor of ~1.65 tolerance).

        Neutral geometry returns zeros (no size information → no penalty).
        """
        pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
        obs = np.asarray(observed_diameter_px, dtype=np.float64).reshape(-1)
        if not self.valid:
            return np.zeros(pts.shape[0])
        expected = np.clip(self.expected_ball_diameter_px(pts), 1e-3, None)
        obs = np.clip(obs, 1e-3, None)
        z = np.log(obs / expected) / rel_sigma
        return -0.5 * z * z

    # ---- support region ----------------------------------------------------

    def is_in_support(
        self,
        pts_xy: np.ndarray,
        margin_px: float = 50.0,
        dome_px: float = 0.0,
    ) -> np.ndarray:
        """Boolean mask: is each point in the field + dome support region.

        Uses ``cv2.pointPolygonTest`` against the field polygon with a soft
        ``margin_px`` (covers throw-ins / balls on the line). ``dome_px`` adds an
        extra *upward* (toward smaller y / the far field) tolerance for airborne
        balls that appear above the far touchline. Neutral geometry accepts
        everywhere.

        ``(M, 2)`` or ``(2,)`` in; returns ``(M,)`` bool.
        """
        pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
        if self.polygon is None:
            return np.ones(pts.shape[0], dtype=bool)

        poly = self.polygon.reshape(-1, 1, 2).astype(np.float32)
        out = np.empty(pts.shape[0], dtype=bool)
        far_top = float(self.polygon[:, 1].min())  # smallest y = far edge
        for i, (x, y) in enumerate(pts):
            dist = cv2.pointPolygonTest(poly, (float(x), float(y)), True)
            inside = dist >= -margin_px
            # Airborne dome: accept points above the far edge within dome_px.
            if not inside and dome_px > 0.0 and (far_top - dome_px) <= y < far_top:
                inside = True
            out[i] = inside
        return out


def build_field_geometry(
    polygon: np.ndarray | None,
    field_length_m: float = DEFAULT_FIELD_LENGTH_M,
    field_width_m: float = DEFAULT_FIELD_WIDTH_M,
    ball_diameter_m: float = SOCCER_BALL_DIAMETER_M,
    fallback_ball_px: float = DEFAULT_FALLBACK_BALL_PX,
    image_size: tuple[int, int] | None = None,
    src_hfov_deg: float = PANORAMA_SRC_HFOV_DEG,
) -> FieldGeometry:
    """Build :class:`FieldGeometry` from an auto-detected 10-point polygon.

    Never raises. Degrades in two independent stages:

    - **Support** (the field/dome region) is available whenever the polygon is a
      finite ``(10, 2)`` of sufficient area — it only needs the polygon as a
      perimeter, so it works even for a human-edited polygon whose point ordering
      doesn't match the equal-spacing assumption.
    - **Metric homography + size prior** additionally require the near/far
      point-ordering convention (``_polygon_ordering_ok`` — a flipped polygon
      would fit a valid homography with a BACKWARDS size prior) and a clean
      homography fit (low reprojection error). If either fails, ``valid`` is
      False and the size prior falls back to uniform, but support still works.

    The planar fit on pixels is tried first and, when it passes, is the result
    exactly as before. Only when it fails the reprojection gate and
    ``image_size`` is given is the panorama fallback tried: the same fit on
    viewing rays (module docstring), held to the same pixel gate.

    Args:
        polygon: ``(10, 2)`` field polygon in source pixels, or ``None``.
        field_length_m: World X extent (touchline length).
        field_width_m: World Y extent (near->far distance).
        ball_diameter_m: Real ball diameter for the size prior.
        fallback_ball_px: Uniform apparent ball size when the homography is unfit.
        image_size: ``(width, height)`` of the source frame the polygon is in.
            Enables the panorama fallback; without it only the planar fit runs.
        src_hfov_deg: Horizontal field of view of the source panorama.
    """
    poly_support: np.ndarray | None = None
    if polygon is not None:
        poly = np.asarray(polygon, dtype=np.float64)
        if (
            poly.shape == (10, 2)
            and np.all(np.isfinite(poly))
            and abs(cv2.contourArea(poly.astype(np.float32))) >= MIN_POLYGON_AREA_PX
        ):
            poly_support = poly

    h_img2world: np.ndarray | None = None
    h_world2img: np.ndarray | None = None
    panorama: PanoramaProjection | None = None
    # Ordering gate BEFORE the metric fit: a near/far-flipped polygon fits a
    # perfectly valid homography (the reprojection gate cannot see it) but its
    # field_depth + size prior come out BACKWARDS. Support keeps working (it
    # only needs the perimeter); the metric stage degrades to neutral.
    if poly_support is not None and _polygon_ordering_ok(poly_support):
        world = _touchline_world_points(field_length_m, field_width_m)
        h, _ = cv2.findHomography(poly_support, world, 0)
        if h is not None:
            try:
                h_inv = np.linalg.inv(h)
            except np.linalg.LinAlgError:
                h_inv = None
            if h_inv is not None:
                # Measure the FIT quality: map the assumed equal-spaced world
                # rectangle back to image through the fitted inverse and compare to
                # the actual polygon (pixels, matching MAX_REPROJ_ERROR_PX). A
                # crooked / mis-ordered / foreshortened polygon cannot match the
                # rectangle, so its fit error is large and the homography is
                # rejected (-> neutral geometry + uniform size prior).
                # NB: round-tripping poly -> world -> poly through h and its own
                # algebraic inverse is the identity (err ~ 1e-11) and measures
                # nothing — it made this gate a no-op that always passed.
                reproj = _apply_homography(h_inv, world)
                if np.all(np.isfinite(reproj)):
                    err = float(np.mean(np.linalg.norm(reproj - poly_support, axis=1)))
                    if err <= MAX_REPROJ_ERROR_PX:
                        h_img2world, h_world2img = h, h_inv

        if (
            h_img2world is None
            and image_size is not None
            and bool(np.all(np.isfinite(image_size)))
            and min(int(image_size[0]), int(image_size[1])) > 0
            and 0.0 < src_hfov_deg <= 360.0
        ):
            proj = PanoramaProjection(
                int(image_size[0]), int(image_size[1]), float(src_hfov_deg)
            )
            h_ray = _fit_ray_homography(
                proj.pixels_to_rays(poly_support), world, field_length_m, field_width_m
            )
            if h_ray is not None:
                try:
                    h_ray_inv = np.linalg.inv(h_ray)
                except np.linalg.LinAlgError:
                    h_ray_inv = None
                if h_ray_inv is not None:
                    # Same measure as the planar gate: the equal-spaced world
                    # points mapped back to source pixels vs the polygon.
                    hom = np.concatenate([world, np.ones((len(world), 1))], axis=1)
                    reproj = proj.rays_to_pixels(hom @ h_ray_inv.T)
                    if np.all(np.isfinite(reproj)):
                        err = float(
                            np.mean(np.linalg.norm(reproj - poly_support, axis=1))
                        )
                        if err <= MAX_REPROJ_ERROR_PX:
                            h_img2world, h_world2img = h_ray, h_ray_inv
                            panorama = proj

    return FieldGeometry(
        polygon=None if poly_support is None else poly_support.astype(np.float32),
        h_img2world=h_img2world,
        h_world2img=h_world2img,
        field_length_m=field_length_m,
        field_width_m=field_width_m,
        ball_diameter_m=ball_diameter_m,
        valid=h_img2world is not None,
        fallback_ball_px=fallback_ball_px,
        panorama=panorama,
    )
