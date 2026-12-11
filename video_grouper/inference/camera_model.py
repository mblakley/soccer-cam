"""Camera model for a stitched two-lens panorama: pixel <-> view ray in field coordinates.

Both supported cameras stitch two lenses into one wide frame. The frame is close to an
equirectangular panorama but not exactly: each lens half keeps its own progressive radial
distortion about its own centre, and the two halves meet at a seam with a small misalignment.
How that distortion lands on the field depends on where the camera stands, so the model splits
in two:

- :class:`Lens` (one per camera model, shared across that model's games only): per half the
  field of view, a distortion centre and two radial terms; the seam column; and the right
  half's rotation relative to the left. Pixels are corrected to the ideal equirectangular
  panorama, then turned into rays. Each camera model has its own :class:`LensSpec` (start,
  physical limits, prior) in :data:`CAMERA_MODELS`, picked by :func:`camera_model_for` from the
  registry's ``video_format`` and the frame size; the models share nothing.
- :class:`Pose` (one per game): the camera's rotation and position in field coordinates,
  and the field length.

Field coordinates: X along the near touchline (0 at the left corner .. ``length_m``), Y towards
the far touchline (0 .. ``width_m``), Z up. Camera rays are ``(x right, y down, z forward)``,
the same convention as ``world_geometry.PanoramaProjection``.

A ray gives the ground point by intersection with the field plane. With the ball's apparent
diameter it also gives the range along the ray, so a 3-D point (:meth:`CameraModel.point_from_size`):
on the ground the two agree, and in the air they do not.
"""

from dataclasses import dataclass, replace

import numpy as np

BALL_DIAMETER_M = 0.22


def _rotation(rotvec) -> np.ndarray:
    """Matrix of a rotation vector (Rodrigues)."""
    v = np.asarray(rotvec, dtype=np.float64)
    theta = float(np.linalg.norm(v))
    if theta < 1e-12:
        return np.eye(3)
    k = v / theta
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(theta) * kx + (1.0 - np.cos(theta)) * kx @ kx


# Camera axes at zero rotation, as columns in field coordinates: x right -> +X, y down -> -Z,
# z forward -> +Y (looking across the field from behind the near touchline).
_BASE = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


@dataclass(frozen=True)
class Lens:
    """Distortion of one camera model, as fractions of the frame so it holds at any size.

    ``hfov_deg``: per half, the horizontal field of view that half's pixels span in the ideal
    panorama (degrees). ``seam``: the stitch column as a fraction of the width.
    ``centre``: per half, the distortion centre ``(u, v)`` as fractions of width and height.
    ``k``: per half, radial terms ``(k1, k2)`` on the radius normalised by half the frame width.
    ``seam_rotvec``: rotation of the right half's rays relative to the left half (radians).
    """

    hfov_deg: tuple = (90.0, 90.0)
    seam: float = 0.5
    centre: tuple = ((0.25, 0.5), (0.75, 0.5))
    k: tuple = ((0.0, 0.0), (0.0, 0.0))
    seam_rotvec: tuple = (0.0, 0.0, 0.0)

    def to_vector(self) -> np.ndarray:
        return np.r_[
            self.hfov_deg,
            self.seam,
            np.ravel(self.centre),
            np.ravel(self.k),
            self.seam_rotvec,
        ]

    @classmethod
    def from_vector(cls, v) -> "Lens":
        v = np.asarray(v, dtype=np.float64)
        return cls(
            hfov_deg=(float(v[0]), float(v[1])),
            seam=float(v[2]),
            centre=((v[3], v[4]), (v[5], v[6])),
            k=((v[7], v[8]), (v[9], v[10])),
            seam_rotvec=(v[11], v[12], v[13]),
        )


N_LENS = 14


@dataclass(frozen=True)
class LensSpec:
    """One camera model's lens: its start, physical limits and prior width per lens term
    (order of :meth:`Lens.to_vector`). Each model has its own; nothing is shared between models."""

    name: str
    video_format: str  # the registry's ``video_format`` for this camera
    size: tuple  # source frame (width, height)
    seed: Lens
    lo: tuple
    hi: tuple
    sigma: tuple


@dataclass(frozen=True)
class Pose:
    """Camera rotation (rotation vector, applied after :data:`_BASE`), centre in metres, field size."""

    rotvec: tuple = (-0.35, 0.0, 0.0)
    centre: tuple = (47.5, -5.0, 6.0)
    length_m: float = 95.0
    width_m: float = 60.0

    def to_vector(self) -> np.ndarray:
        return np.r_[self.rotvec, self.centre, self.length_m]

    @classmethod
    def from_vector(cls, v, width_m: float = 60.0) -> "Pose":
        v = np.asarray(v, dtype=np.float64)
        return cls(tuple(v[:3]), tuple(v[3:6]), float(v[6]), width_m)

    @property
    def rotation(self) -> np.ndarray:
        return _rotation(self.rotvec) @ _BASE


def field_lines(length_m: float, width_m: float) -> dict:
    """The straight painted lines every field has, as two ground points each."""
    L, W = length_m, width_m
    return {
        "near": ((0.0, 0.0), (L, 0.0)),
        "far": ((0.0, W), (L, W)),
        "left": ((0.0, 0.0), (0.0, W)),
        "right": ((L, 0.0), (L, W)),
        "halfway": ((L / 2, 0.0), (L / 2, W)),
    }


@dataclass(frozen=True)
class CameraModel:
    lens: Lens
    pose: Pose
    width: int
    height: int

    def _ppr(self, half) -> np.ndarray:
        """Pixels per radian of each half's ideal panorama."""
        half = np.asarray(half, dtype=int)
        span = np.where(half == 1, 1.0 - self.lens.seam, self.lens.seam) * self.width
        return span / np.deg2rad(np.asarray(self.lens.hfov_deg, dtype=np.float64)[half])

    @property
    def px_per_rad(self) -> float:
        """Mean of the two halves (for coarse conversions; per-point code uses :meth:`_ppr`)."""
        return float(np.mean(self._ppr(np.array([0, 1]))))

    # ---- lens ---------------------------------------------------------------
    def _half(self, u) -> np.ndarray:
        return (np.asarray(u) >= self.lens.seam * self.width).astype(int)

    def _scale(self, d, half) -> np.ndarray:
        k = np.asarray(self.lens.k)[half]
        r2 = np.sum(d * d, axis=1)
        return 1.0 + k[:, 0] * r2 + k[:, 1] * r2 * r2

    def undistort(self, pts) -> np.ndarray:
        """Source pixels -> ideal equirectangular pixels."""
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        half = self._half(p[:, 0])
        c = np.asarray(self.lens.centre)[half] * [self.width, self.height]
        norm = self.width / 2.0
        d = (p - c) / norm
        out = c + d * self._scale(d, half)[:, None] * norm
        # past the fold the mapping turns back on itself: no ideal pixel is trusted there
        out[np.hypot(d[:, 0], d[:, 1]) >= self._r_fold()[half]] = np.nan
        return out

    def distort(self, ideal, half) -> np.ndarray:
        """Ideal pixels -> source pixels, on the given half: the inverse of :meth:`undistort` on its
        monotonic branch, NaN where the lens has no source pixel."""
        q = np.asarray(ideal, dtype=np.float64).reshape(-1, 2)
        half = np.asarray(half, dtype=int).reshape(-1)
        c = np.asarray(self.lens.centre)[half] * [self.width, self.height]
        norm = self.width / 2.0
        dq = (q - c) / norm
        # radial: r * s(r) = |dq|, solved by bisection on the monotonic branch [0, r_fold) that
        # starts at the centre (r_fold: where the slope 1 + 3 k1 r^2 + 5 k2 r^4 first reaches 0).
        # Beyond the fold the lens folds back on itself and the point has no source pixel.
        rq = np.hypot(dq[:, 0], dq[:, 1])
        k = np.asarray(self.lens.k, dtype=np.float64)[half]
        k1, k2 = k[:, 0], k[:, 1]
        r_fold = self._r_fold()[half]

        def radial(r):
            r2 = r * r
            return r * (1.0 + k1 * r2 + k2 * r2 * r2)

        lo, hi = np.zeros_like(rq), r_fold.copy()
        ok = radial(hi) >= rq
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            below = radial(mid) < rq
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        r = 0.5 * (lo + hi)
        ratio = np.divide(r, rq, out=np.ones_like(r), where=rq > 0)
        out = c + dq * ratio[:, None] * norm
        out[~ok] = np.nan  # outside the lens's monotonic range: no source pixel
        return out

    def _r_fold(self) -> np.ndarray:
        """Per half, the normalised radius where the radial mapping's slope first reaches 0
        (10, i.e. never within the frame, when it does not)."""
        out = np.full(2, 10.0)
        for half, (k1, k2) in enumerate(self.lens.k):
            if k2:
                roots = np.roots([5.0 * k2, 3.0 * k1, 1.0])
            elif k1:
                roots = np.array([-1.0 / (3.0 * k1)])
            else:
                roots = np.array([])
            pos = [x.real for x in roots if abs(x.imag) < 1e-12 and x.real > 0]
            if pos:
                out[half] = min(np.sqrt(min(pos)), 10.0)
        return out

    def _ideal_to_cam(self, q, half) -> np.ndarray:
        ppr = self._ppr(half)
        yaw = (q[:, 0] - self.lens.seam * self.width) / ppr
        pitch = (q[:, 1] - self.height / 2.0) / ppr
        cp = np.cos(pitch)
        return np.column_stack([cp * np.sin(yaw), np.sin(pitch), cp * np.cos(yaw)])

    def _cam_to_ideal(self, r, half) -> np.ndarray:
        ppr = self._ppr(half)
        yaw = np.arctan2(r[:, 0], r[:, 2])
        pitch = np.arctan2(r[:, 1], np.hypot(r[:, 0], r[:, 2]))
        return np.column_stack(
            [yaw * ppr + self.lens.seam * self.width, pitch * ppr + self.height / 2.0]
        )

    def _seam(self) -> np.ndarray:
        return _rotation(self.lens.seam_rotvec)

    # ---- rays -----------------------------------------------------------------
    def rays(self, pts) -> np.ndarray:
        """Source pixels -> unit rays in field coordinates."""
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        half = self._half(p[:, 0])
        r = self._ideal_to_cam(self.undistort(p), half)
        right = half == 1
        if right.any():
            r[right] = r[right] @ self._seam().T
        return r @ self.pose.rotation.T

    def project(self, world) -> np.ndarray:
        """Field points ``(M, 3)`` (or ``(M, 2)`` on the ground) -> source pixels; NaN where the
        point lies beyond both halves' spans (behind the camera included) or outside the lens's
        monotonic range."""
        w = np.asarray(world, dtype=np.float64)
        w = w.reshape(-1, w.shape[-1])
        if w.shape[1] == 2:
            w = np.c_[w, np.zeros(len(w))]
        cam = (w - np.asarray(self.pose.centre)) @ self.pose.rotation
        zeros, ones = np.zeros(len(cam), int), np.ones(len(cam), int)
        left = self.distort(self._cam_to_ideal(cam, zeros), zeros)
        right = self.distort(self._cam_to_ideal(cam @ self._seam(), ones), ones)
        use_right = right[:, 0] >= self.lens.seam * self.width
        use_left = left[:, 0] < self.lens.seam * self.width
        # where both or neither claim the point (inside the seam's overlap) take the nearer
        pick = np.where(use_right & ~use_left, 1, 0)
        both = use_right == use_left
        pick[both] = (
            np.abs(right[both, 0] - self.lens.seam * self.width)
            < np.abs(left[both, 0] - self.lens.seam * self.width)
        ).astype(int)
        # a half whose lens cannot reach the point (NaN) yields to the other
        pick[np.isnan(left[:, 0]) & ~np.isnan(right[:, 0])] = 1
        pick[np.isnan(right[:, 0]) & ~np.isnan(left[:, 0])] = 0
        out = np.where(pick[:, None] == 1, right, left)
        # beyond both halves' spans (behind the camera included) the point is not imaged
        out[(out[:, 0] < 0) | (out[:, 0] >= self.width)] = np.nan
        return out

    def ground(self, pts) -> np.ndarray:
        """Source pixels -> field-plane points ``(M, 2)``; NaN where the ray does not meet the ground."""
        r = self.rays(pts)
        cz = self.pose.centre[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(r[:, 2] < -1e-9, -cz / r[:, 2], np.nan)
        return (np.asarray(self.pose.centre)[:2] + t[:, None] * r[:, :2]).reshape(-1, 2)

    def line_residual_px(self, pts, a, b) -> np.ndarray:
        """Signed pixel distance of each source pixel from the image of the ground line ``a``-``b``."""
        c = np.asarray(self.pose.centre)
        n = np.cross(np.r_[a, 0.0] - c, np.r_[b, 0.0] - c)
        n = n / np.linalg.norm(n)
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        return np.arcsin(np.clip(self.rays(p) @ n, -1, 1)) * self._ppr(
            self._half(p[:, 0])
        )

    # ---- ball size --------------------------------------------------------------
    def _size_factor(self, pts) -> np.ndarray:
        """Pixels per radian of a small round object: vertical 1, horizontal 1/cos(pitch); mean."""
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        q = self.undistort(p)
        ppr = self._ppr(self._half(p[:, 0]))
        pitch = (q[:, 1] - self.height / 2.0) / ppr
        return ppr * (1.0 + 1.0 / np.cos(pitch)) / 2.0

    def expected_diameter_px(self, world, diameter_m=BALL_DIAMETER_M) -> np.ndarray:
        """Apparent diameter of a ball centred at field points ``(M, 3)`` (or on the ground)."""
        w = np.asarray(world, dtype=np.float64)
        w = w.reshape(-1, w.shape[-1])
        if w.shape[1] == 2:
            w = np.c_[w, np.full(len(w), diameter_m / 2)]
        dist = np.linalg.norm(w - np.asarray(self.pose.centre), axis=1)
        ang = 2 * np.arcsin(np.clip(diameter_m / 2 / dist, 0, 1))
        return ang * self._size_factor(self.project(w))

    def point_from_size(self, pts, diameter_px, diameter_m=BALL_DIAMETER_M):
        """Source pixels and apparent diameters -> 3-D field points along each ray."""
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        ang = np.asarray(diameter_px, dtype=np.float64).reshape(-1) / self._size_factor(
            p
        )
        dist = diameter_m / 2 / np.sin(np.clip(ang / 2, 1e-9, None))
        return np.asarray(self.pose.centre) + dist[:, None] * self.rays(p)

    def with_pose(self, pose: Pose) -> "CameraModel":
        return replace(self, pose=pose)


# ---- fitting ----------------------------------------------------------------------
# A lens is shared by every game of one camera model; each game has its own pose. Both are fitted
# so that pixels known to lie on a painted line fall on that line's image: the residual of a pixel
# is its angular distance from the plane through the camera centre and the world line, in pixels.

# Each camera model has its own lens spec: the camera models' lens geometry differs (DECISIONS
# 2026-12-10, "Each camera model gets its own lens model", #325), so no start, limit or prior is
# shared between them. Starts are the
# neutral stitched panorama of that model's own frame (each half spans 90 degrees over its half of
# the width, no distortion, seam mid-frame); everything else is measured from our own video, by
# the line fit on that model's own games. Limits: a distortion centre lies inside its own half
# near mid height and the stitch misalignment is a few degrees at most. The radial limits alone
# do not keep the mapping monotonic over a whole half, so the shared fit adds a penalty where it
# is not (:func:`_monotonic_penalty`), and :meth:`CameraModel.distort` returns NaN outside it.
#           hfov L, R      seam  cu_L  cv_L  cu_R  cv_R  k1_L  k2_L  k1_R  k2_R  seam rotvec
CAMERA_MODELS = {
    "reolink_duo_7680": LensSpec(
        name="reolink_duo_7680",
        video_format="reolink_segments",
        size=(7680, 2160),
        seed=Lens(),
        lo=(
            75.0,
            75.0,
            0.45,
            0.05,
            0.3,
            0.55,
            0.3,
            -0.5,
            -0.3,
            -0.5,
            -0.3,
            -0.05,
            -0.05,
            -0.05,
        ),
        hi=(
            105.0,
            105.0,
            0.55,
            0.45,
            0.7,
            0.95,
            0.7,
            0.5,
            0.3,
            0.5,
            0.3,
            0.05,
            0.05,
            0.05,
        ),
        sigma=(
            5.0,
            5.0,
            0.01,
            0.02,
            0.02,
            0.02,
            0.02,
            0.05,
            0.05,
            0.05,
            0.05,
            0.01,
            0.01,
            0.01,
        ),
    ),
    # A taller frame (4096 x 1800): at 90 degrees a half spans ~79 degrees vertically, so the
    # field of view is left freer than the Reolink's until its own games pin it.
    "dahua_4096": LensSpec(
        name="dahua_4096",
        video_format="dahua_segments",
        size=(4096, 1800),
        seed=Lens(),
        lo=(
            65.0,
            65.0,
            0.42,
            0.05,
            0.25,
            0.55,
            0.25,
            -0.6,
            -0.4,
            -0.6,
            -0.4,
            -0.08,
            -0.08,
            -0.08,
        ),
        hi=(
            125.0,
            125.0,
            0.58,
            0.45,
            0.75,
            0.95,
            0.75,
            0.6,
            0.4,
            0.6,
            0.4,
            0.08,
            0.08,
            0.08,
        ),
        sigma=(
            8.0,
            8.0,
            0.02,
            0.03,
            0.03,
            0.03,
            0.03,
            0.08,
            0.08,
            0.08,
            0.08,
            0.02,
            0.02,
            0.02,
        ),
    ),
}


def camera_model_for(video_format, width, height) -> LensSpec:
    """The lens spec of a source: the registry's ``video_format`` and the decoded frame size
    must name the same camera model. Dahua sources stored as ``dav_only`` are not mapped yet."""
    for spec in CAMERA_MODELS.values():
        if spec.video_format == video_format:
            if tuple(spec.size) != (int(width), int(height)):
                raise ValueError(
                    f"{video_format} source is {width}x{height}, expected {spec.size}"
                )
            return spec
    raise ValueError(f"No lens spec for video_format {video_format!r}")


# A camera stands behind the near touchline or at most a few metres inside it (Y <= 0.04 width),
# at most a quarter of the width up (15 m on a 60 m field), between half a width before the left
# goal line and three widths along; the field is longer than wide but no more than 2.3 times.
# Line residuals are angles, so the world's scale is fixed by the declared width (the game's
# field size: training.world_model.geometry.game_field_size).
_LENGTH_PER_WIDTH = (1.2, 2.3)

# Camera height prior. Mark, 2026-12-10: the camera is "normally 12 - 16ft up" (3.7-4.9 m). Soft:
# zero inside the box, then one residual per line point of HEIGHT_PRIOR_PX_PER_M pixels per metre
# outside it, so under any loss it costs like shifting every line point by that much. Lines that
# fix the height overrule it (clean lines from a camera 7 m up fit at 6.8 m); lines that leave the
# height free (most games: EXPERIMENTS "Scale and airborne position on Fairport 05.30") take it.
HEIGHT_PRIOR_M = (3.7, 4.9)
HEIGHT_PRIOR_PX_PER_M = 1.0


def _height_penalty(pose, height_prior_m, n_points):
    if height_prior_m is None:
        return np.zeros(0)
    lo, hi = height_prior_m
    z = float(pose.centre[2])
    out_m = max(0.0, lo - z, z - hi)
    return np.full(max(n_points, 1), HEIGHT_PRIOR_PX_PER_M * out_m)


def _pose_bounds(width_m, fit_length=True):
    lo = np.r_[[-np.pi] * 3, -0.5 * width_m, -1.0 * width_m, 0.5]
    hi = np.r_[[np.pi] * 3, 3.0 * width_m, 0.04 * width_m, 0.25 * width_m]
    if fit_length:
        lo = np.r_[lo, _LENGTH_PER_WIDTH[0] * width_m]
        hi = np.r_[hi, _LENGTH_PER_WIDTH[1] * width_m]
    return lo, hi


def _clip_into(x, lo, hi):
    eps = 1e-9 * np.maximum(1.0, np.abs(hi - lo))
    return np.clip(x, lo + eps, hi - eps)


def _residuals(lens, pose, size, lines_px):
    cam = CameraModel(lens, pose, *size)
    ref = field_lines(pose.length_m, pose.width_m)
    out = []
    for name, pts in lines_px.items():
        if len(pts):
            a, b = ref[name]
            out.append(cam.line_residual_px(pts, a, b))
    return np.concatenate(out) if out else np.zeros(0)


def _pose_starts(length_m, width_m):
    for cy in (-3.0, -10.0, -25.0):
        for cz in (4.0, 8.0, 15.0):
            for tilt in (-0.2, -0.4):
                yield Pose((tilt, 0.0, 0.0), (length_m / 2, cy, cz), length_m, width_m)


def fit_pose(
    lens,
    size,
    lines_px,
    *,
    length_m,
    width_m,
    fit_length=True,
    loss="soft_l1",
    height_prior_m=None,
):
    """Best pose for one game under a fixed lens. Returns ``(pose, residuals_px)``.

    ``height_prior_m``: ``(lo, hi)`` soft box on the camera height (e.g. :data:`HEIGHT_PRIOR_M`),
    meaningful only when ``width_m`` is the game's field width; ``None`` leaves height free."""
    from scipy.optimize import least_squares  # noqa: PLC0415

    best = None
    n_pts = sum(len(v) for v in lines_px.values())
    for start in _pose_starts(length_m, width_m):
        x0 = start.to_vector()

        def f(x):
            v = x if fit_length else np.r_[x, length_m]
            pose = Pose.from_vector(v, width_m)
            return np.r_[
                _residuals(lens, pose, size, lines_px),
                _height_penalty(pose, height_prior_m, n_pts),
            ]

        lo, hi = _pose_bounds(width_m, fit_length)
        xs = _clip_into(x0 if fit_length else x0[:6], lo, hi)
        r = least_squares(f, xs, bounds=(lo, hi), loss=loss, f_scale=3.0)
        if best is None or r.cost < best.cost:
            best = r
    v = best.x if fit_length else np.r_[best.x, length_m]
    pose = Pose.from_vector(v, width_m)
    return pose, _residuals(lens, pose, size, lines_px)


def _monotonic_penalty(lens, size, floor=0.2, n=24):
    """Residuals that are zero while each half's radial mapping r * (1 + k1 r^2 + k2 r^4) keeps a
    slope of at least ``floor`` out to that half's farthest corner, and grow where it does not."""
    w, h = size
    out = []
    for half, (cu, cv) in enumerate(lens.centre):
        x0, x1 = (0.0, lens.seam * w) if half == 0 else (lens.seam * w, float(w))
        corners = np.array([[x0, 0.0], [x0, h], [x1, 0.0], [x1, h]])
        r_max = np.max(np.hypot(corners[:, 0] - cu * w, corners[:, 1] - cv * h)) / (
            w / 2.0
        )
        r2 = np.linspace(0.0, r_max, n) ** 2
        k1, k2 = lens.k[half]
        slope = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r2 * r2
        out.append(np.maximum(0.0, floor - slope) * 100.0)
    return np.concatenate(out)


def fit_lens_and_poses(
    games, spec: LensSpec, fit_length=True, loss="soft_l1", height_prior_m=None
):
    """Shared lens of ONE camera model and one pose per game.

    ``games``: list of ``{"video_format", "size": (w, h), "lines": {name: (N, 2) px}, "pose": Pose}``, all from
    sources of ``spec``'s camera model, each with a starting pose (from :func:`fit_pose`).
    Returns ``(lens, [pose, ...])``. The lens starts at ``spec.seed``, is held near it by a weak
    prior (``spec.sigma``) so that a line set that cannot see a term leaves it alone, and stays
    inside ``spec``'s physical limits.
    """
    from scipy.optimize import least_squares  # noqa: PLC0415

    for g in games:
        if (
            tuple(g["size"]) != tuple(spec.size)
            or g.get("video_format") != spec.video_format
        ):
            raise ValueError(
                f"{spec.name}: a game of {g.get('video_format')} {g['size']}, "
                f"expected {spec.video_format} {spec.size}"
            )
    n_pose = 7 if fit_length else 6
    width = [g["pose"].width_m for g in games]
    lengths = [g["pose"].length_m for g in games]
    l0 = spec.seed.to_vector()
    sigma = np.asarray(spec.sigma, dtype=np.float64)
    x0 = np.r_[l0, np.concatenate([g["pose"].to_vector()[:n_pose] for g in games])]

    def unpack(x):
        lens = Lens.from_vector(x[:N_LENS])
        poses = []
        for i in range(len(games)):
            v = x[N_LENS + i * n_pose : N_LENS + (i + 1) * n_pose]
            v = v if fit_length else np.r_[v, lengths[i]]
            poses.append(Pose.from_vector(v, width[i]))
        return lens, poses

    def f(x):
        lens, poses = unpack(x)
        parts = [(x[:N_LENS] - l0) / sigma, _monotonic_penalty(lens, spec.size)]
        for g, p in zip(games, poses, strict=True):
            parts.append(_residuals(lens, p, g["size"], g["lines"]))
            n_pts = sum(len(v) for v in g["lines"].values())
            parts.append(_height_penalty(p, height_prior_m, n_pts))
        return np.concatenate(parts)

    lo_parts = [np.asarray(spec.lo, dtype=np.float64)]
    hi_parts = [np.asarray(spec.hi, dtype=np.float64)]
    for w in width:
        plo, phi = _pose_bounds(w, fit_length)
        lo_parts.append(plo)
        hi_parts.append(phi)
    lo, hi = np.concatenate(lo_parts), np.concatenate(hi_parts)
    r = least_squares(
        f, _clip_into(x0, lo, hi), bounds=(lo, hi), loss=loss, f_scale=3.0
    )
    return unpack(r.x)


def line_residuals(lens, pose, size, lines_px) -> dict:
    """Per line name, the pixel residual of each of its points."""
    return {
        name: _residuals(lens, pose, size, {name: pts})
        for name, pts in lines_px.items()
    }
