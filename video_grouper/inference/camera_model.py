"""Camera model for a stitched two-lens panorama: pixel <-> view ray in field coordinates.

Both supported cameras stitch two lenses into one wide frame. The frame is close to an
equirectangular panorama but not exactly: each lens half keeps its own progressive radial
distortion about its own centre, and the two halves meet at a seam with a small misalignment.
How that distortion lands on the field depends on where the camera stands, so the model splits
in two:

- :class:`Lens` (one per camera model, shared across games): the field of view, the seam
  column, per half a distortion centre and two radial terms, and the right half's rotation
  relative to the left. Pixels are corrected to the ideal equirectangular panorama, then
  turned into rays.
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

    ``centre``: per half, the distortion centre ``(u, v)`` as fractions of width and height.
    ``k``: per half, radial terms ``(k1, k2)`` on the radius normalised by half the frame width.
    ``seam_rotvec``: rotation of the right half's rays relative to the left half (radians).
    """

    hfov_deg: float = 180.0
    seam: float = 0.5
    centre: tuple = ((0.25, 0.5), (0.75, 0.5))
    k: tuple = ((0.0, 0.0), (0.0, 0.0))
    seam_rotvec: tuple = (0.0, 0.0, 0.0)

    def to_vector(self) -> np.ndarray:
        return np.r_[
            self.hfov_deg, np.ravel(self.centre), np.ravel(self.k), self.seam_rotvec
        ]

    @classmethod
    def from_vector(cls, v, seam: float = 0.5) -> "Lens":
        v = np.asarray(v, dtype=np.float64)
        return cls(
            hfov_deg=float(v[0]),
            seam=seam,
            centre=((v[1], v[2]), (v[3], v[4])),
            k=((v[5], v[6]), (v[7], v[8])),
            seam_rotvec=(v[9], v[10], v[11]),
        )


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

    @property
    def px_per_rad(self) -> float:
        return self.width / np.deg2rad(self.lens.hfov_deg)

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
        return c + d * self._scale(d, half)[:, None] * norm

    def distort(self, ideal, half) -> np.ndarray:
        """Ideal pixels -> source pixels, on the given half (fixed-point inverse of undistort)."""
        q = np.asarray(ideal, dtype=np.float64).reshape(-1, 2)
        half = np.asarray(half, dtype=int).reshape(-1)
        c = np.asarray(self.lens.centre)[half] * [self.width, self.height]
        norm = self.width / 2.0
        dq = (q - c) / norm
        d = dq.copy()
        for _ in range(30):
            d = dq / self._scale(d, half)[:, None]
        return c + d * norm

    def _ideal_to_cam(self, q) -> np.ndarray:
        yaw = (q[:, 0] - self.width / 2.0) / self.px_per_rad
        pitch = (q[:, 1] - self.height / 2.0) / self.px_per_rad
        cp = np.cos(pitch)
        return np.column_stack([cp * np.sin(yaw), np.sin(pitch), cp * np.cos(yaw)])

    def _cam_to_ideal(self, r) -> np.ndarray:
        yaw = np.arctan2(r[:, 0], r[:, 2])
        pitch = np.arctan2(r[:, 1], np.hypot(r[:, 0], r[:, 2]))
        return np.column_stack(
            [
                yaw * self.px_per_rad + self.width / 2.0,
                pitch * self.px_per_rad + self.height / 2.0,
            ]
        )

    def _seam(self) -> np.ndarray:
        return _rotation(self.lens.seam_rotvec)

    # ---- rays -----------------------------------------------------------------
    def rays(self, pts) -> np.ndarray:
        """Source pixels -> unit rays in field coordinates."""
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        r = self._ideal_to_cam(self.undistort(p))
        right = self._half(p[:, 0]) == 1
        if right.any():
            r[right] = r[right] @ self._seam().T
        return r @ self.pose.rotation.T

    def project(self, world) -> np.ndarray:
        """Field points ``(M, 3)`` (or ``(M, 2)`` on the ground) -> source pixels."""
        w = np.asarray(world, dtype=np.float64)
        w = w.reshape(-1, w.shape[-1])
        if w.shape[1] == 2:
            w = np.c_[w, np.zeros(len(w))]
        cam = (w - np.asarray(self.pose.centre)) @ self.pose.rotation
        left = self.distort(self._cam_to_ideal(cam), np.zeros(len(cam), int))
        right = self.distort(
            self._cam_to_ideal(cam @ self._seam()), np.ones(len(cam), int)
        )
        use_right = right[:, 0] >= self.lens.seam * self.width
        use_left = left[:, 0] < self.lens.seam * self.width
        # where both or neither claim the point (inside the seam's overlap) take the nearer
        pick = np.where(use_right & ~use_left, 1, 0)
        both = use_right == use_left
        pick[both] = (
            np.abs(right[both, 0] - self.lens.seam * self.width)
            < np.abs(left[both, 0] - self.lens.seam * self.width)
        ).astype(int)
        return np.where(pick[:, None] == 1, right, left)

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
        return np.arcsin(np.clip(self.rays(pts) @ n, -1, 1)) * self.px_per_rad

    # ---- ball size --------------------------------------------------------------
    def _size_factor(self, pts) -> np.ndarray:
        """Pixels per radian of a small round object: vertical 1, horizontal 1/cos(pitch); mean."""
        q = self.undistort(pts)
        pitch = (q[:, 1] - self.height / 2.0) / self.px_per_rad
        return self.px_per_rad * (1.0 + 1.0 / np.cos(pitch)) / 2.0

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

_LENS_PRIOR_SIGMA = np.r_[
    5.0, [0.02] * 4, [0.05] * 4, [0.01] * 3
]  # hfov deg, centres (frac), k, seam rotvec (rad)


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
    lens, size, lines_px, length_m=95.0, width_m=60.0, fit_length=True, loss="soft_l1"
):
    """Best pose for one game under a fixed lens. Returns ``(pose, residuals_px)``."""
    from scipy.optimize import least_squares  # noqa: PLC0415

    best = None
    for start in _pose_starts(length_m, width_m):
        x0 = start.to_vector()

        def f(x):
            v = x if fit_length else np.r_[x, length_m]
            return _residuals(lens, Pose.from_vector(v, width_m), size, lines_px)

        r = least_squares(f, x0 if fit_length else x0[:6], loss=loss, f_scale=3.0)
        if best is None or r.cost < best.cost:
            best = r
    v = best.x if fit_length else np.r_[best.x, length_m]
    pose = Pose.from_vector(v, width_m)
    return pose, _residuals(lens, pose, size, lines_px)


def fit_lens_and_poses(games, lens0=Lens(), fit_length=True, loss="soft_l1"):
    """Shared lens and one pose per game.

    ``games``: list of ``{"size": (w, h), "lines": {name: (N, 2) px}, "pose": Pose}`` with a
    starting pose each (from :func:`fit_pose`). Returns ``(lens, [pose, ...])``. The lens is held
    near its start by a weak prior so that a line set that cannot see a term leaves it alone.
    """
    from scipy.optimize import least_squares  # noqa: PLC0415

    n_pose = 7 if fit_length else 6
    width = [g["pose"].width_m for g in games]
    lengths = [g["pose"].length_m for g in games]
    l0 = lens0.to_vector()
    x0 = np.r_[l0, np.concatenate([g["pose"].to_vector()[:n_pose] for g in games])]

    def unpack(x):
        lens = Lens.from_vector(x[:12], lens0.seam)
        poses = []
        for i in range(len(games)):
            v = x[12 + i * n_pose : 12 + (i + 1) * n_pose]
            v = v if fit_length else np.r_[v, lengths[i]]
            poses.append(Pose.from_vector(v, width[i]))
        return lens, poses

    def f(x):
        lens, poses = unpack(x)
        parts = [(x[:12] - l0) / _LENS_PRIOR_SIGMA]
        for g, p in zip(games, poses, strict=True):
            parts.append(_residuals(lens, p, g["size"], g["lines"]))
        return np.concatenate(parts)

    r = least_squares(f, x0, loss=loss, f_scale=3.0)
    return unpack(r.x)


def line_residuals(lens, pose, size, lines_px) -> dict:
    """Per line name, the pixel residual of each of its points."""
    return {
        name: _residuals(lens, pose, size, {name: pts})
        for name, pts in lines_px.items()
    }
