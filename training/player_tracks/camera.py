"""Where a panorama pixel lies on the field, from a camera calibrated on that field.

``build_field_geometry`` fits the field outline alone. On Duo 3 footage that leaves the
inside of the field bent: painted circles come out squashed and players look taller the
further away they stand. This model adds the stitched picture's vertical scale and lens
terms, fitted to painted lines of known size, and measures in real metres.

World coordinates run from one corner: x along the near touchline (0 to ``length_m``),
y away from the camera (0 to ``width_m``).
"""

import json
from dataclasses import asdict, dataclass

import numpy as np

SCHEMA = "field_camera/1"


@dataclass(frozen=True)
class FieldCamera:
    length_m: float
    width_m: float
    position: tuple  # x, y in field metres and height above the ground
    angles: tuple  # yaw, tilt, roll in radians
    focal: float  # pixels per radian across
    vertical_scale: float  # rows per radian, relative to ``focal``
    centre: tuple  # column and row looking straight ahead at eye level
    lens: tuple  # yaw^3, elevation^3 and elevation*yaw^2 terms

    valid = True

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
        if data.pop("schema", None) != SCHEMA:
            raise ValueError(f"{path} is not a {SCHEMA} file")
        data.pop("provenance", None)
        return cls(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
        )

    def save(self, path, provenance):
        with open(path, "w", encoding="utf-8") as file:
            json.dump(
                {"schema": SCHEMA, **asdict(self), "provenance": provenance},
                file,
                indent=1,
            )

    def _turn(self):
        yaw, tilt, roll = self.angles
        cy, sy = np.cos(yaw), np.sin(yaw)
        ct, st = np.cos(tilt), np.sin(tilt)
        cr, sr = np.cos(roll), np.sin(roll)
        return (
            np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
            @ np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
            @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        )

    def outline(self, per_side=24):
        """The field edge in the picture, as a polygon.

        Straight field lines curve in a panorama. Joining only the corners cuts off a
        strip along the goal lines, and the players in it.
        """
        corners = np.array(
            [
                [0, 0],
                [self.length_m, 0],
                [self.length_m, self.width_m],
                [0, self.width_m],
            ],
            float,
        )
        share = np.arange(per_side)[:, None] / per_side
        sides = [
            a + (b - a) * share
            for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True)
        ]
        return self.world_to_image(np.vstack(sides))

    def world_to_image(self, points, height=0.0):
        points = np.atleast_2d(np.asarray(points, float))
        x, y, z = self.position
        rays = (
            np.c_[points[:, 0] - x, np.full(len(points), z - height), points[:, 1] - y]
            @ self._turn().T
        )
        yaw = np.arctan2(rays[:, 0], rays[:, 2])
        down = np.arctan2(rays[:, 1], np.hypot(rays[:, 0], rays[:, 2]))
        a, b, c = self.lens
        return np.c_[
            self.centre[0] + self.focal * (yaw + a * yaw**3),
            self.centre[1]
            + self.focal
            * self.vertical_scale
            * (down + b * down**3 + c * down * yaw**2),
        ]

    def _rays(self, pixels):
        pixels = np.atleast_2d(np.asarray(pixels, float))
        u = (pixels[:, 0] - self.centre[0]) / self.focal
        v = (pixels[:, 1] - self.centre[1]) / (self.focal * self.vertical_scale)
        a, b, c = self.lens
        yaw, down = u.copy(), v.copy()
        for _ in range(20):  # Newton: the lens terms are small and smooth
            yaw -= (yaw + a * yaw**3 - u) / (1 + 3 * a * yaw**2)
            down -= (down + b * down**3 + c * down * yaw**2 - v) / (
                1 + 3 * b * down**2 + c * yaw**2
            )
        rays = np.c_[
            np.cos(down) * np.sin(yaw), np.sin(down), np.cos(down) * np.cos(yaw)
        ]
        return rays @ self._turn()

    def image_to_world(self, pixels):
        """Ground position of each pixel; NaN at or above the horizon."""
        rays = self._rays(pixels)
        x, y, z = self.position
        with np.errstate(divide="ignore", invalid="ignore"):
            reach = np.where(rays[:, 1] > 1e-4, z / rays[:, 1], np.nan)
        return np.c_[x + reach * rays[:, 0], y + reach * rays[:, 2]]

    def heights(self, boxes):
        """Standing height in metres of each box, its bottom edge on the ground."""
        boxes = np.atleast_2d(np.asarray(boxes, float))
        middle = (boxes[:, 0] + boxes[:, 2]) / 2
        feet = self.image_to_world(np.c_[middle, boxes[:, 3]])
        top = self._rays(np.c_[middle, boxes[:, 1]])
        away = np.hypot(feet[:, 0] - self.position[0], feet[:, 1] - self.position[1])
        return self.position[2] - away * top[:, 1] / np.hypot(top[:, 0], top[:, 2])
