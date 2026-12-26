"""Source-bound affine sampling corrections for the cylindrical renderer."""

from fractions import Fraction
from hashlib import file_digest
from pathlib import Path
from typing import Literal, Self

import numpy as np
from pydantic import BaseModel, FiniteFloat, StrictInt, model_validator

type AffineRow = tuple[FiniteFloat, FiniteFloat, FiniteFloat]
type Affine = tuple[AffineRow, AffineRow]


class MotionFrame(BaseModel):
    pts: StrictInt
    sampling_affine: Affine


class RenderMotion(BaseModel):
    format: Literal["render_motion/1"]
    input_sha256: str
    source_size: tuple[StrictInt, StrictInt]
    time_base: tuple[StrictInt, StrictInt]
    safe_inset: tuple[StrictInt, StrictInt]
    frames: list[MotionFrame]

    @model_validator(mode="after")
    def validate_track(self) -> Self:
        width, height = self.source_size
        inset_x, inset_y = self.safe_inset
        if not (0 <= 2 * inset_x < width and 0 <= 2 * inset_y < height):
            raise ValueError(
                "render motion: invalid source size or stabilization inset"
            )
        if min(self.time_base) <= 0 or not self.frames:
            raise ValueError(
                "render motion: missing frame timestamps or invalid time base"
            )
        matrices = np.asarray([row.sampling_affine for row in self.frames])
        determinants = np.linalg.det(matrices[:, :, :2])
        if (
            np.any(determinants <= 1e-6)
            or not np.isfinite(determinants).all()
            or np.abs(matrices).max() > np.finfo(np.float32).max
        ):
            raise ValueError("render motion: invalid source sampling affine")
        return self

    @classmethod
    def load(cls, motion_path: str, source_path: str) -> Self:
        track = cls.model_validate_json(Path(motion_path).read_bytes())
        with Path(source_path).open("rb") as source:
            digest = file_digest(source, "sha256").hexdigest()
        if track.input_sha256 != digest:
            raise ValueError("render motion: source SHA-256 mismatch")
        return track

    def sampling_for(
        self, index: int, pts: int | None, time_base: Fraction | None
    ) -> Affine:
        if index >= len(self.frames):
            raise ValueError("render motion: input contains extra decoded frames")
        row = self.frames[index]
        if row.pts != pts or time_base != Fraction(*self.time_base):
            raise ValueError(f"render motion: source clock mismatch at frame {index}")
        return row.sampling_affine


def source_coordinates(x, y, inset: tuple[int, int], affine: Affine):
    """Apply the inverse stabilization map to nominal cylindrical source rays."""
    inset_x, inset_y = inset
    (a, b, dx), (c, d, dy) = affine
    dx -= a * inset_x + b * inset_y
    dy -= c * inset_x + d * inset_y
    if isinstance(x, np.ndarray) and x.ndim == 2 and x.dtype == np.float32:
        import cv2  # local: this module also loads where cv2 is not installed

        # One pass a map. NumPy needs four, each with a new array of its own.
        return cv2.addWeighted(x, a, y, b, dx), cv2.addWeighted(x, c, y, d, dy)
    return a * x + b * y + dx, c * x + d * y + dy
