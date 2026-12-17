"""Apply a reviewed two-shoulder stitch rejoin on its native recording clock.

The rejoin is the recorded-stitch kernel from 5f54a02e. Its windows use exact
presentation timestamps on the product renderer's input file, whose SHA-256
can differ from the archived segment or game manifest used for the review.
"""

from fractions import Fraction
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import (
    BaseModel,
    FiniteFloat,
    StrictInt,
    StringConstraints,
    model_validator,
)

type Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
type Nonempty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class StitchEvidence(BaseModel):
    summary: Nonempty
    sha256: Digest


class StitchMap(BaseModel):
    seam_x: FiniteFloat
    half_width: FiniteFloat
    join_width: FiniteFloat
    rows: tuple[StrictInt, StrictInt]
    edge_taper: tuple[FiniteFloat, FiniteFloat]
    right_minus_left_px: list[tuple[FiniteFloat, FiniteFloat, FiniteFloat]]


class StitchWindow(BaseModel):
    start_frame: StrictInt
    pts: list[StrictInt]
    ramp_frames: StrictInt = 0
    map: StitchMap


class NativeStitchProfile(BaseModel):
    format: Literal["render_stitch/1"]
    input_sha256: Digest
    # Older profiles name a camera brand. The map is bound to the recording itself.
    camera: str | None = None
    source_size: tuple[StrictInt, StrictInt]
    time_base: tuple[StrictInt, StrictInt]
    decision: Literal["applied", "abstained"]
    evidence: StitchEvidence
    windows: list[StitchWindow]
    coverage: Literal["whole_source"] | None = None

    @model_validator(mode="after")
    def _validate_windows(self) -> Self:
        if min(*self.source_size, *self.time_base) <= 0:
            raise ValueError("render stitch: invalid source size or time base")
        if bool(self.windows) != (self.decision == "applied"):
            raise ValueError("render stitch: decision and reviewed windows disagree")
        if self.coverage == "whole_source" and (
            len(self.windows) != 1
            or self.windows[0].start_frame != 0
            or self.windows[0].ramp_frames
        ):
            raise ValueError("render stitch: invalid whole-source profile")
        previous_end = 0
        previous_pts = None
        for window in self.windows:
            if (
                window.start_frame < previous_end
                or not window.pts
                or not 0 <= window.ramp_frames <= len(window.pts) // 2
                or (previous_pts is not None and window.pts[0] <= previous_pts)
                or any(a >= b for a, b in zip(window.pts, window.pts[1:], strict=False))
            ):
                raise ValueError("render stitch: invalid source-clock windows")
            previous_end = window.start_frame + len(window.pts)
            previous_pts = window.pts[-1]
        return self


def _smoothstep(x):
    unit = np.clip(x, 0.0, 1.0)
    return unit * unit * (3.0 - 2.0 * unit)


class _Rejoin:
    """Resample the overlap and join the two shoulders inside a small ROI.

    ``subsample`` 2 applies the same map to a half-size (4:2:0) chroma plane.
    ``width`` and ``height`` are always the full frame's.
    """

    def __init__(self, mapping: StitchMap, width: int, height: int, subsample: int = 1):
        seam, radius, join_width = (
            mapping.seam_x,
            mapping.half_width,
            mapping.join_width,
        )
        top, bottom = mapping.rows
        top_fade, bottom_fade = mapping.edge_taper
        anchors = np.asarray(mapping.right_minus_left_px, dtype=np.float64)
        if (
            not 0 < join_width < radius
            or not 0 <= seam - radius < seam + radius <= width - 1
            or not 0 <= top < bottom <= height
            or min(top_fade, bottom_fade) <= 0
            or len(anchors) < 2
            or np.any(np.diff(anchors[:, 0]) <= 0)
            or anchors[0, 0] > top
            or anchors[-1, 0] < bottom - 1
        ):
            raise ValueError("render stitch: invalid native stitch map geometry")
        left = int(np.floor(seam - radius))
        right = int(np.ceil(seam + radius)) + 1
        # Preserve the reviewed ROI's fractional sampling grid.
        roi_x = max(0, left - 20)
        roi_y = max(0, top - 20)
        roi_right = min(width, int(seam + radius) + 21)
        roi_bottom = min(height, bottom + 20)
        self._crop = np.s_[roi_y:roi_bottom, roi_x:roi_right]
        self._editable = np.s_[top:bottom, left:right]
        x, y = np.meshgrid(
            np.arange(left, right, dtype=np.float32),
            np.arange(top, bottom, dtype=np.float32),
        )
        if subsample != 1:
            # Plane pixels whose centres fall inside the full-size edit region.
            columns = np.arange(-(-left // subsample), (right - 1) // subsample + 1)
            lines = np.arange(-(-top // subsample), (bottom - 1) // subsample + 1)
            self._crop = np.s_[
                roi_y // subsample : -(-roi_bottom // subsample),
                roi_x // subsample : -(-roi_right // subsample),
            ]
            self._editable = np.s_[
                lines[0] : lines[-1] + 1, columns[0] : columns[-1] + 1
            ]
            centre = np.float32((subsample - 1) / 2)
            x, y = np.meshgrid(
                columns.astype(np.float32) * subsample + centre,
                lines.astype(np.float32) * subsample + centre,
            )
        from_seam = x - seam
        bottom_boundary = min(bottom, height - 1)
        support = (
            _smoothstep(1.0 - np.abs(from_seam) / radius)
            * _smoothstep((y - top) / top_fade)
            * _smoothstep((bottom_boundary - y) / bottom_fade)
        )
        # Full-size position of the cropped plane's first pixel, and of the
        # last pixel a sample may use.
        first_x: float = roi_x
        first_y: float = roi_y
        last_x: float = roi_right - 1
        last_y: float = roi_bottom - 1
        if subsample != 1:
            first_x = roi_x // subsample * subsample + (subsample - 1) / 2
            first_y = roi_y // subsample * subsample + (subsample - 1) / 2
            last_x = (-(-roi_right // subsample) - 1) * subsample + (subsample - 1) / 2
            last_y = (-(-roi_bottom // subsample) - 1) * subsample + (subsample - 1) / 2
        self._x, self._y = x - first_x, y - first_y
        self._dx = self._delta(y, anchors[:, 0], anchors[:, 1], support)
        self._dy = self._delta(y, anchors[:, 0], anchors[:, 2], support)
        self._join = _smoothstep(from_seam / join_width)[..., None]
        for sign in (-1, 1):
            sample_x = self._x + sign * self._dx
            sample_y = self._y + sign * self._dy
            if (
                not np.isfinite(sample_x).all()
                or not np.isfinite(sample_y).all()
                or sample_x.min() < 0
                or sample_x.max() > last_x - first_x
                or sample_y.min() < 0
                or sample_y.max() > last_y - first_y
                or np.any(np.diff(sample_x, axis=1) <= 0)
                or np.any(np.diff(sample_y, axis=0) <= 0)
            ):
                raise ValueError(
                    "render stitch: map folds or samples outside the source"
                )
        if subsample != 1:
            # Full-size pixel offsets to offsets on the smaller plane.
            for offsets in (self._x, self._y, self._dx, self._dy):
                offsets /= subsample

    @staticmethod
    def _delta(y, sample_rows, offsets, support):
        return (
            np.interp(y[:, 0], sample_rows, offsets).astype(np.float32)[:, None]
            * support
            / 2
        )

    def apply_in_place(self, image, strength: float) -> None:
        import cv2

        roi = image[self._crop]
        dx, dy = self._dx * strength, self._dy * strength
        left = cv2.remap(roi, self._x - dx, self._y - dy, cv2.INTER_LINEAR)
        right = cv2.remap(roi, self._x + dx, self._y + dy, cv2.INTER_LINEAR)
        join = self._join if roi.ndim == 3 else self._join[..., 0]
        image[self._editable] = np.rint(
            left + (right.astype(np.float32) - left) * join
        ).astype(np.uint8)


class NativeStitchCorrection:
    """A profile and the state of its current sequential decode."""

    def __init__(self, profile: NativeStitchProfile, profile_sha256: str):
        self.profile = profile
        self.profile_sha256 = profile_sha256
        self._time_base = Fraction(*profile.time_base)
        self._windows = [
            (window, _Rejoin(window.map, *profile.source_size))
            for window in profile.windows
        ]
        self._chroma: dict[int, _Rejoin] = {}
        self.restart()

    def restart(self) -> None:
        """Return to the first frame, for a render that starts again."""
        self._next_window = 0
        self._applied_frames = 0

    @classmethod
    def load(
        cls,
        profile_path: Path,
        source_path: Path,
        *,
        verified_input_sha256: str | None = None,
    ) -> Self:
        raw = profile_path.read_bytes()
        profile = NativeStitchProfile.model_validate_json(raw)
        if verified_input_sha256 is None:
            with source_path.open("rb") as source:
                verified_input_sha256 = file_digest(source, "sha256").hexdigest()
        if profile.input_sha256 != verified_input_sha256:
            raise ValueError("render stitch: source SHA-256 mismatch")
        return cls(profile, sha256(raw).hexdigest())

    def validate_stream(
        self, width: int, height: int, time_base: Fraction | None
    ) -> None:
        if (width, height) != self.profile.source_size or time_base != self._time_base:
            raise ValueError(
                "render stitch: native source geometry or time base mismatch"
            )

    def apply_in_place(
        self,
        image: np.ndarray,
        frame_index: int,
        pts: int | None,
        time_base: Fraction | None,
    ) -> None:
        """Correct a native RGB frame."""
        self._apply((image,), frame_index, pts, time_base)

    def apply_planes(
        self,
        luma: np.ndarray,
        chroma: tuple[np.ndarray, ...],
        frame_index: int,
        pts: int | None,
        time_base: Fraction | None,
    ) -> None:
        """Correct a native 4:2:0 frame: its luma and its half-size chroma planes."""
        self._apply((luma, *chroma), frame_index, pts, time_base)

    def _apply(
        self,
        planes: tuple[np.ndarray, ...],
        frame_index: int,
        pts: int | None,
        time_base: Fraction | None,
    ) -> None:
        if (
            self.profile.coverage == "whole_source"
            and frame_index != self._applied_frames
        ):
            raise ValueError("render stitch: whole-source frames must arrive in order")
        if self._next_window == len(self._windows):
            if self.profile.coverage == "whole_source":
                raise ValueError("render stitch: input contains extra decoded frames")
            return
        window, rejoin = self._windows[self._next_window]
        index = frame_index - window.start_frame
        if index < 0:
            return
        if (
            index >= len(window.pts)
            or pts != window.pts[index]
            or time_base != self._time_base
        ):
            raise ValueError(
                f"render stitch: source clock mismatch at frame {frame_index}"
            )
        if window.ramp_frames:
            strength = float(
                _smoothstep(min(index, len(window.pts) - index) / window.ramp_frames)
            )
        else:
            strength = 1.0
        if strength:
            width, height = self.profile.source_size
            full, *chroma = planes
            expected = (height, width) if chroma else (height, width, 3)
            if (
                full.shape != expected
                or any(p.dtype != np.uint8 for p in planes)
                or any(p.shape != (height // 2, width // 2) for p in chroma)
            ):
                raise ValueError(
                    "render stitch: decoded frame is not the source's native size "
                    "and 8-bit format"
                )
            rejoin.apply_in_place(full, strength)
            if chroma:
                half = self._chroma.get(self._next_window)
                if half is None:
                    half = _Rejoin(window.map, width, height, subsample=2)
                    self._chroma[self._next_window] = half
                for plane in chroma:
                    half.apply_in_place(plane, strength)
            self._applied_frames += 1
        if index == len(window.pts) - 1:
            self._next_window += 1

    def finish(self) -> None:
        if self._next_window != len(self._windows):
            raise ValueError(
                "render stitch: reviewed windows outlast the decoded source"
            )

    def receipt(self) -> dict:
        return {
            "status": "applied" if self._applied_frames else "abstained",
            "reason": None if self._applied_frames else self.profile.evidence.summary,
            "profile_sha256": self.profile_sha256,
            "input_sha256": self.profile.input_sha256,
            "evidence": self.profile.evidence.model_dump(),
            "applied_frames": self._applied_frames,
        }
