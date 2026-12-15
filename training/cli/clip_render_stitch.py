"""Apply reviewed dual-axis stitch maps before projecting an archived panorama.

The local two-shoulder rejoin comes from the December 14 recorded-stitch
investigation. A profile is specific to one recording and contains reviewed
windows on its native frame clock. The renderer can record an abstention when
the available calibration evidence is insufficient.
"""

import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.game_sidecars import active_play_ranges

_SCHEMA = "camera-stitch-profile/1"
_SUPPORTED_SIZE = (7680, 2160)


def _smoothstep(x):
    unit = np.clip(x, 0.0, 1.0)
    return unit * unit * (3.0 - 2.0 * unit)


class _Rejoin:
    """Resample the overlap and join the two shoulders inside a small ROI."""

    def __init__(self, mapping, width, height):
        seam, radius, join_width = (
            float(mapping[name]) for name in ("seam_x", "half_width", "join_width")
        )
        top, bottom = mapping["rows"]
        top_fade, bottom_fade = mapping["edge_taper"]
        anchors = np.asarray(mapping["right_minus_left_px"], dtype=np.float64)
        if (
            not np.isfinite([seam, radius, join_width]).all()
            or not 0 < join_width < radius
            or not 0 <= seam - radius < seam + radius <= width - 1
            or type(top) is not int
            or type(bottom) is not int
            or not 0 <= top < bottom <= height
            or not np.isfinite([top_fade, bottom_fade]).all()
            or not 0 < min(top_fade, bottom_fade)
            or anchors.ndim != 2
            or anchors.shape[0] < 2
            or anchors.shape[1] != 3
            or not np.isfinite(anchors).all()
            or np.any(np.diff(anchors[:, 0]) <= 0)
            or anchors[0, 0] > top
            or anchors[-1, 0] < bottom - 1
        ):
            raise ValueError("Invalid native stitch map geometry")
        left = int(np.floor(seam - radius))
        right = int(np.ceil(seam + radius)) + 1
        # Keep the reviewed ROI coordinates so OpenCV uses the same fractional
        # sample grid at the join.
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
        from_seam = x - seam
        bottom_boundary = min(bottom, height - 1)
        support = (
            _smoothstep(1.0 - np.abs(from_seam) / radius)
            * _smoothstep((y - top) / top_fade)
            * _smoothstep((bottom_boundary - y) / bottom_fade)
        )
        self._x, self._y = x - roi_x, y - roi_y
        self._dx = self._delta(y, anchors[:, 0], anchors[:, 1], support)
        self._dy = self._delta(y, anchors[:, 0], anchors[:, 2], support)
        self._join = _smoothstep(from_seam / join_width)[..., None]
        for sign in (-1, 1):
            sample_x = self._x + sign * self._dx
            sample_y = self._y + sign * self._dy
            if (
                sample_x.min() < 0
                or sample_x.max() > roi_right - roi_x - 1
                or sample_y.min() < 0
                or sample_y.max() > roi_bottom - roi_y - 1
                or np.any(np.diff(sample_x, axis=1) <= 0)
                or np.any(np.diff(sample_y, axis=0) <= 0)
            ):
                raise ValueError(
                    "Stitch map folds or samples outside the native panorama"
                )

    @staticmethod
    def _delta(y, sample_rows, offsets, support):
        return (
            np.interp(y[:, 0], sample_rows, offsets).astype(np.float32)[:, None]
            * support
            / 2
        )

    def apply_in_place(self, image, strength):
        roi = image[self._crop]
        dx, dy = self._dx * strength, self._dy * strength
        left = cv2.remap(roi, self._x - dx, self._y - dy, cv2.INTER_LINEAR)
        right = cv2.remap(roi, self._x + dx, self._y + dy, cv2.INTER_LINEAR)
        image[self._editable] = np.rint(
            left + (right.astype(np.float32) - left) * self._join
        ).astype(np.uint8)


class StitchCorrection:
    def __init__(
        self, width, height, status, reason, profile_sha256=None, evidence=None
    ):
        self._shape = (height, width, 3)
        self._status = status
        self._reason = reason
        self._profile_sha256 = profile_sha256
        self._evidence = evidence
        self._windows = []
        self._applied_frames = 0

    def apply_in_place(self, image, global_frame):
        """Apply the reviewed map to the pipeline-owned, decoded BGR or RGB image."""
        for start, end, ramp, rejoin in self._windows:
            if start <= global_frame < end:
                strength = (
                    float(
                        _smoothstep(
                            min(global_frame - start, end - global_frame) / ramp
                        )
                    )
                    if ramp
                    else 1.0
                )
                if strength:
                    if image.shape != self._shape or image.dtype != np.uint8:
                        raise ValueError(
                            "Decoded frame does not match the stitch profile"
                        )
                    rejoin.apply_in_place(image, strength)
                    self._applied_frames += 1
                break

    def receipt(self):
        return {
            "status": "applied" if self._applied_frames else self._status,
            "reason": None if self._applied_frames else self._reason,
            "profile_sha256": self._profile_sha256,
            "evidence": self._evidence,
            "applied_frames": self._applied_frames,
        }


def _covers_window(segments, start, end, size):
    cursor = start
    for segment in sorted(segments, key=lambda row: row["global_offset"]):
        first = segment["global_offset"]
        after = first + segment["frames"]
        if first <= cursor < after and (segment["w"], segment["h"]) == size:
            cursor = after
            if cursor >= end:
                return True
    return False


def load_stitch(
    profile_path: Path | None, *, game: dict, game_sha256: str, start: int, end: int
):
    """Select the explicitly reviewed stitch windows that overlap a render."""
    segments = game["segments"]
    size = (segments[0]["w"], segments[0]["h"])
    applicable = (
        game.get("camera") == "reolink"
        and game.get("video_rotation") == 0
        and size == _SUPPORTED_SIZE
    )
    if profile_path is None:
        if applicable:
            return StitchCorrection(*size, "abstained", "missing_validated_profile")
        return StitchCorrection(
            *size, "not_applicable", "unsupported_camera_or_geometry"
        )
    raw = profile_path.read_bytes()
    profile = json.loads(raw)
    if (
        profile.get("schema") != _SCHEMA
        or profile.get("game_id") != game["game_id"]
        or profile.get("game_sha256") != game_sha256
        or profile.get("source_size") != list(size)
    ):
        raise ValueError(
            "Stitch profile does not match the game manifest and native dimensions"
        )
    evidence = profile["evidence"]
    if not evidence.get("summary") or not re.fullmatch(
        r"[a-f0-9]{64}", evidence["sha256"]
    ):
        raise ValueError("Stitch profile is missing its review evidence")
    digest = hashlib.sha256(raw).hexdigest()
    decision = profile["decision"]
    windows = profile["windows"]
    if decision == "abstained" and not windows:
        return StitchCorrection(
            *size, "abstained", evidence["summary"], digest, evidence
        )
    if decision != "applied" or not windows or not applicable:
        raise ValueError(
            "Stitch correction requires reviewed windows on an unrotated Reolink panorama"
        )

    active = active_play_ranges(segments, game.get("game_state"))
    correction = StitchCorrection(
        *size, "abstained", "outside_validated_windows", digest, evidence
    )
    previous_end = 0
    for window in windows:
        lo, hi, ramp = window["start"], window["end"], window.get("ramp_frames", 0)
        if (
            any(type(value) is not int for value in (lo, hi, ramp))
            or not 0 <= previous_end <= lo < hi
            or not 0 <= ramp <= (hi - lo) // 2
            or not any(a <= lo < hi <= b for a, b in active)
            or not _covers_window(segments, lo, hi, size)
        ):
            raise ValueError(
                "Stitch profile windows must be ordered, non-overlapping native match play"
            )
        if lo < end and start < hi:
            correction._windows.append((lo, hi, ramp, _Rejoin(window["map"], *size)))
        previous_end = hi
    return correction
