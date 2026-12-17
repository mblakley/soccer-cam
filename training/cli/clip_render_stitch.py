"""Apply reviewed dual-axis stitch maps before projecting an archived panorama.

The local two-shoulder rejoin comes from the December 14 recorded-stitch
investigation. A profile is specific to one recording and contains reviewed
windows on its native frame clock. The renderer can record an abstention when
the available calibration evidence is insufficient.
"""

import hashlib
import json
import re
from hashlib import file_digest
from pathlib import Path

import numpy as np

from training.data_prep.game_sidecars import active_play_ranges
from video_grouper.pipeline.steps.render_stitch import (
    StitchMap,
    _Rejoin,
    _smoothstep,
)

_ARCHIVED_SCHEMA = "camera-stitch-profile/1"
SOURCE_BOUND_SCHEMA = "camera-stitch-profile/2"
# The archived profiles this tool replays were reviewed on this camera mode only.
REOLINK_SIZE = (7680, 2160)


def source_sha256(path: Path) -> str:
    with path.open("rb") as video:
        return file_digest(video, "sha256").hexdigest()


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


def _check_bound_sources(
    profile, segments, start, end, segments_dir, verified_source_sha256
):
    first, after = profile["evidence"]["active_range"]
    if (
        any(type(frame) is not int for frame in (first, after))
        or not 0 <= first < after
    ):
        raise ValueError("Stitch profile has an invalid source interval")
    sources = {
        f"{segment['seg']}.mp4": (segment["global_offset"], segment["frames"])
        for segment in segments
        if segment["global_offset"] < after
        and segment["global_offset"] + segment["frames"] > first
    }
    binding = profile.get("source_sha256")
    if (
        not isinstance(binding, dict)
        or binding.keys() != sources.keys()
        or not all(
            isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest)
            for digest in binding.values()
        )
    ):
        raise ValueError("Stitch profile is missing its source segment digests")
    for name, (offset, frames) in sources.items():
        if not (offset < end and offset + frames > start):
            continue
        actual = verified_source_sha256.get(name)
        if actual is None:
            if segments_dir is None:
                raise ValueError("Stitch profile requires the original source segments")
            actual = source_sha256(segments_dir / name)
        if binding[name] != actual:
            raise ValueError(f"Stitch profile source SHA-256 mismatch for {name}")
    return first, after


def load_stitch(
    profile_path: Path | None,
    *,
    game: dict,
    game_sha256: str,
    start: int,
    end: int,
    segments_dir: Path | None = None,
    verified_source_sha256: dict[str, str] | None = None,
):
    """Select the reviewed windows and verify the current profile's source bindings."""
    segments = game["segments"]
    size = (segments[0]["w"], segments[0]["h"])
    applicable = (
        game.get("camera") == "reolink"
        and game.get("video_rotation") == 0
        and size == REOLINK_SIZE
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
        profile.get("schema") not in (_ARCHIVED_SCHEMA, SOURCE_BOUND_SCHEMA)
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
    if profile["schema"] == SOURCE_BOUND_SCHEMA:
        verified_range = _check_bound_sources(
            profile, segments, start, end, segments_dir, verified_source_sha256 or {}
        )
        if not any(a <= verified_range[0] < verified_range[1] <= b for a, b in active):
            raise ValueError("Stitch profile source interval is outside active play")
        active = [verified_range]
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
            mapping = StitchMap.model_validate(window["map"])
            correction._windows.append((lo, hi, ramp, _Rejoin(mapping, *size)))
        previous_end = hi
    return correction
