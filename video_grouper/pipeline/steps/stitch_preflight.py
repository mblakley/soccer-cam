"""Fit one native stitch map per recording before Homegrown render.

The misalignment belongs to the camera's optics for that recording. Match
phases play no part: a crossing in warm-up, at halftime or after the final
whistle is as good as one during play.

The report's ``status`` is one of:

- ``validated``: the renderer receives the map for the whole recording.
- ``abstained``: this recording should have been calibrated and was not; the
  render stays uncorrected and ``reason`` is a stable code for why.
- ``not_applicable``: automatic calibration had nothing to do here.
"""

from __future__ import annotations

import asyncio
import json
import logging
from bisect import bisect_left, bisect_right
from fractions import Fraction
from hashlib import file_digest, sha256
from itertools import pairwise
from pathlib import Path
from typing import cast

import numpy as np
from pydantic import BaseModel

from video_grouper.pipeline import register_step
from video_grouper.pipeline.base import PipelineStep, StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps.render_motion import RenderMotion
from video_grouper.pipeline.steps.render_stitch import NATIVE_SIZE, NativeStitchProfile
from video_grouper.utils.atomic_json import write_json
from video_grouper.utils.video_rotation import refuse_rotated

logger = logging.getLogger(__name__)

# The validated fused-panorama geometry is the native unrotated Reolink mode.
SEAM_X = 3838.5
# One budget for the whole recording. Twelve pooled crossings can leave the
# held-out check without a match; 48 support a full game (EXP-STITCH-03).
MAX_WINDOWS = 48
# At least three fit and two check crossings under the interleaved split.
MIN_WINDOWS = 6


class _NoEvidence(ValueError):
    """Selection or decoded clock cannot support a correction."""


def _is_reolink(metadata: dict[str, str], group_camera: str | None) -> bool:
    camera_type = metadata.get("camera_type")
    if camera_type:
        return camera_type.strip().lower() == "reolink"
    comment = metadata.get("comment", "").strip().lower()
    if comment.startswith("camera: ") and comment.endswith(")"):
        return comment.endswith(" (reolink)")
    return group_camera == "reolink"


def _group_camera(group_dir: Path) -> str | None:
    # The normal trim remux does not copy container tags. The downloaded
    # segments' state still records the actual source camera for this group.
    if not (group_dir / "state.json").is_file():
        return None
    from video_grouper.models import DirectoryState

    first = DirectoryState(str(group_dir)).get_first_file()
    if first and first.metadata:
        value = first.metadata.get("camera_type")
        if isinstance(value, str):
            return value.strip().lower()
    return None


def _read_observations(detections, polygon, time_base):
    from video_grouper.inference.world_geometry import polygon_sha256

    binding = detections.get("input_binding") or {}
    rows = detections.get("people") or {}
    timestamps = detections.get("people_pts") or {}
    if (
        detections.get("schema") != "candidates/2"
        or (detections.get("src_w"), detections.get("src_h")) != NATIVE_SIZE
        or detections.get("stride") != 4
        or not isinstance(binding.get("video_sha256"), str)
        or binding.get("polygon_sha256") != polygon_sha256(polygon)
        or detections.get("time_base") != [time_base.numerator, time_base.denominator]
        or not rows
        or rows.keys() != timestamps.keys()
    ):
        raise _NoEvidence("missing_source_bound_person_observations")
    if type(detections.get("n_frames")) is not int:
        raise _NoEvidence("missing_source_bound_person_observations")
    phase = detections.get("sample_phase", 0)
    if type(phase) is not int or not 0 <= phase < 4:
        raise _NoEvidence("incomplete_person_observation_clock")
    expected = range(phase, detections["n_frames"], 4)
    if len(rows) != len(expected) or any(str(i) not in rows for i in expected):
        raise _NoEvidence("incomplete_person_observation_clock")
    clocks = {i: timestamps[str(i)] for i in expected}
    if any(type(pts) is not int for pts in clocks.values()) or any(
        a >= b for a, b in pairwise(clocks.values())
    ):
        raise _NoEvidence("incomplete_person_observation_clock")
    boxes = {}
    for i in expected:
        entries = np.asarray(rows[str(i)], dtype=np.float64).reshape(-1, 4)
        if (
            not np.isfinite(entries).all()
            or np.any(entries[:, 0] >= entries[:, 2])
            or np.any(entries[:, 1] >= entries[:, 3])
        ):
            raise _NoEvidence("invalid_native_person_boxes")
        boxes[i] = entries
    return binding["video_sha256"], boxes, clocks


def _verify_observation_source(source: Path, digest: str) -> None:
    with source.open("rb") as media:
        if file_digest(media, "sha256").hexdigest() != digest:
            raise _NoEvidence("person_observation_source_sha256_mismatch")


def _request_clusters(requested):
    """Coalesce nearby native requests and leave distant requests as seeks."""
    cluster = []
    for index in sorted(requested):
        if cluster and index - cluster[-1] > 24:
            yield cluster
            cluster = []
        cluster.append(index)
    if cluster:
        yield cluster


def _extract_samples(movie, video, samples, anchors, source):
    """Bind intermediate frames by counting between verified decode anchors."""
    requests = {}
    for sample in samples:
        requests.setdefault(sample["frame"], []).append(sample)
    # Include every decoded PTS in each prospective correction window, even
    # where the matcher does not need the native image.
    seam_spans = {}
    for sample in samples:
        if sample["kind"] == "seam":
            seam_spans.setdefault(sample["window_id"], []).append(sample["frame"])
    requested = requests.keys() | {
        frame
        for span in seam_spans.values()
        for frame in range(min(span), max(span) + 1)
    }
    scanned = {}
    crops = {}
    anchor_frames = tuple(anchors)
    for cluster in _request_clusters(requested):
        first = bisect_right(anchor_frames, cluster[0]) - 1
        last = bisect_left(anchor_frames, cluster[-1])
        if first < 0 or last >= len(anchor_frames):
            raise _NoEvidence("samples_outside_person_observation_clock")
        lo, hi = anchor_frames[first], anchor_frames[last]
        movie.seek(anchors[lo], stream=video, backward=True)
        index = lo
        previous = None
        for frame in movie.decode(video):
            pts = frame.pts
            if pts is None or frame.time_base != video.time_base:
                raise _NoEvidence("native_sample_clock_mismatch")
            if pts < anchors[lo] and previous is None:
                continue
            if (previous is not None and pts <= previous) or (
                index in anchors and pts != anchors[index]
            ):
                raise _NoEvidence("native_sample_clock_mismatch")
            refuse_rotated(frame, str(source))
            previous = pts
            if index in requested:
                scanned[index] = pts
            if index in requests:
                bgr = frame.to_ndarray(format="bgr24")
                if bgr.shape != (NATIVE_SIZE[1], NATIVE_SIZE[0], 3):
                    raise _NoEvidence("native_sample_geometry_mismatch")
                for sample in requests[index]:
                    x0, y0, x1, y1 = sample["bounds"]
                    crops[sample["id"]] = bgr[y0:y1, x0:x1].copy()
                    sample["time_s"] = float(
                        (pts - anchors[anchor_frames[0]]) * video.time_base
                    )
            if index == hi:
                break
            index += 1
        else:
            raise _NoEvidence("native_sample_clock_incomplete")
    return crops, scanned


def _decode_source_pts(
    source: Path, time_base: Fraction, frame_count: int
) -> list[int]:
    """Read the presentation clock without materializing pixel arrays."""
    import av

    with av.open(str(source)) as movie:
        video = movie.streams.video[0]
        if (video.width, video.height) != NATIVE_SIZE or video.time_base != time_base:
            raise _NoEvidence("full_source_clock_mismatch")
        pts: list[int] = []
        for frame in movie.decode(video):
            refuse_rotated(frame, str(source))
            if (
                frame.pts is None
                or frame.time_base != time_base
                or len(pts) == frame_count
            ):
                raise _NoEvidence("full_source_clock_mismatch")
            pts.append(frame.pts)
    return pts


def _full_source_clock(
    source: Path,
    motion_path: Path | None,
    digest: str,
    time_base: Fraction,
    frame_count: int,
    witnesses: dict[int, int],
) -> tuple[list[int], str]:
    import av

    try:
        if motion_path is None:
            pts = _decode_source_pts(source, time_base, frame_count)
            origin = "native_decode"
        else:
            motion = RenderMotion.model_validate_json(motion_path.read_bytes())
            if (
                motion.input_sha256 != digest
                or motion.source_size != NATIVE_SIZE
                or Fraction(*motion.time_base) != time_base
            ):
                raise _NoEvidence("full_source_clock_mismatch")
            pts = [row.pts for row in motion.frames]
            origin = "render_motion"
    except _NoEvidence:
        raise
    except (OSError, ValueError, av.FFmpegError) as error:
        raise _NoEvidence("full_source_clock_unavailable") from error
    if (
        not pts
        or len(pts) != frame_count
        or any(a >= b for a, b in pairwise(pts))
        or any(pts[index] != clock for index, clock in witnesses.items())
    ):
        raise _NoEvidence("full_source_clock_mismatch")
    return pts, origin


def _analyze(
    source: Path,
    detections_path: Path | None,
    field_path: Path | None,
    group_dir: Path,
    motion_path: Path | None = None,
):
    import av

    from video_grouper.inference.stitch_fit import assess_recording
    from video_grouper.inference.stitch_scout import (
        find_crossings,
        samples_for,
        select_crossings,
    )

    with av.open(str(source)) as movie:
        video = movie.streams.video[0]
        if (video.width, video.height) != NATIVE_SIZE or not _is_reolink(
            movie.metadata, _group_camera(group_dir)
        ):
            return {
                "status": "not_applicable",
                "reason": "unsupported_camera_or_geometry",
            }, None
        # Only a supported recording can be missing its calibration evidence.
        if detections_path is None or field_path is None:
            raise _NoEvidence("missing_preflight_artifacts")
        if video.time_base is None:
            raise _NoEvidence("missing_native_video_clock")
        raw = detections_path.read_bytes()
        detections_sha256 = sha256(raw).hexdigest()
        detections = json.loads(raw)
        del raw
        polygon = np.asarray(
            json.loads(field_path.read_bytes())["polygon"], dtype=np.float64
        )
        native_polygon = polygon.astype(np.float32)
        if polygon.shape != (10, 2) or not np.isfinite(native_polygon).all():
            raise _NoEvidence("invalid_native_field_outline")
        digest, people, clocks = _read_observations(
            detections, polygon, video.time_base
        )
        frame_count = detections["n_frames"]
        del detections
        # Crossings need a decoded person clock on both sides, so the recording
        # runs from its first to its last person observation.
        start, end = min(clocks), max(clocks) + 1
        selected = select_crossings(
            find_crossings(people, native_polygon, start, end, seam_x=SEAM_X),
            people,
            start,
            end,
            MAX_WINDOWS,
            seam_x=SEAM_X,
        )
        report: dict[str, object] = {
            "status": "abstained",
            "reason": "too_few_usable_crossings",
            "detections_sha256": detections_sha256,
            "range": [start, end],
            "crossing_centers": [crossing.frame for crossing, _, _ in selected],
        }
        if len(selected) < MIN_WINDOWS:
            return report, None
        _verify_observation_source(source, digest)
        samples = samples_for(selected, SEAM_X)
        crops, sampled_pts = _extract_samples(movie, video, samples, clocks, source)
        row_map, reason, report["evidence"] = assess_recording(
            samples, crops, start=start, end=end, seam_x=SEAM_X
        )
        if row_map is None:
            report["reason"] = reason
            return report, None
        try:
            pts, clock_source = _full_source_clock(
                source,
                motion_path,
                digest,
                video.time_base,
                frame_count,
                clocks | sampled_pts,
            )
        except _NoEvidence as error:
            report["reason"] = str(error)
            return report, None
        report.update(
            status="validated",
            reason=None,
            application={
                "scope": "whole_source",
                "clock_source": clock_source,
                "start_frame": 0,
                "end_frame_exclusive": len(pts),
                "first_pts": pts[0],
                "last_pts": pts[-1],
            },
        )
        profile = NativeStitchProfile.model_validate(
            {
                "format": "render_stitch/1",
                "input_sha256": digest,
                "camera": "reolink",
                "source_size": NATIVE_SIZE,
                "time_base": [video.time_base.numerator, video.time_base.denominator],
                "decision": "applied",
                "coverage": "whole_source",
                "evidence": {
                    "summary": "Native foreground passed independent crossing and control checks.",
                    "sha256": sha256(
                        json.dumps(report, sort_keys=True).encode()
                    ).hexdigest(),
                },
                "windows": [{"start_frame": 0, "pts": pts, "map": row_map}],
            }
        )
    return report, profile


class StitchPreflightConfig(BaseModel):
    enabled: bool = False


class StitchPreflightStep(PipelineStep[StitchPreflightConfig]):
    name = "stitch_preflight"
    config_model = StitchPreflightConfig
    consumes = ("input_path",)
    produces = ("stitch_preflight_report_path",)
    requires = ("av", "cv2")
    runtime = "service"
    resources = ("ram_heavy",)

    async def run(self, manifest: PipelineManifest, ctx: StepContext) -> bool:
        import av

        manifest.artifacts.pop("render_stitch_path", None)
        source = Path(cast(str, manifest.get("input_path")))
        installed = manifest.get("stitched_path")
        reviewed = ctx.group_dir / "reviewed-native-stitch.json"
        detections = manifest.get("detections_path")
        polygon = manifest.get("field_polygon_path")
        motion = manifest.get("render_motion_path")
        profile = None
        if not self.config.enabled:
            report = {
                "status": "not_applicable",
                "reason": "automatic_preflight_disabled",
            }
        elif installed is not None and Path(installed) == source:
            report = {
                "status": "not_applicable",
                "reason": "install_profile_already_applied",
            }
        elif reviewed.is_file():
            report = {
                "status": "not_applicable",
                "reason": "verified_profile_supplied_to_renderer",
            }
        else:
            try:
                report, profile = await asyncio.to_thread(
                    _analyze,
                    source,
                    Path(detections) if detections else None,
                    Path(polygon) if polygon else None,
                    ctx.group_dir,
                    Path(motion) if motion else None,
                )
            except _NoEvidence as error:
                report = {"status": "abstained", "reason": str(error)}
            except (OSError, ValueError, TypeError, KeyError, av.FFmpegError) as error:
                logger.warning(
                    "stitch preflight: unusable calibration evidence (%s)", error
                )
                report = {
                    "status": "abstained",
                    "reason": "unusable_calibration_evidence",
                }
        report_path = ctx.group_dir / "stitch-preflight-report.json"
        write_json(str(report_path), report)
        manifest.put("stitch_preflight_report_path", str(report_path))
        if profile is not None:
            profile_path = ctx.group_dir / "stitch-preflight-profile.json"
            write_json(str(profile_path), profile.model_dump(mode="json"))
            manifest.put("render_stitch_path", str(profile_path))
        return True


register_step(StitchPreflightStep.name, StitchPreflightStep, StitchPreflightConfig)
