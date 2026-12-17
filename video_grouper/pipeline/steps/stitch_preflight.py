"""Fit one native stitch map per recording before Homegrown render.

The misalignment belongs to the camera's optics for that recording. Match
phases play no part: a crossing in warm-up, at halftime or after the final
whistle is as good as one during play.

The report's ``status`` is one of:

- ``validated``: the renderer receives the map for the whole recording.
- ``abstained``: this recording should have been calibrated and was not; the
  render stays uncorrected and ``reason`` is a stable code for why.
- ``not_applicable``: automatic calibration was switched off or another
  correction is already in place. Finding no misalignment is ``abstained``,
  because nothing here can yet show that a join needs no correction.

A join that cuts sharply from one half to the other doubles nothing, so there is
no echo to fit. Its offset is read instead from people walking across it,
against the same reading at columns without a join (``stitch_cut``).

Nothing here depends on the camera's brand. The frame size only says where to
look first, and a fit whose echoes sit elsewhere is refused or moved there.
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
from video_grouper.pipeline.steps.render_stitch import (
    NativeStitchProfile,
    StitchMap,
    _Rejoin,
)
from video_grouper.utils.atomic_json import write_json
from video_grouper.utils.video_rotation import RotatedVideoError, refuse_rotated

logger = logging.getLogger(__name__)

# One budget for the whole recording. Twelve pooled crossings can leave the
# held-out check without a match; 48 support a full game (EXP-STITCH-03).
MAX_WINDOWS = 48
# At least three fit and two check crossings under the interleaved split.
MIN_WINDOWS = 6
# Readings at a sharp join and at its reference columns each need this many
# people. An axis is corrected only where its offset stands this many standard
# errors clear of zero, so a noisy reading never moves a seam that may be right.
MIN_CUT_PEOPLE = 25
CUT_SIGNIFICANCE = 2.5
CUT_BATCH = 12
# Working pixels. A fit is at its join once its echoes sit this close to it.
SETTLED = 2.0
MAX_REFITS = 10
# How far from a known join its echoes may sit. One 46 px away pulls them 23.
KNOWN_SEAM_REACH = 10.0


class _NoEvidence(ValueError):
    """Selection or decoded clock cannot support a correction."""


def _read_observations(detections, polygon, time_base, source_size):
    from video_grouper.inference.world_geometry import polygon_sha256

    binding = detections.get("input_binding") or {}
    rows = detections.get("people") or {}
    timestamps = detections.get("people_pts") or {}
    stride = detections.get("stride")
    if (
        detections.get("schema") != "candidates/2"
        or (detections.get("src_w"), detections.get("src_h")) != source_size
        or type(stride) is not int
        or stride < 1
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
    if type(phase) is not int or not 0 <= phase < stride:
        raise _NoEvidence("incomplete_person_observation_clock")
    expected = range(phase, detections["n_frames"], stride)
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


def _extract_samples(movie, video, samples, anchors, source, geometry):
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
                bgr = gray = None
                for sample in requests[index]:
                    if sample.get("native"):
                        # Read in source pixels, where a sharp join is one column.
                        if gray is None:
                            gray = frame.to_ndarray(format="gray")
                            if gray.shape != (geometry.height, geometry.width):
                                raise _NoEvidence("native_sample_geometry_mismatch")
                        x0, y0, x1, y1 = sample["bounds"]
                        crops[sample["id"]] = gray[y0:y1, x0:x1].copy()
                    else:
                        if bgr is None:
                            bgr = frame.to_ndarray(format="bgr24")
                            if bgr.shape != (geometry.height, geometry.width, 3):
                                raise _NoEvidence("native_sample_geometry_mismatch")
                        crops[sample["id"]] = geometry.crop(bgr, sample["bounds"])
                for sample in requests[index]:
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
    source: Path, source_size: tuple[int, int], time_base: Fraction, frame_count: int
) -> list[int]:
    """Read the presentation clock without materializing pixel arrays."""
    import av

    with av.open(str(source)) as movie:
        video = movie.streams.video[0]
        if (video.width, video.height) != source_size or video.time_base != time_base:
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
    source_size: tuple[int, int],
    time_base: Fraction,
    frame_count: int,
    witnesses: dict[int, int],
) -> tuple[list[int], str]:
    import av

    try:
        if motion_path is None:
            pts = _decode_source_pts(source, source_size, time_base, frame_count)
            origin = "native_decode"
        else:
            motion = RenderMotion.model_validate_json(motion_path.read_bytes())
            if (
                motion.input_sha256 != digest
                or motion.source_size != source_size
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


class _Recording:
    """One open recording and its people, measured at the shared working scale."""

    def __init__(self, movie, video, source, geometry, polygon, people, clocks):
        self.movie, self.video, self.source = movie, video, source
        self.geometry, self.clocks = geometry, clocks
        self.polygon = (polygon * geometry.scale).astype(np.float32)
        # The crossing finder needs people no more often than every four frames.
        stride = next(iter(pairwise(clocks)), (0, 4))
        stride = stride[1] - stride[0]
        thin = -(-4 // stride)
        self.stride = stride * thin
        self.people = {
            frame: boxes * geometry.scale
            for frame, boxes in list(people.items())[::thin]
        }
        # Crossings need a decoded person clock on both sides, so the recording
        # runs from its first to its last person observation.
        self.start, self.end = min(clocks), max(clocks) + 1
        self.sampled_pts: dict[int, int] = {}

    def crossings(self, column):
        from video_grouper.inference.stitch_scout import find_crossings

        return find_crossings(
            self.people,
            self.polygon,
            self.start,
            self.end,
            seam_x=column,
            stride=self.stride,
        )

    def extract(self, samples):
        crops, pts = _extract_samples(
            self.movie, self.video, samples, self.clocks, self.source, self.geometry
        )
        self.sampled_pts |= pts
        return crops

    def fit(self, column, crossings):
        """Return the selected crossings, the map or ``None``, the reason and evidence."""
        from video_grouper.inference.stitch_fit import assess_recording
        from video_grouper.inference.stitch_scout import samples_for, select_crossings

        selected = select_crossings(
            crossings,
            self.people,
            self.start,
            self.end,
            MAX_WINDOWS,
            seam_x=column,
            stride=self.stride,
        )
        centers = [crossing.frame for crossing, _, _ in selected]
        if len(selected) < MIN_WINDOWS:
            return centers, None, "too_few_usable_crossings", None
        samples = samples_for(selected, column, self.geometry.size)
        row_map, reason, evidence = assess_recording(
            samples,
            self.extract(samples),
            start=self.start,
            end=self.end,
            seam_x=column,
            size=self.geometry.size,
        )
        return centers, row_map, reason, evidence

    def join(self):
        """Locate a sharp join in source pixels from frames over the recording."""
        from video_grouper.inference.stitch_join import (
            JOIN_FRAMES,
            column_contrast,
            find_join,
        )

        frames = tuple(self.clocks)
        picks = np.linspace(0, len(frames) - 1, JOIN_FRAMES + 2, dtype=int)[1:-1]
        contrasts = []
        for pick in sorted(set(picks.tolist())):
            self.movie.seek(self.clocks[frames[pick]], stream=self.video, backward=True)
            frame = next(self.movie.decode(self.video), None)
            if frame is None:
                continue
            refuse_rotated(frame, str(self.source))
            contrasts.append(column_contrast(frame.to_ndarray(format="gray")))
        return find_join(contrasts)

    def cut(self, join):
        """Offset at a sharp join in source pixels, its standard error and counts."""
        from video_grouper.inference import stitch_cut

        people = {
            frame: boxes / self.geometry.scale for frame, boxes in self.people.items()
        }
        size = (self.geometry.width, self.geometry.height)
        spacing = round(stitch_cut.REFERENCE_SPACING * self.geometry.width)
        found, rows = {}, []
        for role, columns in (
            ("join", (join,)),
            ("reference", (join - spacing, join + spacing)),
        ):
            walks = [
                (walk, bounds)
                for column in columns
                for walk in stitch_cut.passes(people, column, self.stride)
                if (bounds := stitch_cut.crop_bounds(walk, size)) is not None
            ]
            if role == "join":
                rows = [walk["boxes"][:, [1, 3]] for walk, _ in walks]
            readings = []
            # A few walks at a time: every frame of a walk is decoded.
            for first in range(0, len(walks), CUT_BATCH):
                batch = walks[first : first + CUT_BATCH]
                samples = [
                    {
                        "id": f"cut-{role}-{first + n}-{frame}",
                        "frame": frame,
                        "kind": "cut",
                        "native": True,
                        "bounds": list(bounds),
                    }
                    for n, (walk, bounds) in enumerate(batch)
                    for frame in range(
                        int(walk["frames"][0]), int(walk["frames"][-1]) + 1
                    )
                ]
                crops = self.extract(samples)
                for n, (walk, bounds) in enumerate(batch):
                    prefix = f"cut-{role}-{first + n}-"
                    reading = stitch_cut.read_pass(
                        walk,
                        {
                            int(key[len(prefix) :]): crop
                            for key, crop in crops.items()
                            if key.startswith(prefix)
                        },
                        bounds,
                    )
                    if reading is not None:
                        readings.append(reading)
            found[role] = readings
        evidence = {
            "join_people": len(found["join"]),
            "reference_people": len(found["reference"]),
            "reference_columns": [join - spacing, join + spacing],
        }
        if min(evidence["join_people"], evidence["reference_people"]) < MIN_CUT_PEOPLE:
            return None, "too_few_people_cross_the_sharp_join", evidence
        at_join, join_error = stitch_cut.pooled(found["join"])
        zero, zero_error = stitch_cut.pooled(found["reference"])
        offset = at_join - zero
        error = np.hypot(join_error, zero_error)
        span = np.concatenate(rows)
        evidence.update(
            offset_px=[round(float(v), 3) for v in offset],
            standard_error_px=[round(float(v), 3) for v in error],
            zero_reference_px=[round(float(v), 3) for v in zero],
            people_rows=[float(np.percentile(span, 5)), float(np.percentile(span, 95))],
        )
        clear = np.abs(offset) >= CUT_SIGNIFICANCE * error
        evidence["corrected_axes"] = [bool(v) for v in clear]
        if not clear.any():
            return None, "sharp_join_offset_not_clear_of_zero", evidence
        return np.where(clear, offset, 0.0), None, evidence

    def scan(self):
        """Name a column away from the expected seam that looks misaligned."""
        from video_grouper.inference.stitch_scan import propose_column, scan_samples

        samples = scan_samples(
            self.people, self.start, self.end, self.geometry.size, self.stride
        )
        return propose_column(samples, self.extract(samples))


def _fit_at(recording, column, report):
    centers, row_map, reason, evidence = recording.fit(
        column, recording.crossings(column)
    )
    report.update(seam_x=column, crossing_centers=centers, reason=reason)
    if evidence is not None:
        report["evidence"] = evidence
    return row_map


def _settle(recording, row_map, report):
    """Move an accepted fit to the column its own echoes straddle.

    The matcher reaches some way past the column it is given, but only sees the
    nearer part of a join further out. Each fit therefore lands closer, and the
    halves must be joined exactly where the steps stop.
    """
    for _ in range(MAX_REFITS):
        if (
            row_map is None
            or abs(report["evidence"]["echo_column"] - report["seam_x"]) <= SETTLED
        ):
            return row_map
        row_map = _fit_at(recording, report["evidence"]["echo_column"], report)
    report["reason"] = "stitch_join_not_settled"
    return None


def _cut_map(seam, offset, evidence, geometry):
    """One offset for the rows people crossed, at the working scale."""
    top, bottom = (v * geometry.scale for v in evidence["people_rows"])
    top = max(0, int(top))
    bottom = min(geometry.size[1], int(np.ceil(bottom)) + 1)
    dx, dy = (round(float(v), 4) for v in offset)
    return {
        "seam_x": seam,
        "half_width": 78,
        "join_width": 3,
        "rows": [top, bottom],
        "edge_taper": [min(16, (bottom - top) // 3)] * 2,
        "right_minus_left_px": [[top, dx, dy], [bottom - 1, dx, dy]],
    }


def _find_map(recording, report):
    """Fill in the report and return an accepted map at the working scale."""
    geometry = recording.geometry
    if not geometry.seam_is_known:
        join, report["join"] = recording.join()
        if join is not None:
            seam = geometry.to_working(join)
            offset, reason, report["cut"] = recording.cut(join)
            report.update(seam_x=seam, reason=reason)
            if offset is None:
                return None
            return _cut_map(seam, offset * geometry.scale, report["cut"], geometry)
    column = geometry.expected_seam
    row_map = _fit_at(recording, column, report)
    if geometry.seam_is_known:
        if (
            row_map is not None
            and abs(report["evidence"]["echo_column"] - column) > KNOWN_SEAM_REACH
        ):
            # Another camera with this frame size joins its halves elsewhere.
            report["reason"] = "stitch_join_not_at_known_column"
            return None
        return row_map
    if row_map is not None:
        return _settle(recording, row_map, report)
    centers = report["crossing_centers"]
    # Nothing to correct at the expected column. Another camera may join its
    # halves elsewhere, so look there before drawing any conclusion.
    elsewhere, report["scan"] = recording.scan()
    if elsewhere is not None:
        return _settle(recording, _fit_at(recording, elsewhere, report), report)
    if len(centers) >= MIN_WINDOWS:
        report["reason"] = "stitch_join_not_found"
    return None


def _analyze(
    source: Path,
    detections_path: Path | None,
    field_path: Path | None,
    motion_path: Path | None = None,
):
    import av

    from video_grouper.inference.stitch_geometry import StitchGeometry

    with av.open(str(source)) as movie:
        video = movie.streams.video[0]
        source_size = (video.width, video.height)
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
        if (
            polygon.shape != (10, 2)
            or not np.isfinite(polygon.astype(np.float32)).all()
        ):
            raise _NoEvidence("invalid_native_field_outline")
        digest, people, clocks = _read_observations(
            detections, polygon, video.time_base, source_size
        )
        frame_count = detections["n_frames"]
        del detections
        geometry = StitchGeometry(*source_size)
        recording = _Recording(movie, video, source, geometry, polygon, people, clocks)
        report: dict[str, object] = {
            "status": "abstained",
            "detections_sha256": detections_sha256,
            "range": [recording.start, recording.end],
            "measured_size": list(geometry.size),
        }
        _verify_observation_source(source, digest)
        row_map = _find_map(recording, report)
        if row_map is None:
            return report, None
        row_map = geometry.source_map(row_map)
        try:
            # The renderer's own bounds and fold checks, in source pixels.
            _Rejoin(StitchMap.model_validate(row_map), *source_size)
        except ValueError:
            report["reason"] = "stitch_displacement_out_of_range"
            return report, None
        try:
            pts, clock_source = _full_source_clock(
                source,
                motion_path,
                digest,
                source_size,
                video.time_base,
                frame_count,
                clocks | recording.sampled_pts,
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
                "source_size": source_size,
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
        import cv2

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
                    Path(motion) if motion else None,
                )
            except _NoEvidence as error:
                report = {"status": "abstained", "reason": str(error)}
            except RotatedVideoError as error:
                logger.warning("stitch preflight: %s", error)
                report = {
                    "status": "abstained",
                    "reason": "rotated_recording_not_supported",
                }
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                av.FFmpegError,
                cv2.error,
            ) as error:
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
