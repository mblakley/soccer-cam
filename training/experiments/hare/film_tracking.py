"""Uncached CPU tracking and camera observations for one native video stream."""

from bisect import bisect_left
from math import isfinite
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort

from training.experiments.hare import follow
from training.experiments.hare.exterior_hold import eligible
from training.experiments.hare.field_score import FLOOR, field_strips, ranked
from training.experiments.hare.recovery_schedule import (
    POLICY,
    RecoverySchedule,
    source_us,
)
from video_grouper.inference.detr_detector import TILE

PEAK_FIELDS = ("last_crop", "last_peaks", "last_candidate_peaks", "last_ranked_peaks")


def cpu_session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


class IndexedFrames(follow.FrameStore):
    """Remember the source index of the frame handed to a recovery search."""

    def __getitem__(self, t):
        self.selected = t
        return super().__getitem__(t)


class OnlineHare(follow.HareModel):
    """Register neighboring crops with the finalized motion for each source frame."""

    def __init__(self, n: int, folder: Path):
        folder = Path(folder)
        super().__init__(
            folder, cpu_session(folder / "hare.onnx"), keep=58, all_eligible_peaks=True
        )
        if self.spec["offsets"] != [-2, 0, 2]:
            raise ValueError("Unexpected Hare lookahead")
        self.frames = IndexedFrames(self.keep, raw=self.keep + 1)
        self.affine = np.full((n, 3, 3), np.nan)
        self.inverse = np.full_like(self.affine, np.nan)
        self.aligned_crops = 0

    def accept(self, i, affine):
        self.affine[i, :2, :] = affine
        self.affine[i, 2, :] = [0.0, 0.0, 1.0]
        self.inverse[i] = np.linalg.inv(self.affine[i])

    def _view(self, t, o, x0, y0, wide, high):
        raw = self.frames[t + o]
        if not o:
            return raw[y0 : y0 + high, x0 : x0 + wide]
        # Map the center frame's source pixels into the neighboring frame.
        affine = (self.affine[t + o] @ self.inverse[t])[:2].copy()
        affine[:, 2] += affine[:, :2] @ np.asarray([x0, y0])
        self.aligned_crops += 1
        return cv2.warpAffine(
            raw,
            affine,
            (wide, high),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )


class FieldSearch:
    """Answer a request for the ball with one pass of the hare over the whole field.

    The follower asks only when it lost the ball or doubts it, so nothing here runs on a timer.
    Detector B, through ``backup``, is asked only when the pass finds nothing."""

    def __init__(self, hare, polygon, size, backup, margin=100.0):
        self.hare, self.polygon, self.margin = hare, polygon, margin
        self.strips = field_strips(*size, polygon, margin)
        self.backup = backup
        self.seconds, self.passes = 0.0, 0

    def __call__(self, detector, frame, near, source_seconds):
        hare, t = self.hare, self.hare.frames.selected
        kept = {k: getattr(hare, k, None) for k in PEAK_FIELDS}
        started = perf_counter()
        peaks = []
        for box in self.strips:
            if hare.strip(t, box) is not None:
                peaks += [p for p in hare.last_candidate_peaks if p[2] >= FLOOR]
        rows = ranked(peaks, self.polygon, self.margin)
        self.seconds += perf_counter() - started
        self.passes += 1
        # the follower still reads what its own crop showed, and which frame it asked about
        for k, v in kept.items():
            setattr(hare, k, v)
        hare.frames.selected = t
        if rows:
            return rows, "field"
        return self.backup(detector, frame, near, source_seconds)


class RecoverySearch:
    """Reserve an attempt before detection. Detector runtimes are telemetry only."""

    def __init__(self):
        self.schedule = RecoverySchedule()
        self.full_seconds = self.local_seconds = 0.0

    def __call__(self, detector, frame, near, source_seconds):
        mode = self.schedule.reserve(
            source_us(source_seconds), near_first=near is not None
        )
        if mode == "full":
            started = perf_counter()
            rows = detector.detect(frame)
            self.full_seconds += perf_counter() - started
            return rows, "full"

        if mode == "deferred":
            return [], "deferred"

        origins = sorted(
            detector.origins,
            key=lambda origin: (
                (origin[0] + TILE / 2 - near[0]) ** 2
                + (origin[1] + TILE / 2 - near[1]) ** 2,
                origin[1],
                origin[0],
            ),
        )[: POLICY.local_tiles]
        started = perf_counter()
        rows = self.detect_tiles(detector, frame, origins)
        self.local_seconds += perf_counter() - started
        return rows, "local"

    @staticmethod
    def detect_tiles(detector, frame, origins):
        x, y = zip(*origins, strict=True)
        rectangle = min(x), min(y), max(x) + TILE, max(y) + TILE
        return detector._detect_tiles(frame, rectangle, origins)


class Search:
    """Record every search attempt and retain measured candidates by frame."""

    def __init__(self, detector, clock, hare, recovery):
        self.detector, self.clock, self.hare = detector, clock, hare
        self.scans, self.by_frame = [], {}
        self.recovery = recovery

    def query(self, frame, near):
        t = self.hare.frames.selected
        started = perf_counter()
        rows, mode = self.recovery(self.detector, frame, near, self.clock[t])
        elapsed = perf_counter() - started
        if mode != "deferred":
            self.by_frame.setdefault(t, []).extend(rows)
        self.scans.append(
            {
                "frame": t,
                "source_us": source_us(self.clock[t]),
                "near_first": near is not None,
                "cached": False,
                "wall_s": elapsed,
                "search_mode": mode,
                "candidates": rows,
            }
        )
        if mode == "full":
            print("Full recovery", t, "seconds", round(elapsed, 2), flush=True)
        return rows

    def detect(self, frame):
        return self.query(frame, None)

    def detect_near_first(self, frame, near):
        return self.query(frame, near)


def sample_ball(track, scans, grid, diameter, *, withheld=None):
    """Publish only track positions with detector evidence within two pixels."""
    sampled = {}
    for t in grid:
        sampled[t] = []
        val = track.out.get(t)
        if not eligible(val, withheld.get(t) if withheld else None) or val[2] not in (
            "hare",
            "tortoise",
            "back",
            "outside",
            "local",
            "ring",
        ):
            continue
        co = val[:2]
        evidence = [
            float(p[2])
            for p in track.rows[t]
            if p[2] is not None and np.linalg.norm(np.asarray(co) - p[:2]) <= 2.0
        ]
        evidence.extend(
            float(p[2])
            for p in scans.get(t, ())
            if np.linalg.norm(np.asarray(co) - p[:2]) <= 2.0
        )
        if evidence:
            sampled[t] = [[float(co[0]), float(co[1]), max(evidence), diameter(co)]]
    return sampled


def schedule_people(measured_people, frame_keys, seconds):
    """Map camera frames to nearest player measurements by time, preferring earlier ties.

    Empty measurements count. A proxy can come from the future, so use it only
    for camera planning and cap it at the last measurement available to the plan.
    """
    times = tuple(float(s) for s in seconds)
    if not all(map(isfinite, times)) or any(
        a >= b for a, b in zip(times, times[1:], strict=False)
    ):
        raise ValueError("Expected a finite strictly increasing picture clock")
    measured = {int(k): v for k, v in measured_people.items()}
    keys = list(frame_keys)
    if not measured or len(measured) != len(measured_people):
        raise ValueError("Need distinct real measurements")
    if not keys or len(set(map(int, keys))) != len(keys):
        raise ValueError("Need distinct observation frames")
    frames = sorted(measured)
    if any(not 0 <= f < len(times) for f in [*frames, *map(int, keys)]):
        raise ValueError("Frame outside source clock")
    stamps = [times[f] for f in frames]
    people, provenance = {}, {}
    for key in keys:
        frame = int(key)
        i = bisect_left(stamps, times[frame])
        candidates = frames[max(0, i - 1) : i + 1]
        chosen = candidates[0]
        if (
            len(candidates) == 2
            and times[candidates[1]] - times[frame] + 1e-9
            < times[frame] - times[chosen]
        ):
            chosen = candidates[1]
        people[key] = [list(row) for row in measured[chosen]]
        provenance[key] = {
            "kind": "measured" if chosen == frame else "proxy",
            "source_frame": chosen,
            "source_minus_target_s": times[chosen] - times[frame],
        }
    return people, provenance
