"""Replay a small ball-track window between explicit human position anchors."""

from __future__ import annotations

import argparse
import bisect
import json
import math
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

import numpy as np

from video_grouper.inference.experiment_framer import (
    TrackConfig,
    candidate_rows,
    track_ball,
)
from video_grouper.utils.atomic_json import update_json


def read_artifact(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def indexed_candidates(data, offset):
    """Load original-pixel cached candidates, including off-field positions."""
    schema = data["schema"]
    if schema == "b_person_rows/1":
        size = data["width"], data["height"]
        rows = {
            frame: candidate_rows(samples, *size)
            for frame, samples in zip(data["frames"], data["balls"], strict=True)
        }
        if len(rows) != len(data["frames"]):
            raise ValueError("Legacy detector frame indices must be unique")
    elif schema == "candidates/2":
        size = data["src_w"], data["src_h"]
        # The routed rows can lose B candidates when Near replaces them.
        raw = data.get("raw_candidate_frames")
        selected = raw if raw is not None else data["frames"]
        rows = {
            int(frame) + offset: np.asarray(
                [row[:3] for row in samples], dtype=float
            ).reshape(-1, 3)
            for frame, samples in selected.items()
        }
        if len(rows) != len(selected):
            raise ValueError("Service detector frame indices must be unique")
    else:
        raise ValueError(f"Unsupported detector candidate schema: {schema}")
    if any(type(value) is not int or value <= 0 for value in size):
        raise ValueError("Candidate dimensions must be positive integers")
    if offset and schema != "candidates/2":
        raise ValueError("Candidate frame offset applies to service candidates only")
    if not rows or any(type(g) is not int or g < 0 for g in rows):
        raise ValueError("Candidate frames must be nonnegative source indices")
    return size, rows


def index_track(track, size):
    frames = track["frames"]
    if (
        not frames
        or any(type(g) is not int or g < 0 for g in frames)
        or frames != sorted(set(frames))
    ):
        raise ValueError("Baseline frames must be sorted, unique source indices")
    result = {}
    for g, point, confidence in zip(
        frames, track["ball_xy"], track["confidence"], strict=True
    ):
        xy = validate_point(point, size) if point is not None else None
        if (
            type(confidence) not in (int, float)
            or not 0 <= confidence <= 1
            or (xy is None) != (confidence == 0)
        ):
            raise ValueError(f"Invalid baseline confidence at source frame {g}")
        result[g] = (xy, confidence)
    return result


def validate_point(point, size):
    if (
        not isinstance(point, (list, tuple))
        or len(point) != 2
        or not all(
            type(value) in (int, float) and 0 <= value < limit
            for value, limit in zip(point, size, strict=True)
        )
    ):
        raise ValueError("Expected a point in original source pixel coordinates")
    return list(point)


def indexed_labels(rows):
    """Far-ball label exports use original global frame indices."""
    result = {}
    for row in rows:
        frame = row["frame_idx"]
        if type(frame) is not int or frame < 0 or frame in result:
            raise ValueError("Label frame indices must be unique and nonnegative")
        result[frame] = row
    return result


def human_label(labels, frame):
    row = labels.get(frame)
    if row is None or row.get("source") != "human":
        raise ValueError(f"No human label for requested source frame {frame}")
    return row


def ball_mark(labels, frame, size):
    row = human_label(labels, frame)
    if row["action"] != "ball":
        raise ValueError(f"Source frame {frame} needs a visible ball click")
    return validate_point([row["x"], row["y"]], size)


def frame_clock(track_frames, artifact, fps):
    if artifact is None:
        return {frame: frame / fps for frame in track_frames}
    numerator, denominator = artifact["time_base"]
    if (
        type(numerator) is not int
        or type(denominator) is not int
        or min(numerator, denominator) <= 0
    ):
        raise ValueError("Frame-clock time base must be a pair of positive integers")
    clock = {}
    for row in artifact["frames"]:
        frame, pts = row["g"], row["pts"]
        if type(frame) is not int or type(pts) is not int or frame in clock:
            raise ValueError("Frame-clock indices and ticks must be unique by frame")
        clock[frame] = pts * numerator / denominator
    if any(frame not in clock for frame in track_frames):
        raise ValueError("Frame clock does not cover the replay samples and anchors")
    times = [clock[frame] for frame in track_frames]
    if any(not math.isfinite(t) for t in times) or any(
        a >= b for a, b in pairwise(times)
    ):
        raise ValueError("Replay timestamps must be finite and increasing")
    return clock


def local_candidates(rows, size, expected, radius, negatives, reject_radius):
    if not np.isfinite(rows).all():
        raise ValueError("Cached candidates contain a nonfinite coordinate or score")
    xy = rows[:, :2]
    scores = rows[:, 2]
    distance = np.linalg.norm(xy - expected, axis=1)
    valid = (
        ((xy >= 0) & (xy < size)).all(axis=1)
        & (scores > 0)
        & (scores <= 1)
        & (distance <= radius)
    )
    for point in negatives:
        valid &= np.linalg.norm(xy - point, axis=1) > reject_radius
    local = rows[valid, :3].copy()
    # Within the corridor, favor candidates that better agree with both clicks.
    local[:, 2] *= np.exp(-0.5 * (distance[valid] / (radius * 0.65)) ** 2)
    return local


def replay_window(frames, clock, rows, rescan, size, anchors, negatives, settings):
    cfg = TrackConfig(
        angular_link=True,
        great_circle=True,
        max_link_s=settings.max_link_s,
    )
    evidence = {}
    for left, right in pairwise(anchors):
        lo = bisect.bisect_left(frames, left)
        hi = bisect.bisect_right(frames, right)
        window = frames[lo:hi]
        times = np.asarray([clock[frame] for frame in window])
        start, end = np.asarray(anchors[left]), np.asarray(anchors[right])
        options = [np.array([[*start, 1.0]])]
        original_counts = [1]
        for frame in window[1:-1]:
            fraction = (clock[frame] - times[0]) / (times[-1] - times[0])
            expected = start + fraction * (end - start)
            original, supplemental = (
                local_candidates(
                    source.get(frame, np.empty((0, 3))),
                    size,
                    expected,
                    settings.corridor_px,
                    negatives.get(frame, ()),
                    settings.distractor_px,
                )
                for source in (rows, rescan)
            )
            original_counts.append(len(original))
            options.append(np.concatenate((original, supplemental)))
        options.append(np.array([[*end, 1.0]]))
        original_counts.append(1)
        choices, _ = track_ball(
            times, options, None, cfg=cfg, image_size=size, link_endpoints=True
        )
        connected = choices[0] >= 0
        for frame, available, choice, original_count in zip(
            window, options, choices, original_counts, strict=True
        ):
            if frame in anchors:
                evidence[frame] = (anchors[frame], 1.0, "human_anchor")
            elif choice >= 0:
                source = "detector" if choice < original_count else "rescan_detector"
                evidence[frame] = (available[choice, :2].tolist(), 1.0, source)
            else:
                if not len(available):
                    reason = "no_local_candidate"
                elif not connected:
                    reason = "disconnected_anchors"
                else:
                    reason = "candidate_not_linked"
                evidence[frame] = (None, 0.0, reason)
    return evidence


def replay(candidates, baseline, labels, clock_artifact, args, rescan_artifact=None):
    size, cached = indexed_candidates(candidates, args.candidate_offset)
    track_space = baseline.get("coordinate_space")
    if track_space not in (None, "native"):
        raise ValueError("Replay needs a baseline mapped back to native source pixels")
    if candidates["schema"] == "candidates/2" and not (
        track_space == "native" or args.native_track
    ):
        raise ValueError(
            "Verify the service baseline uses native pixels before passing --native-track"
        )
    supplemental = {}
    if rescan_artifact is not None:
        if rescan_artifact["schema"] != "candidates/2":
            raise ValueError(
                "Rescan rows must be native candidates/2 with global frames"
            )
        rescan_size, supplemental = indexed_candidates(rescan_artifact, 0)
        if rescan_size != size:
            raise ValueError("Rescan rows use different source dimensions")
        original_video = (candidates.get("input_binding") or {}).get("video_sha256")
        rescan_video = (rescan_artifact.get("input_binding") or {}).get("video_sha256")
        if original_video and rescan_video and original_video != rescan_video:
            raise ValueError("Rescan rows belong to a different source video")
    track = index_track(baseline, size)
    label_map = indexed_labels(labels)
    anchors = {
        frame: ball_mark(label_map, frame, size) for frame in sorted(args.anchor)
    }
    first, last = min(anchors), max(anchors)
    if (
        first < min(track)
        or last > max(track)
        or first < min(cached)
        or last > max(cached)
    ):
        raise ValueError("Anchors must be within both source artifacts")
    if any(g <= first or g >= last for g in supplemental):
        raise ValueError("Rescan rows must be strictly inside the replay window")
    checks = sorted(set(args.check))
    if set(anchors) & set(checks) or set(args.distractor_frame) & set(checks):
        raise ValueError("Held-out checks must be separate from all corrections")
    frames = sorted(
        {g for g in track if first <= g <= last}
        | {g for g in cached if first <= g <= last}
        | anchors.keys()
        | supplemental.keys()
    )
    clock = frame_clock(frames, clock_artifact, args.fps)
    negatives = {}
    for frame in args.distractor_frame:
        if frame in anchors or frame not in frames:
            raise ValueError(
                "A distractor frame must be in the replay apart from anchors"
            )
        points = human_label(label_map, frame).get("distractors")
        if not points:
            raise ValueError(f"No clicked distractor at source frame {frame}")
        negatives[frame] = [validate_point(point, size) for point in points]

    evidence = replay_window(
        frames, clock, cached, supplemental, size, anchors, negatives, args
    )
    selected = track | {g: (xy, conf) for g, (xy, conf, _) in evidence.items()}
    scored = []
    for frame in checks:
        if frame not in evidence:
            raise ValueError("Check frames must be sampled within the replay window")
        truth = ball_mark(label_map, frame, size)
        previous = track.get(frame, (None, 0.0))[0]
        chosen = selected[frame][0]
        scored.append(
            {
                "frame": frame,
                "baseline_error_px": math.dist(previous, truth)
                if previous is not None
                else None,
                "replay_error_px": math.dist(chosen, truth)
                if chosen is not None
                else None,
            }
        )
    keys = sorted(selected)
    return baseline | {
        "coordinate_space": "native",
        "frames": keys,
        "ball_xy": [selected[g][0] for g in keys],
        "confidence": [selected[g][1] for g in keys],
        "replay": {
            "format": "local_ball_replay/1",
            "clock": "presentation" if clock_artifact is not None else "nominal_fps",
            "window": [first, last],
            "anchors": list(anchors),
            "distractor_frames": sorted(negatives),
            "corridor_px": args.corridor_px,
            "distractor_px": args.distractor_px,
            "max_link_s": args.max_link_s,
            "frames": [
                {
                    "frame": g,
                    "seconds_after_first_anchor": clock[g] - clock[first],
                    "evidence": result[2],
                }
                for g, result in evidence.items()
            ],
            "held_out_checks": scored,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument(
        "--track", type=Path, required=True, help="Baseline clip-framer-track.json"
    )
    parser.add_argument(
        "--labels", type=Path, required=True, help="Global-frame far-label export"
    )
    parser.add_argument(
        "--rescan",
        type=Path,
        help="Supplemental native candidates/2 on the global clock",
    )
    parser.add_argument("--anchor", type=int, action="append", required=True)
    parser.add_argument("--check", type=int, action="append", default=[])
    parser.add_argument("--distractor-frame", type=int, action="append", default=[])
    parser.add_argument("--distractor-px", type=float, default=12)
    parser.add_argument("--corridor-px", type=float, default=25)
    parser.add_argument("--max-link-s", type=float, default=0.65)
    parser.add_argument("--candidate-offset", type=int, default=0)
    parser.add_argument(
        "--native-track",
        action="store_true",
        help="Confirm an unmarked service track already uses original source pixels",
    )
    clock = parser.add_mutually_exclusive_group(required=True)
    clock.add_argument("--clock", type=Path, help="Frame map with global index and PTS")
    clock.add_argument("--fps", type=float, help="Nominal source FPS")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.anchor) < 2 or len(args.anchor) != len(set(args.anchor)):
        parser.error(
            "Provide distinct visible ball clicks in at least two --anchor frames"
        )
    scales = (args.corridor_px, args.distractor_px, args.max_link_s)
    if args.fps is not None:
        scales += (args.fps,)
    if args.candidate_offset < 0 or any(not math.isfinite(v) or v <= 0 for v in scales):
        parser.error(
            "Scale, timing and radius settings must be positive, and offset nonnegative"
        )
    try:
        names = ("candidates", "track", "labels", "clock", "rescan")
        inputs = {
            name: read_artifact(path) for name in names if (path := getattr(args, name))
        }
        result = replay(
            inputs["candidates"][0],
            inputs["track"][0],
            inputs["labels"][0],
            inputs["clock"][0] if args.clock else None,
            args,
            rescan_artifact=inputs["rescan"][0] if args.rescan else None,
        )
        result["replay"]["input_sha256"] = {
            key: value[1] for key, value in inputs.items()
        }

        def save(output):
            if args.output.exists():
                raise FileExistsError(f"Output already exists: {args.output}")
            output.update(result)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        update_json(str(args.output), save, strict=True)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Ball replay failed: {exc}\n")
    print(json.dumps(result["replay"], indent=2))


if __name__ == "__main__":
    main()
