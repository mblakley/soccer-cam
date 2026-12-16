"""Run the shared native stitch fit on one archived match half's original segments."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from training.cli.clip_render_stitch import SOURCE_BOUND_SCHEMA, source_sha256
from training.data_prep.game_sidecars import active_play_ranges
from training.data_prep.segment_decode import iter_frames_from_segments
from video_grouper.inference.stitch_fit import assess_windows
from video_grouper.inference.stitch_scout import (
    background_control,
    find_crossings,
    off_seam_control,
    samples_for,
)
from video_grouper.pipeline.steps.render_stitch import NATIVE_SIZE

SEAM_X = 3838.5
MAX_WINDOWS = 12
MAX_SEGMENTS = 6


def read_inputs(game_path, rows_path, start, end):
    game_raw = game_path.read_bytes()
    game_hash = sha256(game_raw).hexdigest()
    game = json.loads(game_raw)
    segments = game["segments"]
    if game.get("camera") != "reolink" or game.get("video_rotation") != 0:
        raise ValueError("Stitch calibration requires an unrotated Reolink recording")
    phases = active_play_ranges(segments, game["game_state"])
    if not any(first <= start < end <= after for first, after in phases):
        raise ValueError("The preflight range must be inside one verified active half")
    selected_segments = [
        segment
        for segment in segments
        if start < segment["global_offset"] + segment["frames"]
        and segment["global_offset"] < end
    ]
    cursor = start
    for segment in selected_segments:
        offset = segment["global_offset"]
        after = offset + segment["frames"]
        if (
            segment.get("corrupt")
            or (segment["w"], segment["h"]) != NATIVE_SIZE
            or not offset <= cursor < after
            or Path(segment["seg"]).name != segment["seg"]
        ):
            raise ValueError(
                "Invalid native source segment in the active preflight range"
            )
        cursor = after
    if cursor < end:
        raise ValueError("Native source segments do not cover the active range")
    polygon = np.asarray(game["field_polygon"], dtype=np.float32)
    if polygon.shape != (10, 2) or not np.isfinite(polygon).all():
        raise ValueError("Preflight needs a finite native field outline")

    rows_raw = rows_path.read_bytes()
    rows = json.loads(rows_raw)
    if (
        rows.get("schema") != "b_person_rows/1"
        or rows.get("game") != game["game_id"]
        or rows.get("game_json_sha256") != game_hash
        or rows.get("video_rotation") != 0
        or (rows.get("width"), rows.get("height")) != NATIVE_SIZE
        or not np.allclose(np.asarray(rows["polygon_px"]), polygon, atol=0.001, rtol=0)
    ):
        raise ValueError("Person detections do not match the native source manifest")
    frame_numbers = np.asarray(rows["frames"])
    if (
        frame_numbers.ndim != 1
        or frame_numbers.dtype.kind not in "iu"
        or len(frame_numbers) < 2
        or len(frame_numbers) != len(rows["player_boxes"])
        or np.any(np.diff(frame_numbers) != 4)
        or frame_numbers[0] > start + 3
        or frame_numbers[-1] < end - 4
    ):
        raise ValueError("Person detections must cover the active range at stride four")
    coordinates = np.tile(NATIVE_SIZE, 2)
    tracked = {
        int(frame): np.asarray(boxes, dtype=np.float64).reshape(-1, 4) * coordinates
        for frame, boxes in zip(frame_numbers, rows["player_boxes"], strict=True)
        if start <= frame < end
    }
    for boxes in tracked.values():
        if not np.isfinite(boxes).all() or np.any(boxes[:, :2] >= boxes[:, 2:]):
            raise ValueError("Invalid native person boxes in archived detections")
    return (
        game,
        game_hash,
        sha256(rows_raw).hexdigest(),
        selected_segments,
        polygon,
        tracked,
    )


def select_crossings(rows, polygon, segments, start, end, max_windows):
    # Each camera segment has a separate clock and may start after a discontinuity.
    candidates = []
    for segment in segments:
        lower = max(start, segment["global_offset"])
        upper = min(end, segment["global_offset"] + segment["frames"])
        candidates.extend(
            (crossing, segment, lower, upper)
            for crossing in find_crossings(rows, polygon, lower, upper, seam_x=SEAM_X)
        )
    candidates.sort(key=lambda item: (-item[0].quality, item[0].frame))
    bounds = np.linspace(start, end, min(6, max_windows) + 1)
    groups = [
        ([item for item in candidates if first <= item[0].frame < after], 1)
        for first, after in zip(bounds[:-1], bounds[1:], strict=True)
    ]
    chosen = []
    tested = set()
    chosen_segments = set()
    for group, limit in [*groups, (candidates, max_windows)]:
        count = 0
        for crossing, segment, lower, upper in group:
            if len(chosen) >= max_windows or count >= limit:
                break
            if crossing.frame in tested:
                continue
            tested.add(crossing.frame)
            if (
                segment["seg"] not in chosen_segments
                and len(chosen_segments) >= MAX_SEGMENTS
            ) or any(abs(crossing.frame - item[0].frame) < 78 for item in chosen):
                continue
            quiet = background_control(
                crossing.frame, SEAM_X, crossing.box, rows, lower, upper
            )
            control = off_seam_control(crossing, rows, lower, upper, SEAM_X)
            if quiet is not None and control is not None:
                chosen.append((crossing, quiet, control))
                chosen_segments.add(segment["seg"])
                count += 1
    return len(candidates), sorted(chosen, key=lambda item: item[0].frame)


def extract_samples(source, segments, samples):
    by_frame = defaultdict(list)
    for sample in samples:
        by_frame[sample["frame"]].append(sample)
    images = {}
    for segment in segments:
        first = segment["global_offset"]
        after = first + segment["frames"]
        wanted = [frame for frame in by_frame if first <= frame < after]
        if not wanted:
            continue
        name = f"{segment['seg']}.mp4"
        if not (source / name).is_file():
            raise ValueError(f"Missing staged original {name}")
        for frame, image in iter_frames_from_segments(
            source, [segment], wanted, 0, hwaccel=False, cluster_gap=24
        ):
            if (
                image.shape != (NATIVE_SIZE[1], NATIVE_SIZE[0], 3)
                or image.dtype != np.uint8
            ):
                raise ValueError("Decoded stitch sample is not a native BGR panorama")
            for sample in by_frame[frame]:
                left, top, right, bottom = sample["bounds"]
                images[sample["id"]] = image[top:bottom, left:right].copy()
                # Only relative sample times within one source segment enter the fit.
                sample["time_s"] = (frame - first) / float(segment["fps"])
                sample["source_segment"] = name
    if len(images) != len(samples):
        missing = sorted(
            {sample["frame"] for sample in samples if sample["id"] not in images}
        )
        raise ValueError(f"Missing exact native stitch samples at frames {missing}")
    return images


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".partial")
    pending.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    pending.replace(path)


def _source_stamp(path: Path) -> tuple[int, int, int]:
    details = path.stat()
    return details.st_ino, details.st_size, details.st_mtime_ns


def application_windows(fit, selected_centers, start, end):
    windows = fit["windows"]
    if not windows:
        return windows, "abstained"
    midpoint = (start + end) / 2
    if (
        len(windows) == len(selected_centers)
        and min(selected_centers) < midpoint <= max(selected_centers)
        and all(window["map"] == windows[0]["map"] for window in windows)
    ):
        # Every predeclared crossing accepted the same row map, including the
        # fitter's independent holdouts. This widens time, not spatial support.
        return [
            {"start": start, "end": end, "ramp_frames": 0, "map": windows[0]["map"]}
        ], "continuous_half"
    return windows, "validated_crossings"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("game-json", "segments-dir", "rows", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--start", required=True, type=int)
    parser.add_argument("--end", required=True, type=int)
    parser.add_argument(
        "--max-windows",
        type=int,
        default=MAX_WINDOWS,
        choices=range(1, MAX_WINDOWS + 1),
    )
    parser.add_argument("--report", type=Path, help="Native sample ledger")
    args = parser.parse_args()
    if args.report is not None and args.report.resolve() == args.output.resolve():
        parser.error("--report and --output must refer to separate files")

    cv2.setNumThreads(2)
    game, game_hash, rows_hash, segments, polygon, rows = read_inputs(
        args.game_json, args.rows, args.start, args.end
    )
    candidates, selected = select_crossings(
        rows, polygon, segments, args.start, args.end, args.max_windows
    )
    samples = samples_for(selected, SEAM_X)
    print(
        f"Stitch preflight: {candidates} candidates, {len(selected)} controlled windows, {len(samples)} samples",
        flush=True,
    )
    source_paths = (
        [args.segments_dir / f"{segment['seg']}.mp4" for segment in segments]
        if samples
        else []
    )
    stamps = {path: _source_stamp(path) for path in source_paths}
    source_digests = {path.name: source_sha256(path) for path in source_paths}
    images = extract_samples(args.segments_dir, segments, samples)
    if any(_source_stamp(path) != stamp for path, stamp in stamps.items()):
        raise ValueError("Native source changed during stitch preflight")
    fit = assess_windows(samples, images, start=args.start, end=args.end, seam_x=SEAM_X)
    selected_centers = [crossing.frame for crossing, _, _ in selected]
    windows, application_mode = application_windows(
        fit, selected_centers, args.start, args.end
    )
    ledger = {
        "game_sha256": game_hash,
        "rows_sha256": rows_hash,
        "active_range": [args.start, args.end],
        "source_sha256": source_digests,
        "candidates": candidates,
        "selected_centers": selected_centers,
        "samples": [
            {
                **sample,
                "native_bgr_sha256": sha256(images[sample["id"]].tobytes()).hexdigest(),
            }
            for sample in samples
        ],
    }
    profile = {
        "schema": SOURCE_BOUND_SCHEMA,
        "game_id": game["game_id"],
        "game_sha256": game_hash,
        "source_sha256": source_digests,
        "source_size": list(NATIVE_SIZE),
        "decision": fit["decision"],
        "evidence": {
            **fit["evidence"],
            "sha256": sha256(json.dumps(ledger, sort_keys=True).encode()).hexdigest(),
            "detector_rows_sha256": rows_hash,
            "active_range": ledger["active_range"],
            "windows_selected": len(selected),
            "native_samples": len(samples),
            "application_mode": application_mode,
            "validated_crossings": fit["windows"],
        },
        "windows": windows,
    }
    write_json(args.output, profile)
    if args.report:
        write_json(args.report, ledger)
    print(
        f"Stitch preflight {profile['decision']}: {len(profile['windows'])} supported windows",
        flush=True,
    )


if __name__ == "__main__":
    main()
