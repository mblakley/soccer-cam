"""Measure a recording's stitch from bounded, frame-exact active-play samples."""

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.game_sidecars import active_play_ranges
from training.data_prep.segment_decode import iter_frames_from_segments

NATIVE_SIZE = (7680, 2160)
SEAM_X = 3838.5
MAX_WINDOWS = 12
MAX_SEGMENTS = 6
SEARCH_FRAMES = 72
SAMPLE_OFFSETS = (-6, -4, -2, 0, 2, 4, 6)


@dataclass(frozen=True)
class Crossing:
    frame: int
    box: np.ndarray
    observations: tuple
    segment: dict
    quality: float


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_inputs(game_path, rows_path, start, end):
    game_raw = game_path.read_bytes()
    game_hash = digest(game_raw)
    game = json.loads(game_raw)
    segments = game["segments"]
    size = tuple(segments[0][key] for key in ("w", "h"))
    if game.get("camera") != "reolink" or size != NATIVE_SIZE:
        raise ValueError(
            "Stitch calibration requires a native 7680×2160 Reolink recording"
        )
    if game.get("video_rotation") != 0:
        raise ValueError("Stitch calibration requires unrotated native frames")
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
        if (
            segment.get("corrupt")
            or (segment["w"], segment["h"]) != size
            or not segment["global_offset"]
            <= cursor
            < segment["global_offset"] + segment["frames"]
            or Path(segment["seg"]).name != segment["seg"]
        ):
            raise ValueError(
                "Invalid native source segment in the active preflight range"
            )
        cursor = segment["global_offset"] + segment["frames"]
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
        or rows.get("video_rotation") != game["video_rotation"]
        or (rows.get("width"), rows.get("height")) != size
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
        raise ValueError(
            "Person detections must cover the native active range at stride four"
        )
    tracked = {
        int(g): np.asarray(boxes, dtype=np.float64).reshape(-1, 4) * np.tile(size, 2)
        for g, boxes in zip(frame_numbers, rows["player_boxes"], strict=True)
        if start <= g < end
    }
    if any(not np.isfinite(boxes).all() for boxes in tracked.values()):
        raise ValueError("Person detections contain non-finite coordinates")
    return game, game_hash, digest(rows_raw), selected_segments, polygon, tracked


def center(box):
    return (box[:2] + box[2:]) / 2


def foot(box):
    return (float((box[0] + box[2]) / 2), float(box[3]))


def isolated(box, others):
    horizontal_margin = max(12, 0.23 * (box[2] - box[0]))
    overlap = (
        (others[:, 0] < box[2] + horizontal_margin)
        & (others[:, 2] > box[0] - horizontal_margin)
        & (others[:, 1] < box[3] - 0.12 * (box[3] - box[1]))
        & (others[:, 3] > box[1] + 0.12 * (box[3] - box[1]))
    )
    return np.count_nonzero(overlap) == 1


def follow(start, initial, rows, direction, lower, upper):
    selected = []
    last_frame = start
    last = initial
    velocity = np.zeros(2)
    for distance in range(4, SEARCH_FRAMES + 1, 4):
        frame = start + direction * distance
        if not lower <= frame < upper or abs(frame - last_frame) > 12:
            break
        boxes = rows[frame]
        if not len(boxes):
            continue
        last_size = last[2:] - last[:2]
        step = (frame - last_frame) / 4
        locations = (boxes[:, :2] + boxes[:, 2:]) / 2
        size = (boxes[:, 2:] - boxes[:, :2]) / last_size
        error = np.linalg.norm(locations - center(last) - velocity * step, axis=1)
        valid = (
            (size[:, 1] >= 0.68)
            & (size[:, 1] <= 1.48)
            & (size[:, 0] >= 0.48)
            & (size[:, 0] <= 2.1)
            & (error <= max(15, 0.34 * last_size[1]) * abs(step))
        )
        eligible = np.flatnonzero(valid)
        if not len(eligible):
            continue
        best = eligible[np.argmin(error[eligible])]
        box = boxes[best]
        competitors = eligible[eligible != best]
        if np.any(error[competitors] < error[best] * 1.3 + 5):
            break
        if not isolated(box, boxes):
            break
        velocity = 0.55 * velocity + 0.45 * (center(box) - center(last)) / step
        last_frame, last = frame, box
        selected.append((frame, box))
    return selected


def find_crossings(rows, polygon, segments, start, end):
    """Rank unambiguous detector tracks that actually move between both shoulders."""
    candidates = []
    for segment in segments:
        lower = max(start, segment["global_offset"])
        upper = min(end, segment["global_offset"] + segment["frames"])
        for frame in range(lower + 12, upper - 12):
            if frame not in rows:
                continue
            boxes = rows[frame]
            for box in boxes:
                width, height = box[2:] - box[:2]
                x, _ = foot(box)
                if not (
                    21 <= width <= 280
                    and 42 <= height <= 540
                    and abs(x - SEAM_X) <= min(22, 0.34 * width)
                    and cv2.pointPolygonTest(polygon, foot(box), True) >= -28
                    and isolated(box, boxes)
                ):
                    continue
                before = follow(frame, box, rows, -1, lower, upper)
                after = follow(frame, box, rows, 1, lower, upper)
                if (
                    not before
                    or not after
                    or before[0][0] < frame - 8
                    or after[0][0] > frame + 8
                ):
                    continue
                if before[-1][0] > frame - 6 or after[-1][0] < frame + 6:
                    continue
                trace = tuple(reversed(before)) + ((frame, box),) + tuple(after)
                xs = np.array([center(person)[0] for _, person in trace])
                signed_displacement = xs[-1] - xs[0]
                if (
                    min(xs) > SEAM_X - 13
                    or max(xs) < SEAM_X + 13
                    or (xs[0] - SEAM_X) * (xs[-1] - SEAM_X) >= 0
                ):
                    continue
                direction = np.sign(signed_displacement)
                if np.mean(direction * np.diff(xs) >= -3) < 0.72:
                    continue
                quality = (
                    min(abs(signed_displacement), 120) / 8
                    + min(height, 220) / 45
                    + min(len(trace), 25) / 6
                    - abs(x - SEAM_X) / 5
                )
                candidates.append(Crossing(frame, box, trace, segment, quality))
    return sorted(candidates, key=lambda crossing: (-crossing.quality, crossing.frame))


def background_control(frame, seam, box, rows, lower, upper):
    for offset in range(12, SEARCH_FRAMES + 1, 4):
        for g in (frame - offset, frame + offset):
            if not lower <= g < upper:
                continue
            people = rows[g]
            occludes = (
                (people[:, 0] < seam + 46)
                & (people[:, 2] > seam - 46)
                & (people[:, 1] < box[3] + 10)
                & (people[:, 3] > box[1] - 10)
            )
            if not np.any(occludes):
                return g, box
    return None


def outside_blend(box):
    return abs(center(box)[0] - SEAM_X) >= 120 and (
        box[2] <= SEAM_X - 82 or box[0] >= SEAM_X + 82
    )


def control_track(frame, person, rows, lower, upper):
    before = follow(frame, person, rows, -1, lower, upper)
    after = follow(frame, person, rows, 1, lower, upper)
    if (
        not before
        or before[0][0] != frame - 4
        or not outside_blend(before[0][1])
        or not after
        or after[0][0] != frame + 4
        or not outside_blend(after[0][1])
        or np.linalg.norm(center(before[0][1]) - center(after[0][1])) < 4
    ):
        return None
    return (before[0], (frame, person), after[0])


def off_seam_control(crossing, rows, lower, upper):
    selected = sorted(
        crossing.observations, key=lambda item: (abs(item[0] - crossing.frame), item[0])
    )
    desired_foot = crossing.box[3]
    desired_height = crossing.box[3] - crossing.box[1]
    matches = [(0.0, g, person) for g, person in selected if outside_blend(person)]
    for g, _ in selected[::4]:
        people = rows[g]
        for person in people:
            x, bottom = foot(person)
            height = person[3] - person[1]
            if (
                outside_blend(person)
                and abs(x - SEAM_X) <= 580
                and abs(bottom - desired_foot) <= 45
                and 0.72 * desired_height <= height <= 1.38 * desired_height
                and isolated(person, people)
            ):
                score = (
                    abs(bottom - desired_foot)
                    + abs(height - desired_height)
                    + abs(g - crossing.frame) / 2
                )
                matches.append((score, g, person))
    for _, g, person in sorted(matches, key=lambda item: item[:2]):
        track = control_track(g, person, rows, lower, upper)
        if track is None:
            continue
        control_x = float(center(person)[0])
        quiet = background_control(g, control_x, person, rows, lower, upper)
        if quiet is not None:
            return track, quiet, control_x
    return None


def select_crossings(candidates, rows, start, end, max_windows):
    """Spread measurements through the active range and cap source seeks."""
    chosen = []
    segments = set()
    tested = set()
    ranges = np.linspace(start, end, min(6, max_windows) + 1)
    groups = [
        [candidate for candidate in candidates if a <= candidate.frame < b]
        for a, b in zip(ranges[:-1], ranges[1:], strict=True)
    ]
    for group, limit in [(group, 1) for group in groups] + [(candidates, max_windows)]:
        count = 0
        for review in group:
            if len(chosen) >= max_windows or count >= limit:
                break
            if review.frame in tested:
                continue
            tested.add(review.frame)
            segment_name = review.segment["seg"]
            if (
                segment_name not in segments
                and len(segments) >= MAX_SEGMENTS
                or any(abs(review.frame - prior.frame) < 78 for prior, _, _ in chosen)
            ):
                continue
            lower = max(start, review.segment["global_offset"])
            upper = min(end, review.segment["global_offset"] + review.segment["frames"])
            background = background_control(
                review.frame, SEAM_X, review.box, rows, lower, upper
            )
            off_seam = off_seam_control(review, rows, lower, upper)
            if background is None or off_seam is None:
                continue
            segments.add(segment_name)
            chosen.append((review, background, off_seam))
            count += 1
    return sorted(chosen, key=lambda item: item[0].frame)


def samples_for(crossings, start):
    samples = []
    # Reserve every third crossing as in the original native preflight. This
    # spreads validation across match phases before looking at any matches.
    for ordinal, (review, background, off_seam) in enumerate(crossings):
        window_id = f"crossing-{review.frame}"
        role = "check" if ordinal % 3 == 2 else "fit"
        fps = float(review.segment["fps"])
        track, off_background, off_x = off_seam
        frames = sampled_boxes(
            "seam", review.frame, SEAM_X, review.observations, SAMPLE_OFFSETS
        )
        frames += sampled_boxes(
            "off_seam", track[1][0], off_x, track, (-4, -2, 0, 2, 4)
        )
        frames += [
            ("background", background[0], SEAM_X, background[1]),
            ("background", off_background[0], off_x, off_background[1]),
        ]
        for i, (kind, g, seam, box) in enumerate(frames):
            x0 = max(0, int(seam) - 114)
            x1 = min(NATIVE_SIZE[0], int(seam) + 115)
            y0 = max(0, int(box[1]) - 24)
            y1 = min(NATIVE_SIZE[1], int(box[3]) + 24)
            samples.append(
                {
                    "id": f"{window_id}-{kind}-{g}-{i}",
                    "window_id": window_id
                    if kind == "seam"
                    else f"{window_id}-{kind}-{int(seam)}",
                    "frame": int(g),
                    "time_s": (g - start) / fps,
                    "kind": kind,
                    "role": role if kind == "seam" else None,
                    "control_of": None if kind == "seam" else window_id,
                    "seam_x": seam,
                    "origin_xy": [x0, y0],
                    "bounds": [x0, y0, x1, y1],
                    "foreground_box": box.tolist(),
                }
            )
    return samples


def sampled_boxes(kind, frame, seam, trace, offsets):
    numbers = np.asarray([g for g, _ in trace])
    boxes = np.asarray([box for _, box in trace])
    return [
        (
            kind,
            frame + offset,
            seam,
            np.asarray([np.interp(frame + offset, numbers, axis) for axis in boxes.T]),
        )
        for offset in offsets
    ]


def extract_samples(source, segments, samples, video_rotation):
    by_frame = {}
    for sample in samples:
        by_frame.setdefault(sample["frame"], []).append(sample)
    for segment in segments:
        selected = any(
            segment["global_offset"] <= g < segment["global_offset"] + segment["frames"]
            for g in by_frame
        )
        if selected and not (source / f"{segment['seg']}.mp4").is_file():
            raise ValueError(f"Missing staged original {segment['seg']}.mp4")
    result = {}
    for g, image in iter_frames_from_segments(
        source,
        segments,
        by_frame,
        video_rotation,
        hwaccel=False,
        cluster_gap=24,
    ):
        if (
            image.shape != (NATIVE_SIZE[1], NATIVE_SIZE[0], 3)
            or image.dtype != np.uint8
        ):
            raise ValueError(
                "Decoded panorama does not match the native source manifest"
            )
        for sample in by_frame[g]:
            x0, y0, x1, y1 = sample["bounds"]
            result[sample["id"]] = image[y0:y1, x0:x1].copy()
    absent = [sample["frame"] for sample in samples if sample["id"] not in result]
    if absent:
        raise ValueError(
            f"Missing exact native stitch samples at frames {sorted(set(absent))}"
        )
    return result


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".partial")
    pending.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    pending.replace(path)


def main():
    from training.cli.clip_stitch_fit import fit_profile  # noqa: PLC0415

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
    parser.add_argument("--report", type=Path, help="Optional native sample ledger")
    args = parser.parse_args()
    if args.report is not None and args.report.resolve() == args.output.resolve():
        parser.error("--report and --output must refer to separate files")
    cv2.setNumThreads(2)
    began = time.monotonic()
    game, game_hash, rows_hash, segments, polygon, rows = read_inputs(
        args.game_json, args.rows, args.start, args.end
    )
    candidates = find_crossings(rows, polygon, segments, args.start, args.end)
    selected = select_crossings(
        candidates, rows, args.start, args.end, args.max_windows
    )
    samples = samples_for(selected, args.start)
    print(
        f"Stitch preflight: {len(candidates)} candidates, {len(selected)} controlled windows, {len(samples)} samples",
        flush=True,
    )
    images = extract_samples(
        args.segments_dir, segments, samples, game["video_rotation"]
    )
    ledger = {
        "game_sha256": game_hash,
        "rows_sha256": rows_hash,
        "active_range": [args.start, args.end],
        "candidates": len(candidates),
        "selected_centers": [review.frame for review, _, _ in selected],
        "samples": [
            {**sample, "native_bgr_sha256": digest(images[sample["id"]].tobytes())}
            for sample in samples
        ],
    }
    evidence = {
        "sha256": digest(json.dumps(ledger, sort_keys=True).encode("utf-8")),
        "detector_rows_sha256": rows_hash,
        "active_range": ledger["active_range"],
        "windows_selected": len(selected),
        "native_samples": len(samples),
        "sample_collection_seconds": round(time.monotonic() - began, 3),
    }
    profile = fit_profile(
        game,
        game_hash,
        samples,
        images,
        start=args.start,
        end=args.end,
        seam_x=SEAM_X,
        evidence=evidence,
    )
    profile["evidence"]["preflight_seconds"] = round(time.monotonic() - began, 3)
    write_json(args.output, profile)
    if args.report:
        write_json(args.report, ledger)
    print(
        f"Stitch preflight {profile['decision']}: {len(profile['windows'])} supported windows",
        flush=True,
    )


if __name__ == "__main__":
    main()
