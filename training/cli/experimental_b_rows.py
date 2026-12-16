"""Collect segment-indexed experimental B and person rows with the shared detectors."""

import argparse
import json
import platform
import time
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import numpy as np

from training.cli.b_person_rows import _session, _sha256, encode_candidates
from training.data_prep.segment_decode import iter_frames_from_segments
from video_grouper.inference.ball_detector import DetectorConfig, DetectorFrame
from video_grouper.inference.detr_detector import DetrBoxDetector
from video_grouper.inference.person_tiles import (
    PERSON_TILE,
    TiledPersonDetector,
    merge_person_tiles,
    tile_boxes,
)
from video_grouper.inference.phase_detector import _count_in, persons


def _requested_frames(args, parser):
    if args.stride <= 0:
        parser.error("--stride must be positive")
    if args.frames is not None:
        if args.start is not None or args.end is not None:
            parser.error("give --frames or --start and --end")
        raw = args.frames.read_bytes()
        frames = json.loads(raw)
        if (
            not isinstance(frames, list)
            or not frames
            or any(type(frame) is not int or frame < 0 for frame in frames)
        ):
            parser.error(
                "--frames must contain a nonempty list of global frame indices"
            )
        return sorted(set(frames)), sha256(raw).hexdigest()
    if args.start is None or args.end is None:
        parser.error("give --frames or --start and --end")
    if not 0 <= args.start < args.end or args.start % args.stride:
        parser.error("--start must be on the stride grid and before --end")
    return list(range(args.start, args.end, args.stride)), None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("game-json", "segments-dir", "b-model", "person-model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("b-sha256", "person-sha256", "revision"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--frames", type=Path, help="JSON list of global frame indices")
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--person-tiles", action="store_true")
    parser.add_argument("--provider", default="CUDAExecutionProvider")
    args = parser.parse_args()
    wanted, frame_digest = _requested_frames(args, parser)
    for path, expected in (
        (args.b_model, args.b_sha256),
        (args.person_model, args.person_sha256),
    ):
        if _sha256(path) != expected.lower():
            raise ValueError(f"{path} digest differs from {expected}")

    started = time.monotonic()
    run = {
        "code": {"commit": args.revision, "dirty": None, "source": "supplied"},
        "machine": platform.node(),
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if frame_digest is not None:
        run["frames_file_sha256"] = frame_digest
    raw_game = args.game_json.read_bytes()
    game = json.loads(raw_game)
    rotation = int(game.get("video_rotation") or 0)
    polygon = np.asarray(game["field_polygon"], dtype=np.float32).reshape(-1, 2)
    ball_session = _session(args.b_model, args.provider)
    person_session = _session(args.person_model, args.provider)
    detector = tiler = None
    width = height = 0
    frames, balls, players, counts = [], [], [], []
    timing = {"decode": 0.0, "ball": 0.0, "person": 0.0, "person_tiles": 0.0}
    tile_added = 0
    previous = time.monotonic()
    for frame, image in iter_frames_from_segments(
        args.segments_dir, game["segments"], wanted, rotation, hwaccel=False
    ):
        timing["decode"] += time.monotonic() - previous
        if detector is None:
            height, width = image.shape[:2]
            # The decoder has already selected exactly the wanted frames. A
            # listed frame can be off the usual grid and must still run B.
            detector = DetrBoxDetector(
                ball_session, DetectorConfig(polygon, width, height, stride=1)
            )
            if args.person_tiles:
                tiler = TiledPersonDetector(person_session, polygon, width, height)
        if image.shape[:2] != (height, width):
            raise ValueError(f"Frame {frame} geometry does not match {(width, height)}")

        stage = time.monotonic()
        rows = detector.detect(DetectorFrame(image, frame, 0.0))
        timing["ball"] += time.monotonic() - stage
        stage = time.monotonic()
        boxes = persons(image, person_session)
        timing["person"] += time.monotonic() - stage
        if tiler is not None:
            stage = time.monotonic()
            # The shared tiled detector's passes are timed separately here to
            # preserve the acquisition receipt and the count of additional boxes.
            merged = merge_person_tiles(
                boxes, tile_boxes(image, tiler.session, tiler.origins, PERSON_TILE)
            )
            tile_added += len(merged) - len(boxes)
            boxes = merged
            timing["person_tiles"] += time.monotonic() - stage

        frames.append(frame)
        balls.append(encode_candidates(rows, polygon, width, height).tolist())
        players.append(
            (np.asarray(boxes).reshape(-1, 4) / [width, height, width, height]).tolist()
        )
        counts.append(_count_in(boxes, polygon))
        if len(frames) % 100 == 0:
            print(
                json.dumps(
                    {"frame": frame, "done": len(frames), "of": len(wanted), **timing}
                ),
                flush=True,
            )
        previous = time.monotonic()

    if frames != wanted:
        missing = sorted(set(wanted) - set(frames))
        if missing:
            raise RuntimeError(
                f"{len(missing)} wanted frames did not decode, first {missing[0]}"
            )
        raise RuntimeError("Decoded frames did not follow the requested frame order")
    assert detector is not None

    receipt = {
        "schema": "b_person_rows/1",
        "game": game["game_id"],
        "game_json_sha256": sha256(raw_game).hexdigest(),
        "video_rotation": rotation,
        "start": args.start,
        "end": args.end,
        "stride": args.stride if args.frames is None else None,
        "run": run,
        "person_tiles": None
        if tiler is None
        else {"tiles": len(tiler.origins), "boxes_added": tile_added},
        "width": width,
        "height": height,
        "polygon_px": polygon.tolist(),
        "b_sha256": args.b_sha256.lower(),
        "person_sha256": args.person_sha256.lower(),
        "providers": ball_session.get_providers(),
        "tiles_per_frame": len(detector.origins),
        "timing": timing
        | {"frames": len(frames), "seconds": time.monotonic() - started},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".partial")
    with partial.open("w", encoding="utf-8") as output:
        json.dump(
            receipt
            | {
                "frames": frames,
                "balls": balls,
                "player_boxes": players,
                "players_in_field": counts,
            },
            output,
            allow_nan=False,
        )
    partial.replace(args.output)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
