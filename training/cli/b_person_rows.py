"""Detector-B ball rows and person boxes over a range of global frames, read from a game's segments.

One run covers global frames ``[start, end)`` at a stride (default 4) on the global grid, so
``start`` must be a multiple of the stride. It writes one JSON with, per detected frame:

- ``balls``: B's candidates as the framer stores them, normalised ``[x, y, score, size, outside]``
  rows, best 12 first, zero-padded to 12;
- ``player_boxes``: person boxes, normalised ``[x1, y1, x2, y2]``;
- ``players_in_field``: how many people stand inside the field outline (counting the tile boxes
  too with ``--person-tiles``).

Each detected frame is handled on its own (the detector keeps no history), so ranges can be run in
any order, on any machine, and joined. Every wanted frame must decode, or the run fails.

``--frames FRAMES.json`` reads a json list of global frames instead of a range (any frames, not
only the stride grid). ``--person-tiles`` adds the far-band person boxes of
``far_person_rows`` (four 2560-px tiles, merged into the full-frame boxes at IoU 0.5). The
output records the code commit, the machine and the UTC time of the run (``run``).

    python -m training.cli.b_person_rows --game-json <game.json> --segments-dir <dir> \
        --b-model B.onnx --b-sha256 <hex> --person-model person.onnx --person-sha256 <hex> \
        --start 0 --end 2960 --output rows.json
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from training.cli.row_jobs import run_record, wanted_frames
from training.data_prep.segment_decode import iter_frames_from_segments
from video_grouper.inference.ball_detector import (
    DetectorConfig,
    DetectorFrame,
    create_session,
)
from video_grouper.inference.detr_detector import DetrBoxDetector
from video_grouper.inference.phase_detector import _count_in, persons

MAX_BALLS = 12  # candidates kept per detected frame, as the framer's stored rows


def encode_candidates(rows, polygon, width, height) -> np.ndarray:
    """Best ``MAX_BALLS`` rows as normalised ``[x, y, score, size, outside]``, zero-padded."""
    ordered = sorted(rows, key=lambda row: -row[2])[:MAX_BALLS]
    out = np.zeros((MAX_BALLS, 5), dtype=np.float32)
    for i, (x, y, score, size) in enumerate(ordered):
        outside = cv2.pointPolygonTest(polygon, (x, y), False) < 0
        out[i] = (x / width, y / height, score, size / height, outside)
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _session(path: Path, provider: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = create_session(
        path, use_gpu=provider != "CPUExecutionProvider", sess_options=opts
    )
    if session.get_providers()[0] != provider:
        raise SystemExit(
            f"{path.name} did not open on {provider}: {session.get_providers()}"
        )
    return session


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--game-json", type=Path, required=True)
    p.add_argument("--segments-dir", type=Path, required=True)
    p.add_argument("--b-model", type=Path, required=True)
    p.add_argument("--b-sha256", required=True)
    p.add_argument("--person-model", type=Path, required=True)
    p.add_argument("--person-sha256", required=True)
    p.add_argument("--start", type=int)
    p.add_argument("--end", type=int)
    p.add_argument("--frames", type=Path, help="json list of global frames")
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--person-tiles", action="store_true")
    p.add_argument("--provider", default="CUDAExecutionProvider")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    wanted = wanted_frames(args.frames, args.start, args.end, args.stride)
    for path, want in (
        (args.b_model, args.b_sha256),
        (args.person_model, args.person_sha256),
    ):
        if _sha256(path) != want.lower():
            raise SystemExit(f"{path} digest differs from {want}")

    started = time.monotonic()
    game_bytes = args.game_json.read_bytes()
    game = json.loads(game_bytes)
    vrot = int(game.get("video_rotation") or 0)
    polygon = np.asarray(game["field_polygon"], np.float32).reshape(-1, 2)
    ball_session = _session(args.b_model, args.provider)
    person_session = _session(args.person_model, args.provider)
    detector = tiler = None
    width = height = 0
    frames, balls, players, counts = [], [], [], []
    totals = {"decode": 0.0, "ball": 0.0, "person": 0.0, "person_tiles": 0.0}
    tile_added = 0
    t = time.monotonic()
    for g, bgr in iter_frames_from_segments(
        args.segments_dir, game["segments"], wanted, vrot, hwaccel=False
    ):
        totals["decode"] += time.monotonic() - t
        if detector is None:
            height, width = bgr.shape[:2]
            # the detector skips frames off its stride; a listed frame may be any frame
            detector = DetrBoxDetector(
                ball_session,
                DetectorConfig(
                    polygon, width, height, stride=1 if args.frames else args.stride
                ),
            )
            if args.person_tiles:
                from training.cli.far_person_rows import Tiler  # noqa: PLC0415

                tiler = Tiler(person_session, polygon, width, height)
        if bgr.shape[:2] != (height, width):
            raise SystemExit(
                f"frame {g} is {bgr.shape[:2]}, expected {(height, width)}"
            )
        t = time.monotonic()
        rows = detector.detect(DetectorFrame(bgr, g, 0.0))
        totals["ball"] += time.monotonic() - t
        t = time.monotonic()
        boxes = persons(bgr, person_session)
        totals["person"] += time.monotonic() - t
        if tiler is not None:
            from training.cli.far_person_rows import merge  # noqa: PLC0415

            t = time.monotonic()
            full = np.asarray(boxes).reshape(-1, 4).tolist()
            merged = merge(full, tiler(g, bgr))
            tile_added += len(merged) - len(full)
            boxes = merged
            totals["person_tiles"] += time.monotonic() - t
        frames.append(g)
        balls.append(encode_candidates(rows, polygon, width, height).tolist())
        players.append(
            (np.asarray(boxes).reshape(-1, 4) / [width, height, width, height]).tolist()
        )
        counts.append(_count_in(boxes, polygon))
        if len(frames) % 100 == 0:
            print(
                json.dumps(
                    {"frame": g, "done": len(frames), "of": len(wanted), **totals}
                ),
                flush=True,
            )
        t = time.monotonic()
    missing = sorted(set(wanted) - set(frames))
    if missing:
        raise SystemExit(
            f"{len(missing)} wanted frames did not decode, first {missing[0]}"
        )
    if frames != wanted:
        raise SystemExit("frames came back out of order")

    out = {
        "schema": "b_person_rows/1",
        "game": game["game_id"],
        "game_json_sha256": hashlib.sha256(game_bytes).hexdigest(),
        "video_rotation": vrot,
        "start": args.start,
        "end": args.end,
        "stride": None if args.frames else args.stride,  # listed frames carry no stride
        "run": run_record(args.frames),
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
        "timing": {
            "frames": len(frames),
            "seconds": time.monotonic() - started,
            **totals,
        },
        "frames": frames,
        "balls": balls,
        "player_boxes": players,
        "players_in_field": counts,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".partial")
    tmp.write_text(json.dumps(out), encoding="utf-8")
    tmp.replace(args.output)
    print(
        json.dumps(
            {
                k: v
                for k, v in out.items()
                if k not in ("frames", "balls", "player_boxes", "players_in_field")
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
