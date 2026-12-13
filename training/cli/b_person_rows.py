"""Detector-B ball rows and person boxes over a range of global frames, read from a game's segments.

One run covers global frames ``[start, end)`` at a stride (default 4) on the global grid, so
``start`` must be a multiple of the stride. It writes one JSON with, per detected frame:

- ``balls``: B's candidates as the framer stores them, normalised ``[x, y, score, size, outside]``
  rows, best 12 first, zero-padded to 12;
- ``player_boxes``: person boxes, normalised ``[x1, y1, x2, y2]``;
- ``players_in_field``: how many people stand inside the field outline.

Each detected frame is handled on its own (the detector keeps no history), so ranges can be run in
any order, on any machine, and joined. Every wanted frame must decode, or the run fails.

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
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--provider", default="CUDAExecutionProvider")
    p.add_argument(
        "--active-tiling",
        action="store_true",
        help="EXP-SPEED-01: run B only on far-band active player tiles (4/5 updates) + full far-band sweep (1/5 updates)",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.start % args.stride or args.end <= args.start:
        raise SystemExit("start must be on the stride grid and before end")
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
    wanted = list(range(args.start, args.end, args.stride))

    detector = None
    width = height = 0
    frames, balls, players, counts = [], [], [], []
    totals = {"decode": 0.0, "ball": 0.0, "person": 0.0}
    tiles_total = 0
    poly_cv = polygon.reshape(-1, 1, 2)
    t = time.monotonic()
    for g, bgr in iter_frames_from_segments(
        args.segments_dir, game["segments"], wanted, vrot, hwaccel=False
    ):
        totals["decode"] += time.monotonic() - t
        if detector is None:
            height, width = bgr.shape[:2]
            detector = DetrBoxDetector(
                ball_session, DetectorConfig(polygon, width, height, stride=args.stride)
            )
        if bgr.shape[:2] != (height, width):
            raise SystemExit(
                f"frame {g} is {bgr.shape[:2]}, expected {(height, width)}"
            )
        if args.active_tiling:
            t = time.monotonic()
            boxes = persons(bgr, person_session)
            totals["person"] += time.monotonic() - t
            margin_px = -0.037 * height
            in_xs = [
                (float(b[0]) + float(b[2])) * 0.5
                for b in boxes
                if cv2.pointPolygonTest(
                    poly_cv, ((float(b[0]) + float(b[2])) * 0.5, float(b[3])), True
                )
                > margin_px
            ]
            t = time.monotonic()
            rows, n_tiles = detector.detect_active(
                DetectorFrame(bgr, g, 0.0),
                np.asarray(in_xs, dtype=np.float64),
                full_sweep=(len(frames) % 5 == 0),
            )
            totals["ball"] += time.monotonic() - t
            tiles_total += n_tiles
        else:
            t = time.monotonic()
            rows = detector.detect(DetectorFrame(bgr, g, 0.0))
            totals["ball"] += time.monotonic() - t
            tiles_total += len(detector.origins)
            t = time.monotonic()
            boxes = persons(bgr, person_session)
            totals["person"] += time.monotonic() - t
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
        "stride": args.stride,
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
