"""Collect segment-indexed experimental Near rows with the shared PR detector."""

import argparse
import json
import logging
import time
from dataclasses import asdict
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np

from training.data_prep.segment_decode import iter_frames_from_segments
from video_grouper.inference.ball_detector import create_session
from video_grouper.inference.near_detector import FLOOR, KEEP, TOP, NearBallDetector
from video_grouper.utils.atomic_json import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("game-json", "segments-dir", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("model-sha256", "checkpoint-sha256"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("start", "end"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--stride", type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.start < args.end or args.stride <= 0:
        parser.error("expected a positive stride and 0 <= start < end")
    with args.model.open("rb") as asset:
        digest = file_digest(asset, "sha256").hexdigest()
    if digest != args.model_sha256:
        raise ValueError("The ONNX export does not match the benchmark model pin")

    game_raw = args.game_json.read_bytes()
    game = json.loads(game_raw)
    width, height = (game["segments"][0][key] for key in ("w", "h"))
    polygon = np.asarray(game["field_polygon"], dtype=np.float32)
    rotation = int(game.get("video_rotation") or 0)
    session = create_session(args.model, use_gpu=True)
    providers = session.get_providers()
    if providers[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"Expected CUDA inference, got {providers}")
    detector = NearBallDetector(session, (width, height), polygon)
    if detector.checkpoint_sha256 != args.checkpoint_sha256:
        raise ValueError("The export was built from a different Near checkpoint")

    started = time.monotonic()
    frames = list(range(args.start, args.end, args.stride))
    rows = {}
    for index, image in iter_frames_from_segments(
        args.segments_dir, game["segments"], frames, rotation, hwaccel=False
    ):
        rows[str(index)] = detector.detect(image)
        if len(rows) % 250 == 0:
            logging.info(
                "Near %d/%d sampled frames in %.1fs",
                len(rows),
                len(frames),
                time.monotonic() - started,
            )
    if list(rows) != [str(index) for index in frames]:
        raise RuntimeError("Near inference did not cover the original detection grid")
    write_json(
        str(args.output),
        {
            "game": game["game_id"],
            "game_json_sha256": sha256(game_raw).hexdigest(),
            "video_rotation": rotation,
            "start": args.start,
            "end": args.end,
            "stride": args.stride,
            "checkpoint_sha256": detector.checkpoint_sha256,
            "model_sha256": digest,
            "device": "cuda",
            "providers": providers,
            "canvas": {
                **asdict(detector.canvas),
                "size": detector.canvas.size,
                "mode": "field_v1",
            },
            "collector": {"floor": FLOOR, "top": TOP, "keep": KEEP},
            "timing": {"frames": len(rows), "seconds": time.monotonic() - started},
            "rows": rows,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
