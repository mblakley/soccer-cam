"""Run the near-band ball detector over a clip's detected frames.

The detector is YOLOX-Tiny with one class, trained on the near band of the panorama: source
rows 832 to 2048, every column, resized to 3840 x 608 (half scale) with ``INTER_AREA``,
BGR, unnormalised, as its training canvases were cut. Each frame's rows are the collector
the detector was scored with: score (objectness x class) at least 0.05, the 60 best, those
whose centre maps inside the source image, the first 12. Rows are written in source pixels:
``[x, y, score, w, h]``, the box centre and the box width and height (the canvas box scaled back
by 2; ``row_format`` in the output says so). Files written before 2026-12-10 hold ``[x, y, score]``.

Output JSON: ``{"rows": {global_frame: [[x, y, score, w, h], ...]}, "checkpoint_sha256", ...,
"timing": {...}, "run": {...}}``. Every wanted frame must decode, or the run fails.
``--frames FRAMES.json`` reads a json list of global frames instead of ``--start``/``--end``.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

BAND_ROWS = (832, 2048)
CANVAS = (3840, 608)
NATIVE = (7680, 2160)
SCALE = (
    0.5  # canvas px per source px, on both axes (7680 -> 3840, 1216 band rows -> 608)
)
ROW_FORMAT = ["x", "y", "score", "w", "h"]  # source px
FLOOR = 0.05
TOP = 60
KEEP = 12


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def band_canvas(image: np.ndarray) -> np.ndarray:
    import cv2  # noqa: PLC0415

    if image.shape[:2] != (NATIVE[1], NATIVE[0]):
        raise ValueError(f"Unexpected frame size {image.shape}")
    return cv2.resize(
        image[BAND_ROWS[0] : BAND_ROWS[1]], CANVAS, interpolation=cv2.INTER_AREA
    )


def collect(raw: np.ndarray) -> list[list[float]]:
    """Decoded YOLOX rows ``(cx, cy, w, h, obj, cls)`` on the canvas -> source-px
    ``[x, y, score, w, h]`` rows."""
    if raw.ndim != 2 or raw.shape[1] != 6 or not np.isfinite(raw).all():
        raise ValueError("Nonfinite or malformed prediction")
    scores = raw[:, 4] * raw[:, 5]
    native = np.c_[raw[:, 0] / SCALE, raw[:, 1] / SCALE + BAND_ROWS[0]]
    size = raw[:, 2:4] / SCALE
    inside = np.all((native >= 0) & (native < NATIVE), axis=1)
    passing = np.flatnonzero(scores >= FLOOR)
    best = passing[np.argsort(-scores[passing], kind="stable")][:TOP]
    kept = best[inside[best]][:KEEP]
    return [
        [
            float(native[i, 0]),
            float(native[i, 1]),
            float(scores[i]),
            float(size[i, 0]),
            float(size[i, 1]),
        ]
        for i in kept
    ]


def load_model(checkpoint: Path, device: str):
    import torch  # noqa: PLC0415
    from yolox.exp import get_exp  # noqa: PLC0415

    exp = get_exp(None, "yolox-tiny")
    exp.num_classes = 1
    model = exp.get_model()
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    result = model.load_state_dict(ck["model"], strict=False)
    if result.missing_keys or any(
        not k.startswith("head.bcewithlog_loss") for k in result.unexpected_keys
    ):
        raise SystemExit(f"weights do not match YOLOX-Tiny/1: {result}")
    model.eval().to(device)
    return model, {"epoch": ck.get("epoch"), "arm": ck.get("arm")}


def main():
    import torch  # noqa: PLC0415

    from training.data_prep.segment_decode import (
        iter_frames_from_segments,  # noqa: PLC0415
    )

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--game-json", type=Path, required=True)
    p.add_argument("--segments-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--start", type=int, help="first global frame (detected)")
    p.add_argument("--end", type=int, help="end global frame (exclusive)")
    p.add_argument("--frames", type=Path, help="json list of global frames")
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    if sha256(args.checkpoint) != args.checkpoint_sha256.lower():
        raise SystemExit("checkpoint digest differs")
    game = json.loads(args.game_json.read_bytes())
    vrot = int(game.get("video_rotation") or 0)
    from training.cli.row_jobs import run_record, wanted_frames  # noqa: PLC0415

    wanted = wanted_frames(args.frames, args.start, args.end, args.stride)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.monotonic()
    model, meta = load_model(args.checkpoint, device)
    rows: dict[str, list] = {}
    decode_s = infer_s = 0.0
    t = time.monotonic()
    with torch.inference_mode():
        for g, image in iter_frames_from_segments(
            args.segments_dir, game["segments"], wanted, vrot, hwaccel=False
        ):
            decode_s += time.monotonic() - t
            t = time.monotonic()
            canvas = band_canvas(image)
            x = torch.from_numpy(
                np.ascontiguousarray(canvas.transpose(2, 0, 1))[None].astype(np.float32)
            ).to(device)
            raw = model(x)[0].float().cpu().numpy()
            rows[str(g)] = collect(raw)
            infer_s += time.monotonic() - t
            t = time.monotonic()
    missing = [g for g in wanted if str(g) not in rows]
    if missing:
        raise SystemExit(
            f"{len(missing)} wanted frames did not decode, first {missing[0]}"
        )
    out = {
        "game": game["game_id"],
        "video_rotation": vrot,
        "start": args.start,
        "end": args.end,
        "stride": None if args.frames else args.stride,  # listed frames carry no stride
        "run": run_record(args.frames),
        "checkpoint_sha256": args.checkpoint_sha256.lower(),
        "checkpoint_meta": meta,
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "canvas": {
            "band_rows": BAND_ROWS,
            "size": CANVAS,
            "interpolation": "INTER_AREA",
            "color": "bgr24",
        },
        "collector": {"floor": FLOOR, "top": TOP, "keep": KEEP},
        "row_format": ROW_FORMAT,
        "timing": {
            "frames": len(rows),
            "seconds": time.monotonic() - started,
            "decode_seconds": decode_s,
            "canvas_and_inference_seconds": infer_s,
        },
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".partial")
    tmp.write_text(json.dumps(out), encoding="utf-8")
    tmp.replace(args.output)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
