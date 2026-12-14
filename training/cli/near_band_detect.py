"""Run the near-band ball detector over a clip's detected frames.

The YOLOX-Tiny checkpoint was trained on half-scale crops of a 7680 x 2160 panorama.
By default, use the game's field outline on the display-oriented source to choose the
vertical band, preserve aspect ratio, and map candidates back to source pixels.
``--canvas-mode legacy`` reproduces the original checkpoint evaluation canvas.

Output JSON: ``{"rows": {global_frame: [[x, y, score], ...]}, "checkpoint_sha256", ...,
"timing": {...}}``. Every wanted frame must decode, or the run fails.
"""

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from math import ceil, floor, sqrt
from pathlib import Path

import numpy as np

BAND_ROWS = (832, 2048)
CANVAS = (3840, 608)
NATIVE = (7680, 2160)
FLOOR = 0.05
TOP = 60
KEEP = 12
MODEL_STRIDE = 32
FIELD_MARGIN = 0.15
ROUTING_DIAMETER_PX = 7.0  # 14 source px at the checkpoint's original half scale


@dataclass(frozen=True)
class NearCanvas:
    """Aspect-preserving crop, resize and right/bottom padding for one fixed view."""

    source_size: tuple[int, int]
    band_rows: tuple[int, int]
    content_size: tuple[int, int]

    def __post_init__(self) -> None:
        width, height = self.source_size
        top, bottom = self.band_rows
        resized_w, resized_h = self.content_size
        if not (
            0 <= top < bottom <= height
            and 0 < resized_w <= width
            and 0 < resized_h <= bottom - top
        ):
            raise ValueError("Invalid near detector canvas")
        if (
            resized_w > CANVAS[0]
            or abs(resized_h - (bottom - top) * resized_w / width) > 1
        ):
            raise ValueError("Near detector canvas must preserve source aspect ratio")

    @property
    def size(self) -> tuple[int, int]:
        w, h = self.content_size
        return (
            (w + MODEL_STRIDE - 1) // MODEL_STRIDE * MODEL_STRIDE,
            (h + MODEL_STRIDE - 1) // MODEL_STRIDE * MODEL_STRIDE,
        )

    @property
    def scale(self) -> tuple[float, float]:
        top, bottom = self.band_rows
        return self.content_size[0] / self.source_size[0], self.content_size[1] / (
            bottom - top
        )

    @property
    def routing_diameter(self) -> float:
        """Preferred Near ball diameter, converted from model input to source pixels."""
        sx, sy = self.scale
        return ROUTING_DIAMETER_PX / sqrt(sx * sy)

    @classmethod
    def for_game(cls, source_size: tuple[int, int], field_polygon) -> "NearCanvas":
        """Use the game record's field outline in display-oriented source pixels."""
        width, height = source_size
        top, bottom = 0, height
        polygon = np.asarray(field_polygon, dtype=float)
        if (
            polygon.shape == (10, 2)
            and np.all(np.isfinite(polygon))
            and np.all((polygon >= 0) & (polygon <= source_size))
            and np.ptp(polygon[:, 1]) > 0
        ):
            lo, hi = np.min(polygon[:, 1]), np.max(polygon[:, 1])
            margin = FIELD_MARGIN * (hi - lo)
            top = max(0, floor(lo - margin))
            bottom = min(height, ceil(hi + margin))
        resized_w = min(width, CANVAS[0])
        resized_h = max(1, round((bottom - top) * resized_w / width))
        return cls(source_size, (top, bottom), (resized_w, resized_h))

    @classmethod
    def from_artifact(
        cls, artifact: dict, source_size: tuple[int, int]
    ) -> "NearCanvas | None":
        canvas = artifact.get("canvas", {})
        if canvas.get("mode", "legacy") == "legacy":
            return None
        if canvas["mode"] != "field_v1" or tuple(canvas["source_size"]) != source_size:
            raise ValueError(
                "Near detection canvas does not match the observation source"
            )
        return cls(
            source_size, tuple(canvas["band_rows"]), tuple(canvas["content_size"])
        )


LEGACY_CANVAS = NearCanvas(NATIVE, BAND_ROWS, CANVAS)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def band_canvas(image: np.ndarray, canvas: NearCanvas = LEGACY_CANVAS) -> np.ndarray:
    import cv2  # noqa: PLC0415

    if image.shape[:2] != canvas.source_size[::-1]:
        raise ValueError(f"Unexpected frame size {image.shape}")
    top, bottom = canvas.band_rows
    cropped = image[top:bottom]
    if cropped.shape[:2] != canvas.content_size[::-1]:
        cropped = cv2.resize(cropped, canvas.content_size, interpolation=cv2.INTER_AREA)
    w, h = canvas.size
    if (w, h) == canvas.content_size:
        return cropped
    return cv2.copyMakeBorder(
        cropped,
        0,
        h - cropped.shape[0],
        0,
        w - cropped.shape[1],
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )


def collect(raw: np.ndarray, canvas: NearCanvas = LEGACY_CANVAS) -> list[list[float]]:
    """Decoded YOLOX rows ``(cx, cy, w, h, obj, cls)`` on the canvas -> source-px rows."""
    if raw.ndim != 2 or raw.shape[1] != 6 or not np.isfinite(raw).all():
        raise ValueError("Nonfinite or malformed prediction")
    scores = raw[:, 4] * raw[:, 5]
    if canvas is LEGACY_CANVAS:
        # Preserve the original collector's edge behaviour for archived runs.
        native = np.c_[raw[:, 0] / 0.5, raw[:, 1] / 0.5 + BAND_ROWS[0]]
        inside = np.all((native >= 0) & (native < NATIVE), axis=1)
    else:
        xy = raw[:, :2]
        inside = np.all((xy >= 0) & (xy < canvas.content_size), axis=1)
        native = xy / canvas.scale + [0, canvas.band_rows[0]]
    passing = np.flatnonzero(scores >= FLOOR)
    best = passing[np.argsort(-scores[passing], kind="stable")][:TOP]
    kept = best[inside[best]][:KEEP]
    return [[float(native[i, 0]), float(native[i, 1]), float(scores[i])] for i in kept]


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
    p.add_argument(
        "--start", type=int, required=True, help="first global frame (detected)"
    )
    p.add_argument(
        "--end", type=int, required=True, help="end global frame (exclusive)"
    )
    p.add_argument("--stride", type=int, default=4)
    p.add_argument(
        "--canvas-mode", choices=("calibrated", "legacy"), default="calibrated"
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    if sha256(args.checkpoint) != args.checkpoint_sha256.lower():
        raise SystemExit("checkpoint digest differs")
    if args.stride <= 0 or args.start < 0 or args.end <= args.start:
        p.error("expected positive stride and 0 <= start < end")
    game_bytes = args.game_json.read_bytes()
    game = json.loads(game_bytes)
    vrot = int(game.get("video_rotation") or 0)
    wanted = list(range(args.start, args.end, args.stride))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.monotonic()
    model, meta = load_model(args.checkpoint, device)
    rows: dict[str, list] = {}
    calibration = LEGACY_CANVAS if args.canvas_mode == "legacy" else None
    decode_s = infer_s = 0.0
    t = time.monotonic()
    with torch.inference_mode():
        for g, image in iter_frames_from_segments(
            args.segments_dir, game["segments"], wanted, vrot, hwaccel=False
        ):
            decode_s += time.monotonic() - t
            t = time.monotonic()
            if calibration is None:
                calibration = NearCanvas.for_game(
                    image.shape[1::-1], game.get("field_polygon")
                )
            canvas = band_canvas(image, calibration)
            x = torch.from_numpy(
                np.ascontiguousarray(canvas.transpose(2, 0, 1))[None].astype(np.float32)
            ).to(device)
            raw = model(x)[0].float().cpu().numpy()
            rows[str(g)] = collect(raw, calibration)
            infer_s += time.monotonic() - t
            t = time.monotonic()
    missing = [g for g in wanted if str(g) not in rows]
    if missing:
        raise SystemExit(
            f"{len(missing)} wanted frames did not decode, first {missing[0]}"
        )
    out = {
        "game": game["game_id"],
        "game_json_sha256": hashlib.sha256(game_bytes).hexdigest(),
        "video_rotation": vrot,
        "start": args.start,
        "end": args.end,
        "stride": args.stride,
        "checkpoint_sha256": args.checkpoint_sha256.lower(),
        "checkpoint_meta": meta,
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "canvas": {
            **asdict(calibration),
            "size": calibration.size,
            "mode": "legacy" if args.canvas_mode == "legacy" else "field_v1",
            "interpolation": "INTER_AREA",
            "color": "bgr24",
        },
        "collector": {"floor": FLOOR, "top": TOP, "keep": KEEP},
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
