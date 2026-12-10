"""Detector B rows from native tiles and from 2x-upscaled tiles over the far band, per frame.

The far band is where the field geometry expects a ball under ``--far-px`` source pixels across
(and the strip above the far touchline kept for airborne balls). There each tile covers
``TILE / scale`` source pixels and is resized to the model input, so the ball reaches the model
``scale`` times larger. Both arms run in the same process on the same decoded frame, so they
differ only in the tiles. Output rows are source px ``[x, y, score, size]``, merged across each
arm's own overlapping tiles.

    python -m training.cli.far_upscale_rows --game-json G --segments-dir D --b-model B.onnx
        --b-sha256 H --frames frames.json --output out.json [--scale 2] [--far-px 8]
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.segment_decode import iter_frames_from_segments
from video_grouper.inference.ball_detector import DetectorConfig, DetectorFrame
from video_grouper.inference.detr_detector import (
    MERGE_RADIUS,
    SCORE_FLOOR,
    TILE,
    TOP_K,
    DetrBoxDetector,
    decode,
    field_band_rect,
    merge,
    tile_origins,
)
from video_grouper.inference.world_geometry import build_field_geometry


def far_tiles(polygon, width, height, far_px, scale, overlap=32):
    """Origins of ``TILE / scale`` source-px tiles covering the far band's bounding box, keeping
    the tiles that hold a point of the band."""
    geometry = build_field_geometry(np.asarray(polygon, np.float32))
    x0, y0, x1, y1 = field_band_rect(polygon, width, height)
    xs, ys = np.meshgrid(np.arange(x0, x1, 16), np.arange(y0, y1, 16))
    pts = np.c_[xs.ravel(), ys.ravel()].astype(np.float64)
    d = np.asarray(geometry.expected_ball_diameter_px(pts), np.float64)
    poly = np.asarray(polygon, np.float32).reshape(-1, 1, 2)
    inside = np.array(
        [cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in pts]
    )
    far_line = float(np.asarray(polygon)[:, 1].min())
    band = (inside & np.isfinite(d) & (d < far_px)) | (
        ~inside & (pts[:, 1] < far_line + 40)
    )
    band &= pts[:, 1] >= y0
    size = int(round(TILE / scale))
    bx0, by0 = pts[band].min(axis=0).astype(int)
    bx1, by1 = pts[band].max(axis=0).astype(int) + 16
    rect = (max(0, bx0 - 8), max(0, by0 - 8), min(width, bx1 + 8), min(height, by1 + 8))
    keep = []
    for x, y in tile_origins(rect, size, overlap):
        sel = (
            band
            & (pts[:, 0] >= x)
            & (pts[:, 0] < x + size)
            & (pts[:, 1] >= y)
            & (pts[:, 1] < y + size)
        )
        if sel.any():
            keep.append((int(x), int(y)))  # plain ints: the origins go into the json
    return keep, size


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--game-json", type=Path, required=True)
    p.add_argument("--segments-dir", type=Path, required=True)
    p.add_argument("--b-model", type=Path, required=True)
    p.add_argument("--b-sha256", required=True)
    p.add_argument(
        "--frames", type=Path, required=True, help="json list of global frames"
    )
    p.add_argument("--scale", type=float, default=2.0)
    p.add_argument("--far-px", type=float, default=8.0)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    from training.cli.b_person_rows import _session, _sha256  # noqa: PLC0415

    if _sha256(args.b_model) != args.b_sha256.lower():
        raise SystemExit("B model digest differs")
    game_bytes = args.game_json.read_bytes()
    game = json.loads(game_bytes)
    vrot = int(game.get("video_rotation") or 0)
    polygon = np.asarray(game["field_polygon"], np.float32).reshape(-1, 2)
    wanted = sorted({int(f) for f in json.loads(args.frames.read_bytes())})
    session = _session(args.b_model, "CUDAExecutionProvider")
    detector = None
    far = size = None
    out = {}
    timing = {"decode": 0.0, "native": 0.0, "far": 0.0}
    started = t = time.monotonic()
    for g, bgr in iter_frames_from_segments(
        args.segments_dir, game["segments"], wanted, vrot, hwaccel=False
    ):
        timing["decode"] += time.monotonic() - t
        h, w = bgr.shape[:2]
        if detector is None:
            detector = DetrBoxDetector(session, DetectorConfig(polygon, w, h))
            far, size = far_tiles(polygon, w, h, args.far_px, args.scale)
            print(
                json.dumps(
                    {
                        "native_tiles": len(detector.origins),
                        "far_tiles": len(far),
                        "far_tile_px": size,
                    }
                ),
                flush=True,
            )
        t = time.monotonic()
        native = detector.detect(DetectorFrame(bgr, g, 0.0))
        timing["native"] += time.monotonic() - t
        t = time.monotonic()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rows = []
        for x, y in far:
            tile = rgb[y : y + size, x : x + size]
            th, tw = tile.shape[:2]
            if th < size or tw < size:
                tile = cv2.copyMakeBorder(
                    tile, 0, size - th, 0, size - tw, cv2.BORDER_CONSTANT
                )
            o = session.run(
                [detector.box_out, detector.logit_out],
                {detector.input_name: detector._blob(tile)},
            )
            for cx, cy, s, d in decode(o[0], o[1], size, SCORE_FLOOR):
                if cx < tw and cy < th:
                    rows.append((x + cx, y + cy, s, d))
        upscaled = merge(rows, MERGE_RADIUS, TOP_K)
        timing["far"] += time.monotonic() - t
        out[str(g)] = {
            "native": [list(r) for r in native],
            "far": [list(r) for r in upscaled],
        }
        if len(out) % 50 == 0:
            print(
                json.dumps({"frame": g, "done": len(out), "of": len(wanted), **timing}),
                flush=True,
            )
        t = time.monotonic()
    # a missing frame still fails the run, but after the rows that did decode are written
    missing = sorted(set(wanted) - {int(k) for k in out})
    doc = {
        "schema": "far_upscale_rows/1",
        "game": game["game_id"],
        "game_json_sha256": hashlib.sha256(game_bytes).hexdigest(),
        "b_sha256": args.b_sha256.lower(),
        "scale": args.scale,
        "far_px": args.far_px,
        "far_tiles": far,
        "far_tile_px": size,
        "native_tiles": len(detector.origins) if detector is not None else 0,
        "providers": session.get_providers(),
        "timing": {"frames": len(out), "seconds": time.monotonic() - started, **timing},
        "rows": out,
        "missing": missing,
    }
    tmp = args.output.with_suffix(".partial")
    tmp.write_text(json.dumps(doc), encoding="utf-8")
    tmp.replace(args.output)
    print(json.dumps(doc["timing"]), flush=True)
    if missing:
        raise SystemExit(f"{len(missing)} frames did not decode, first {missing[0]}")


if __name__ == "__main__":
    main()
