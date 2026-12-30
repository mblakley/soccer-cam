"""Run detector B on the tiles it was trained and validated on: the rule is in PLAN.md, 2026-12-30.

The tile is read as the product reads one (``DetrBoxDetector``'s resize, normalisation and decode).

    python -m training.experiments.hare.own_tiles --tiles DIR --meta meta.json --model B.onnx --out out.json
"""

import argparse
import collections
import hashlib
import json
import time
from pathlib import Path

import cv2
import onnxruntime as ort

from video_grouper.inference.detr_detector import (
    TILE,
    DetrBoxDetector,
    _box_output_first,
    _normalisation,
    decode,
)

FIND, WIDTHS = 0.2, 3.0
NEAR_Y = 1000.0  # in a picture 2160 px high, as ``two_stage_finds``


def reader(model: str) -> DetrBoxDetector:
    """The product's tile reader without a game: only what one tile needs is set."""
    session = ort.InferenceSession(
        model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    d = DetrBoxDetector.__new__(DetrBoxDetector)
    d.session = session
    image = session.get_inputs()[0]
    d.input_name, d.input_hw = image.name, tuple(image.shape[2:])
    outs = session.get_outputs()
    names = [o.name for o in outs]
    d.box_out, d.logit_out = names if _box_output_first(outs) else names[::-1]
    d.mean, d.std = _normalisation(session)
    d._graph_device = d._graph = d._ordinary_run = None
    return d


def size_bin(side: float) -> str:
    """The box's side as the model saw it, at its 512 px input."""
    if side <= 8.05:
        return "1 minimum (7.3)"
    at = side * 512 / TILE
    return "2 7.3-10" if at <= 10 else ("3 10-15" if at <= 15 else "4 over 15")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tiles", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    meta = json.loads(a.meta.read_bytes())
    d = reader(a.model)
    started, rows = time.time(), []
    for m in meta:
        bgr = cv2.imread(str(a.tiles / m["split"] / m["file"]), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (TILE, TILE):
            raise SystemExit(f"refused: {m['file']} is not a {TILE} px tile")
        out = d._run_tile(d._blob(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        x0, y0, side = m["x0"], m["y0"], m["side"]
        cx, cy = x0 + side / 2, y0 + side / 2
        near = [
            score
            for x, y, score, _ in decode(out[0], out[1], TILE, 0.0)
            if (x - cx) ** 2 + (y - cy) ** 2 <= (WIDTHS * side) ** 2
        ]
        best = max(near, default=0.0)
        rows.append(
            m
            | {
                "best": best,
                "found": best >= FIND,
                "size": size_bin(side),
                "side_of_game": "near"
                if m["frame_y"] >= NEAR_Y * m["h"] / 2160
                else "far",
            }
        )
    table = {}
    for split in sorted({r["split"] for r in rows}):
        part = [r for r in rows if r["split"] == split]
        for key in ("all", "size", "side_of_game", "game"):
            groups = collections.defaultdict(list)
            for r in part:
                groups["all" if key == "all" else r[key]].append(r)
            for name, g in sorted(groups.items()):
                best = sorted(r["best"] for r in g)
                table[f"{split} | {key} | {name}"] = {
                    "boxes": len(g),
                    "found": sum(r["found"] for r in g),
                    "median_best": round(best[len(best) // 2], 3),
                }
    result = {
        "model_sha256": hashlib.sha256(Path(a.model).read_bytes()).hexdigest(),
        "provider": d.session.get_providers()[0],
        "seconds": round(time.time() - started, 1),
        "table": table,
        "rows": rows,
    }
    a.out.write_text(json.dumps(result))
    print(json.dumps({k: result[k] for k in ("provider", "seconds")}))
    for k, v in table.items():
        print(k, v)


if __name__ == "__main__":
    main()
