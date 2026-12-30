"""Run detector B on the tile that holds each human-set ball position it was not trained on: the rule is in PLAN.md.

python -m training.experiments.hare.label_tiles --rows unused.csv --games games.json --model B.onnx --out out.json
"""

import argparse
import collections
import csv
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.segment_decode import iter_frames_from_segments
from training.experiments.hare.own_tiles import FIND, NEAR_Y, WIDTHS, reader, size_bin
from video_grouper.inference.detr_detector import (
    TILE,
    decode,
    field_band_rect,
    tile_origins,
)
from video_grouper.inference.world_geometry import build_field_geometry


def best_origin(origins, x: float, y: float):
    """The product's tile that holds ``(x, y)`` most centrally, or None."""
    held = [o for o in origins if 0 <= x - o[0] < TILE and 0 <= y - o[1] < TILE]
    half = TILE / 2
    return min(
        held,
        key=lambda o: max(abs(x - o[0] - half), abs(y - o[1] - half)),
        default=None,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    games = json.loads(a.games.read_bytes())
    wanted = collections.defaultdict(dict)
    for r in csv.DictReader(a.rows.open(newline="")):
        if r["within2_of_B_box"] == "0":
            wanted[r["game"]][int(r["frame"])] = (float(r["x"]), float(r["y"]))
    d = reader(a.model)
    started, rows = time.time(), []
    for game, labels in wanted.items():
        g = games[game]
        geom = build_field_geometry(np.asarray(g["polygon"], float))
        origins = tile_origins(field_band_rect(g["polygon"], g["w"], g["h"]))
        seen = set()
        for t, bgr in iter_frames_from_segments(
            g["dir"], g["segments"], labels, g["rotation"]
        ):
            seen.add(t)
            x, y = labels[t]
            diameter = float(geom.expected_ball_diameter_px(np.asarray([(x, y)]))[0])
            side = max(8.0, 1.2 * diameter)
            origin, best = best_origin(origins, x, y), 0.0
            if origin is not None:
                ox, oy = origin
                tile = cv2.cvtColor(
                    bgr[oy : oy + TILE, ox : ox + TILE], cv2.COLOR_BGR2RGB
                )
                blob, _, _ = d._tile(tile, origin, origin)
                out = d._run_tile(blob)
                best = max(
                    (
                        score
                        for px, py, score, _ in decode(out[0], out[1], TILE, 0.0)
                        if (px + ox - x) ** 2 + (py + oy - y) ** 2
                        <= (WIDTHS * side) ** 2
                    ),
                    default=0.0,
                )
            rows.append(
                {
                    "game": game,
                    "frame": t,
                    "x": x,
                    "y": y,
                    "side": round(side, 1),
                    "size": size_bin(side),
                    "side_of_game": "near" if y >= NEAR_Y * g["h"] / 2160 else "far",
                    "in_band": origin is not None,
                    "best": best,
                    "found": best >= FIND,
                }
            )
        if missing := set(labels) - seen:
            raise SystemExit(f"refused: {game}: {len(missing)} frames were not decoded")
        print(game, len(seen), "frames", flush=True)
    table = {}
    for key in ("all", "side_of_game", "size", "game"):
        groups = collections.defaultdict(list)
        for r in rows:
            name = "all" if key == "all" else r[key]
            if key == "game":
                name = f"{name} | {r['side_of_game']}"
            groups[name].append(r)
        for name, part in sorted(groups.items()):
            best = sorted(r["best"] for r in part)
            table[f"{key} | {name}"] = {
                "labels": len(part),
                "found": sum(r["found"] for r in part),
                "outside_band": sum(not r["in_band"] for r in part),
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
