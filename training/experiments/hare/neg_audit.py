"""Count the shipped B's finds beside two kinds of training label: the rule is in PLAN.md, 2026-12-31.

``screened`` negatives (screened by a machine, with no second finder) and ``reference`` positives
(labels from a reference model). Counts only; the dataset is not changed.

    python -m training.experiments.hare.neg_audit --data DIR --selection set.json --videos SHARE \
        --model B.onnx --out out.json
"""

import argparse
import collections
import json
from pathlib import Path

import cv2
import numpy as np

from training.experiments.hare.own_tiles import reader
from training.experiments.hare.train import load_items, select_training_items
from training.experiments.tile_gate.common import sha256_file, sha256_json, unjpeg
from video_grouper.inference.detr_detector import TILE, decode
from video_grouper.inference.world_geometry import build_field_geometry

AUDITED = {("empty", "screened"), ("ball", "reference")}
THRESHOLDS, WIDTHS, MIN_WIDTH = (0.5, 0.2), 3.0, 6.0


def place_of(it: dict) -> tuple[float, float]:
    """The labelled place, in the stored window's px."""
    if it["kind"] == "ball":
        return tuple(it["ball_store"])
    x0, y0, x1, y1 = it["taught"]
    return (x0 + x1) / 2, (y0 + y1) / 2


def tile_origin(place, store: int) -> tuple[int, int]:
    """A tile centred on the place as far as the stored window allows."""
    return tuple(int(min(max(round(v - TILE / 2), 0), store - TILE)) for v in place)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument(
        "--videos", required=True, help="stands for F:/ in the games' folders"
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    man, items = load_items(a.data, "train")
    selected, selection_sha = select_training_items(a.data, man, items, a.selection)
    unique = {
        (it["game"], it["i"]): it
        for it in selected
        if (it["kind"], it["label"]) in AUDITED
    }
    d = reader(a.model)
    if d.session.get_providers()[0] != "CUDAExecutionProvider":
        raise SystemExit("refused: B is not running on the GPU")
    store = int(man["spec"]["store"])
    fields, rows = {}, []
    for (game, i), it in sorted(unique.items()):
        if game not in fields:
            info = man["games"][game]
            folder = info["game_dir"].replace("F:/", a.videos.rstrip("/\\") + "/")
            polygon = json.loads((Path(folder) / "game.json").read_bytes())[
                "field_polygon"
            ]
            if sha256_json(polygon) != info["polygon_sha256"]:
                raise SystemExit(f"refused: {game}'s field outline changed")
            fields[game] = build_field_geometry(
                np.asarray(polygon, float), image_size=tuple(it["frame_wh"])
            )
        place = place_of(it)
        where = np.array([place], float) + it["window"]
        width = float(fields[game].expected_ball_diameter_px(where)[0])
        reach = WIDTHS * max(width, MIN_WIDTH)
        with np.load(a.data / game / "samples" / f"{i}.npz") as z:
            bgr = unjpeg(z["f4"], False)
        x0, y0 = tile_origin(place, store)
        tile = bgr[y0 : y0 + TILE, x0 : x0 + TILE]
        out = d._run_tile(d._blob(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)))
        best = max(
            (
                score
                for x, y, score, _ in decode(out[0], out[1], TILE, 0.0)
                if np.hypot(x0 + x - place[0], y0 + y - place[1]) <= reach
            ),
            default=0.0,
        )
        rows.append(
            {
                "game": game,
                "i": i,
                "label": it["label"],
                "band": it["band"],
                "best": float(best),
            }
        )
    counts = collections.defaultdict(collections.Counter)
    for r in rows:
        for key in (
            f"{r['label']} all",
            f"{r['label']} band {r['band']}",
            f"{r['label']} game {r['game']}",
        ):
            counts[key]["places"] += 1
            for at in THRESHOLDS:
                counts[key][f"found {at}"] += int(r["best"] >= at)
    a.out.write_text(
        json.dumps(
            {
                "schema": "hare_neg_audit/1",
                "model_sha256": sha256_file(a.model),
                "selection_sha256": selection_sha,
                "counts": counts,
                "rows": rows,
            }
        )
    )
    for key in sorted(counts):
        print(key, dict(counts[key]), flush=True)


if __name__ == "__main__":
    main()
