"""Hare finds as if they had been kept only up to a smaller distance beyond the outline.

A search keeps the finds up to ``clip_finds --margin`` px beyond the outline. It can be narrowed afterwards, never widened. The files
written here are read like any other finds; ``crops_per_look`` is what a search with the smaller margin would take. One difference to such
a search stays: of two finds within ``SPACING`` px the surer is kept, also when the surer one lies beyond the smaller margin.

Usage: python -m training.experiments.hare.narrow_finds --finds hare-h1.json hare-h2.json --field field_polygon.json --size 7680 2160
           --margin 100 [--ball-px 10] --out FOLDER
"""

import argparse
import json
from pathlib import Path

import numpy as np

from training.experiments.hare.field_score import crops_of, edge_px
from training.experiments.hare.watch import CROP

MADE_WITH = 100.0  # margin of files that do not name one


def narrow(doc: dict, polygon, size, margin: float, ball_px=None, strips=False) -> dict:  # fmt: skip
    made = float(doc.get("margin", MADE_WITH))
    if margin > made:
        raise SystemExit(f"refused: the finds were kept up to {made:g} px, not {margin:g}")  # fmt: skip
    if doc.get("candidates") or doc.get("whole_field_share", 1.0) != 1.0:
        raise SystemExit("refused: not a search of the whole field at every look")
    if strips:  # what fewer of them would take is not reckoned
        if margin != made or not 0 < doc["crops_per_look"] < 20:
            raise SystemExit(f"refused: --strips is for finds of a few wide strips, kept up to the same {margin:g} px")  # fmt: skip
        return doc
    outline = np.asarray(polygon, np.float32)
    crops = len(crops_of(size, CROP, outline, made, ball_px))
    if doc["crops_per_look"] != crops:
        raise SystemExit(f"refused: the search took {doc['crops_per_look']} crops a look, this model's take {crops}")  # fmt: skip
    if margin == made:
        return doc
    frames = {t: [f for f in found if edge_px(outline, f) >= -margin] for t, found in doc["frames"].items()}  # fmt: skip
    n = len(crops_of(size, CROP, outline, margin, ball_px))
    return doc | {"margin": margin, "narrowed_from": made, "frames": frames, "crops_per_look": n, "crops_whole_field": n}  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--finds", type=Path, nargs="+", required=True)
    ap.add_argument("--field", type=Path, required=True)
    ap.add_argument("--size", type=int, nargs=2, default=(7680, 2160))
    ap.add_argument("--margin", type=float, required=True)
    ap.add_argument("--ball-px", type=float, help="px a model's crops are sized to the ball for (sized10: 10); none for crops of one size")  # fmt: skip
    ap.add_argument("--strips", action="store_true", help="the search took a few wide strips a look instead of crops: only checked, not narrowed")  # fmt: skip
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    polygon = json.loads(a.field.read_bytes())["polygon"]
    docs = {}
    for f in a.finds:
        doc = json.loads(f.read_bytes())
        docs[f.name] = narrow(doc, polygon, a.size, a.margin, a.ball_px, a.strips)  # fmt: skip
        had, kept = (sum(map(len, d["frames"].values())) for d in (doc, docs[f.name]))
        print(f"{f.name}: {had} finds up to {float(doc.get('margin', MADE_WITH)):g} px, {kept} up to {a.margin:g} px, {docs[f.name]['crops_per_look']} crops a look")  # fmt: skip
    if len(docs) != len(a.finds):
        raise SystemExit("refused: two files have the same name")
    a.out.mkdir(parents=True)
    for name, doc in docs.items():
        (a.out / name).write_text(json.dumps(doc, allow_nan=False))


if __name__ == "__main__":
    main()
