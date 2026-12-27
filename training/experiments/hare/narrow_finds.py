"""Hare finds as if they had been kept only up to a smaller distance beyond the outline.

A search keeps the finds up to ``clip_finds --margin`` px beyond the outline. It can be narrowed afterwards, never widened. The files
written here are read like any other finds; ``crops_per_look`` is what a search with the smaller margin would take. One difference to such
a search stays: of two finds within ``SPACING`` px the surer is kept, also when the surer one lies beyond the smaller margin.

Usage: python -m training.experiments.hare.narrow_finds --finds hare-h1.json hare-h2.json --field field_polygon.json --size 7680 2160
           --margin 100 [--ball-px 10] --out FOLDER

``--without-crops-beyond M`` leaves the margin and drops whole crops: those no part of which comes within M px of the outline. The files do
not say which crop gave a find, and of two finds in overlapping crops one is kept, so every find that lies nearest to the centre of a
dropped crop goes, also where a crop that stays has it near its edge. ``crops_taken`` is what such a search would take; ``crops_per_look``
stays that of the grid, by which the files are checked.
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


def crops_beyond(polygon, size, margin: float, beyond: float) -> tuple:
    """The centres of the crops of a search with ``margin``, and which of them lie wholly more than ``beyond`` px outside the outline."""
    outline, half = np.asarray(polygon, np.float32), CROP / 2
    centres = np.array(crops_of(size, CROP, outline, margin), float)
    along = np.linspace(-half, half, 65)
    rim = [(a, b) for a in along for b in (-half, half)] + [(b, a) for a in along for b in (-half, half)]  # fmt: skip
    far = []
    for c in centres:
        holds = edge_px(outline, c) >= 0 or (np.abs(outline - c).max(axis=1) <= half).any()  # fmt: skip
        far.append(not holds and max(edge_px(outline, c + r) for r in rim) < -beyond)
    return centres, np.array(far)


def without_crops(doc: dict, polygon, size, beyond: float) -> dict:
    """The finds as if the crops wholly more than ``beyond`` px outside the outline had not been searched."""
    centres, far = crops_beyond(polygon, size, float(doc["margin"]), beyond)

    def stays(find):
        return not far[np.abs(centres - find[:2]).max(axis=1).argmin()]

    frames = {t: [f for f in found if stays(f)] for t, found in doc["frames"].items()}
    return doc | {"without_crops_beyond": beyond, "crops_taken": int((~far).sum()), "frames": frames}  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--finds", type=Path, nargs="+", required=True)
    ap.add_argument("--field", type=Path, required=True)
    ap.add_argument("--size", type=int, nargs=2, default=(7680, 2160))
    ap.add_argument("--margin", type=float, required=True)
    ap.add_argument("--ball-px", type=float, help="px a model's crops are sized to the ball for (sized10: 10); none for crops of one size")  # fmt: skip
    ap.add_argument("--strips", action="store_true", help="the search took a few wide strips a look instead of crops: only checked, not narrowed")  # fmt: skip
    ap.add_argument("--without-crops-beyond", type=float, metavar="PX", help="drop the crops no part of which comes within PX of the outline")  # fmt: skip
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.without_crops_beyond is not None and (a.strips or a.ball_px):
        raise SystemExit("refused: --without-crops-beyond is for crops of one size")
    polygon = json.loads(a.field.read_bytes())["polygon"]
    docs = {}
    for f in a.finds:
        doc = json.loads(f.read_bytes())
        docs[f.name] = narrow(doc, polygon, a.size, a.margin, a.ball_px, a.strips)  # fmt: skip
        if a.without_crops_beyond is not None:
            docs[f.name] = without_crops(docs[f.name], polygon, a.size, a.without_crops_beyond)  # fmt: skip
        had, kept = (sum(map(len, d["frames"].values())) for d in (doc, docs[f.name]))
        print(f"{f.name}: {had} finds up to {float(doc.get('margin', MADE_WITH)):g} px, {kept} up to {a.margin:g} px, {docs[f.name].get('crops_taken', docs[f.name]['crops_per_look'])} crops a look")  # fmt: skip
    if len(docs) != len(a.finds):
        raise SystemExit("refused: two files have the same name")
    a.out.mkdir(parents=True)
    for name, doc in docs.items():
        (a.out / name).write_text(json.dumps(doc, allow_nan=False))


if __name__ == "__main__":
    main()
