"""Does Detector B look at the place of a mark at all? Marks beyond the outline, by game and side.

Detector B searches tiles that fill a box around the outline: 160 px above it, 60 below, 40 at the sides (``detr_detector.field_band_rect``).
A ball beyond that box is missed by the search area, not by the detector, and a wider box would cost tiles, no training.

Reads ``marks.csv`` of ``mark_finds`` and the outlines. For every mark in play beyond the outline: how far out in px and, by the ball's
size there, in metres; how many tiles hold it; how far it lies within the searched box (below zero: beyond it); and whether the
finder had a find there. Then what wider boxes would hold and how many tiles a look they take. No video is decoded, no model runs.

Writes ``outside.csv`` and ``area.json`` and prints the tables.

Usage: python -m training.experiments.hare.search_area --marks marks.csv --outline NAME=OUTLINE.json [...] --size 7680 2160 --out DIR
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from training.experiments.hare.mark_finds import passages
from training.experiments.hare.path_score import BALL_M, ball_diameter
from training.experiments.hare.two_stage_finds import TILE, Grid, field_band_rect

STEPS_M = (2.0, 5.0, 10.0)  # splits by metres beyond the outline
WIDER = ((0, 0), (100, 0), (200, 0), (300, 0), (600, 0), (0, 200), (600, 200))  # more px below and at the sides  # fmt: skip


def box(polygon, size, below: int = 0, side: int = 0) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = field_band_rect(polygon, *size)
    return max(0, x0 - side), y0, min(size[0], x1 + side), min(size[1], y1 + below)


def reach(xy, rect) -> float:
    """How far a point lies within a box, in px; below zero beyond it. The picture's own edge counts as an edge."""
    return min(xy[0] - rect[0], xy[1] - rect[1], rect[2] - xy[0], rect[3] - xy[1])


def places(marks: list[dict], outlines: dict, size) -> list[dict]:
    out = []
    for m in marks:
        if m["where"] == "stopped" or not m["zone"].startswith("outside"):
            continue
        if m["game"] not in outlines:
            raise SystemExit(f"refused: no outline for {m['game']}")
        polygon = outlines[m["game"]]
        xy = float(m["ball_x"]), float(m["ball_y"])
        px = -cv2.pointPolygonTest(np.asarray(polygon, np.float32), xy, True)
        rect = box(polygon, size)
        wide = float(np.clip(ball_diameter(polygon, tuple(size))(xy), 3.0, 80.0))
        out.append(
            {k: m[k] for k in ("game", "zone", "where", "side", "frame", "at_s", "ball_x", "ball_y")}
            | {
                "out_px": round(px, 1),
                "out_m": round(px * BALL_M / wide, 2),
                "ball_px": round(wide, 1),
                "tiles": len(Grid(rect).holding(*xy, "all")),
                "within_px": round(reach(xy, rect), 1),
                "found": int(m["rank"] != ""),
                "rank": m["rank"],
            }
        )  # fmt: skip
    return out


def part(m: float) -> str:
    low = 0.0
    for high in STEPS_M:
        if m <= high:
            return f"{low:g} to {high:g} m"
        low = high
    return f"over {low:g} m"


def table(rows: list[dict], keys) -> list[dict]:
    """Marks, passages, looked at, found, and of those not found how many no tile holds; one line a group."""
    groups: dict = {}
    for r in rows:
        groups.setdefault(tuple(k(r) for k in keys), []).append(r)
    return [
        {
            "group": list(name),
            "marks": len(g),
            "passages": passages(g),
            "found": sum(r["found"] for r in g),
            "no find, a tile looks": sum(not r["found"] and r["tiles"] > 0 for r in g),
            "no find, no tile looks": sum(not r["found"] and r["tiles"] == 0 for r in g),
        }
        for name, g in sorted(groups.items())
    ]  # fmt: skip


def wider(rows: list[dict], outlines: dict, size) -> list[dict]:
    out = []
    for below, side in WIDER:
        grids = {g: Grid(box(p, size, below, side)) for g, p in outlines.items()}
        held = [r for r in rows if grids[r["game"]].holding(float(r["ball_x"]), float(r["ball_y"]), "all")]  # fmt: skip
        out.append({"below": below, "side": side, "tiles": {g: len(v) for g, v in grids.items()},
                    "marks held": len(held), "of": len(rows)})  # fmt: skip
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--marks", type=Path, required=True)
    ap.add_argument("--outline", nargs="+", required=True, metavar="NAME=FILE")
    ap.add_argument("--size", nargs=2, type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    outlines = {n: json.loads(Path(f).read_bytes())["polygon"] for n, f in (t.split("=", 1) for t in a.outline)}  # fmt: skip
    with a.marks.open(newline="", encoding="utf-8") as f:
        rows = places(list(csv.DictReader(f)), outlines, a.size)
    if not rows:
        raise SystemExit("refused: no mark in play lies beyond an outline")
    a.out.mkdir(parents=True)
    with (a.out / "outside.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    doc = {
        "tile": TILE,
        "boxes": {g: list(box(p, a.size)) for g, p in outlines.items()},
        "by side": table(rows, [lambda r: r["zone"]]),
        "by side and metres": table(rows, [lambda r: r["zone"], lambda r: part(r["out_m"])]),
        "by game and side": table(rows, [lambda r: r["game"], lambda r: r["zone"]]),
        "wider": wider(rows, outlines, a.size),
    }  # fmt: skip
    (a.out / "area.json").write_text(json.dumps(doc, indent=1))
    for name in ("by side", "by side and metres", "by game and side"):
        print(
            f"\n{name}: marks (passages), found, no find although a tile looks, no find and no tile looks"
        )
        for g in doc[name]:
            print(f"  {', '.join(g['group']):48s} {g['marks']:4d} ({g['passages']:3d}) {g['found']:4d} {g['no find, a tile looks']:4d} {g['no find, no tile looks']:4d}")  # fmt: skip
    print(
        "\nwider boxes: px more below, px more at the sides, tiles a look, marks a tile holds"
    )
    for g in doc["wider"]:
        print(
            f"  {g['below']:4d} {g['side']:4d}  {g['tiles']}  {g['marks held']} of {g['of']}"
        )


if __name__ == "__main__":
    main()
