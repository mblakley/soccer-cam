"""Crops at marks outside the field outline, for a reader to say what the ball is doing there.

Takes the marks of one game that are in play and more than ``--over`` px outside the outline, draws ``--count`` of them
at random (``--seed``), and writes for each a crop of ``--side`` source px around the mark, with the outline drawn and a
small ring at the mark. ``items.json`` says beyond which part of the outline each mark lies: the edge nearest to it is an
``end`` if it rises more than it runs, else the ``far line`` if it lies above the middle of the outline, else the
``near line``. It chooses and trains nothing.

The crops show players: keep them out of the repository. Held-out games are refused. Decodes the recording; runs no
model.

Usage: python -m training.experiments.hare.outside_sheet --marks marks.csv --game-dir DIR --stage DIR --out DIR
           --holdout training/holdouts/hare.json
"""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.holdout_args import add_holdout_args
from training.experiments.hare.common import load_hare_holdout, refuse_role
from training.experiments.hare.field_score import staged_frames
from training.experiments.hare.mark_sheet import cut

SEED = 20261226


def outside_by(polygon: np.ndarray, xy) -> float:
    """Source px by which ``xy`` lies outside the outline; 0 or less if inside."""
    return -cv2.pointPolygonTest(polygon, (float(xy[0]), float(xy[1])), True)


def part(polygon: np.ndarray, xy) -> str:
    """Which part of the outline ``xy`` is nearest to."""

    def away(edge) -> float:
        a, b = edge
        along = np.clip(np.dot(xy - a, b - a) / max(float(np.dot(b - a, b - a)), 1e-9), 0, 1)  # fmt: skip
        return math.dist(xy, a + along * (b - a))

    a, b = min(zip(polygon, np.roll(polygon, -1, axis=0), strict=True), key=away)
    if abs(b[1] - a[1]) > abs(b[0] - a[0]):
        return "end"
    return "far line" if (a[1] + b[1]) / 2 < polygon[:, 1].mean() else "near line"


def chosen(rows: list[dict], polygon: np.ndarray, over: float, count: int, seed: int) -> tuple[list[dict], int]:  # fmt: skip
    """``count`` marks drawn at random from those in play and more than ``over`` px outside, in frame order; and how many
    there were to draw from."""
    pool = [r for r in rows if r["in_play"] == "1" and outside_by(polygon, (float(r["ball_x"]), float(r["ball_y"]))) > over]  # fmt: skip
    pool.sort(key=lambda r: int(r["frame"]))
    take = np.random.default_rng(seed).permutation(len(pool))[:count]
    return [pool[i] for i in sorted(take)], len(pool)


def draw(image: np.ndarray, polygon: np.ndarray, xy, side: int) -> np.ndarray:
    """The crop, with the outline and a ring at the mark."""
    drawn = image.copy()
    cv2.polylines(drawn, [np.round(polygon).astype(np.int32)], True, (0, 255, 255), 2)
    cv2.circle(drawn, (round(xy[0]), round(xy[1])), 18, (0, 0, 255), 2)
    return cut(drawn, xy, side, side)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--marks", type=Path, required=True)
    ap.add_argument("--game-dir", type=Path, required=True)
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--over", type=float, default=25)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--side", type=int, default=512)
    ap.add_argument("--seed", type=int, default=SEED)
    add_holdout_args(ap)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    holdout = load_hare_holdout(a)
    gj = json.loads((a.game_dir / "game.json").read_bytes())
    refuse_role(gj["game_id"], "train", holdout.games)
    polygon = np.asarray(gj["field_polygon"], np.float32)
    with a.marks.open(newline="", encoding="utf-8") as f:
        marks, pool = chosen(list(csv.DictReader(f)), polygon, a.over, a.count, a.seed)
    if not marks:
        raise SystemExit("refused: no mark in play outside the outline")
    places = {int(m["frame"]): (float(m["ball_x"]), float(m["ball_y"])) for m in marks}
    segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    rotation = int(gj.get("video_rotation", 0) or 0)
    a.stage.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True)
    items = []
    want = set(places)
    for t, image in staged_frames(a.game_dir, segments, set(places), rotation, a.stage):
        want.discard(t)
        xy = places[t]
        name = f"{t}.jpg"
        if not cv2.imwrite(str(a.out / name), draw(image, polygon, xy, a.side), [cv2.IMWRITE_JPEG_QUALITY, 92]):  # fmt: skip
            raise SystemExit(f"refused: {name} could not be written")
        items.append({"file": name, "frame": t, "part": part(polygon, np.asarray(xy, np.float32)), "outside_px": round(outside_by(polygon, xy))})  # fmt: skip
    if want:
        raise SystemExit(f"refused: {len(want)} frames could not be decoded")
    record = {"game_id": gj["game_id"], "pool": pool, "drawn": len(items), "over": a.over, "seed": a.seed, "items": items}  # fmt: skip
    (a.out / "items.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"{gj['game_id']}: {len(items)} of {pool} marks outside the outline")


if __name__ == "__main__":
    main()
