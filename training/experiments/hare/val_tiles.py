"""Build the validation tiles for B's controls: the rule is in PLAN.md, 2026-12-30.

Cleveland's tiles are B's own validation tiles, copied. Each unused label gets one tile holding the
ball and one ball-free tile of the same frame, built as ``detr_arms build`` built B's tiles.

    python -m training.experiments.hare.val_tiles --b-tiles DIR --rows unused.csv --games games.json \
        --cleveland-dir DIR --video-root F:/ --out DIR
"""

import argparse
import collections
import csv
import json
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.segment_decode import iter_frames_from_segments
from training.experiments.hare.common import depth_band
from video_grouper.inference.detr_detector import TILE
from video_grouper.inference.world_geometry import build_field_geometry

# the four games whose unused labels validate (407 far, 224 near or middle)
GAMES = (
    "flash__2026.03.21_vs_Cuyahoga_Valley_SA_home",
    "heat__2026.05.30_vs_Western_NY_Flash_away",
    "heat__2026.06.07_vs_BU15_-_Flaitz_away",
    "heat__2026.06.10_vs_Lakefront_SC_away",
)
CLEVELAND = "flash__2026.05.09_vs_Cleveland_Force_SC_White_home"
EXPECTED = {"far": 407, "near": 224}
CLOSE = 30  # frames


def tile_name(name: str) -> tuple[str, int, int, int]:
    m = re.match(r"(.*)_(\d+)_(\d+)_(\d+)\.jpg$", name)
    return m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))


def band(y: float, polygon) -> str:
    return "far" if depth_band(y, polygon) == "far" else "near"


def builder_tiles(rng, bx, by, w, h, polygon) -> list[tuple[int, int, bool]]:
    """One tile holding the ball at a random place, one of the field band clear of it."""
    poly = np.asarray(polygon, float)
    y_lo, y_hi = int(poly[:, 1].min()) - 160, int(poly[:, 1].max()) + 60
    ox = int(np.clip(bx - rng.uniform(0.15, 0.85) * TILE, 0, w - TILE))
    oy = int(np.clip(by - rng.uniform(0.15, 0.85) * TILE, 0, h - TILE))
    tiles = [(ox, oy, True)]
    for _ in range(20):
        nx = int(rng.uniform(0, w - TILE))
        ny = int(rng.uniform(max(0, y_lo), max(1, min(h, y_hi) - TILE)))
        if not (nx - 40 <= bx <= nx + TILE + 40 and ny - 40 <= by <= ny + TILE + 40):
            tiles.append((nx, ny, False))
            break
    return tiles


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "--b-tiles",
        "--rows",
        "--games",
        "--cleveland-dir",
        "--video-root",
        "--out",
    ):
        ap.add_argument(name, type=Path, required=True)
    a = ap.parse_args(argv)
    images = a.out / "images"
    images.mkdir(parents=True)  # refuses an earlier build
    meta = []

    train = collections.defaultdict(set)
    coco = json.loads((a.b_tiles / "train" / "_annotations.coco.json").read_bytes())
    for im in coco["images"]:
        game, frame, _, _ = tile_name(im["file_name"])
        train[game].add(frame)

    def near_training(game, frame):
        return any(abs(frame - f) <= CLOSE for f in train[game])

    polygon = json.loads((a.cleveland_dir / "game.json").read_bytes())["field_polygon"]
    coco = json.loads((a.b_tiles / "valid" / "_annotations.coco.json").read_bytes())
    boxes = collections.defaultdict(list)
    for ann in coco["annotations"]:
        boxes[ann["image_id"]].append(ann["bbox"])
    for im in coco["images"]:
        game, frame, ox, oy = tile_name(im["file_name"])
        if game != CLEVELAND or len(boxes[im["id"]]) > 1:
            raise SystemExit(f"refused: {im['file_name']} is not a validation tile")
        shutil.copyfile(a.b_tiles / "valid" / im["file_name"], images / im["file_name"])
        row = {"source": "cleveland", "file": im["file_name"], "game": game}
        row["frame"] = frame
        for x, y, side, _ in boxes[im["id"]]:
            cx, cy = x + side / 2, y + side / 2
            row |= {
                "cx": cx,
                "cy": cy,
                "side": side,
                "band": band(oy + cy, polygon),
                "near_training": near_training(game, frame),
            }
        meta.append(row)

    with a.rows.open(newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["game"] in GAMES and r["within2_of_B_box"] == "0"
        ]
    games = json.loads(a.games.read_bytes())
    rng = np.random.default_rng(0)
    for game in GAMES:
        g = games[game]
        labels = {
            int(r["frame"]): (float(r["x"]), float(r["y"]))
            for r in rows
            if r["game"] == game
        }
        if len(labels) != sum(r["game"] == game for r in rows):
            raise SystemExit(f"refused: {game} has two labels on one frame")
        # games.json names the video share; decode from wherever that share is here
        rel = re.sub(r"^\\\\[^\\]+\\[^\\]+\\", "", g["dir"]).replace("\\", "/")
        geom = build_field_geometry(np.asarray(g["polygon"], float))
        done = set()
        for frame, bgr in iter_frames_from_segments(
            a.video_root / rel,
            g["segments"],
            sorted(labels),
            g["rotation"],
            hwaccel=False,
        ):
            h, w = bgr.shape[:2]
            bx, by = labels[frame]
            diam = float(geom.expected_ball_diameter_px(np.asarray([(bx, by)]))[0])
            side = max(8.0, 1.2 * diam)
            for ox, oy, ball in builder_tiles(rng, bx, by, w, h, g["polygon"]):
                name = f"{game}_{frame}_{ox}_{oy}.jpg"
                if not cv2.imwrite(
                    str(images / name),
                    bgr[oy : oy + TILE, ox : ox + TILE],
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                ):
                    raise SystemExit(f"refused: {name} was not written")
                row = {"source": "unused", "file": name, "game": game, "frame": frame}
                if ball:
                    row |= {
                        "cx": bx - ox,
                        "cy": by - oy,
                        "side": side,
                        "band": band(by, g["polygon"]),
                        "near_training": near_training(game, frame),
                    }
                meta.append(row)
            done.add(frame)
        if done != set(labels):
            raise SystemExit(
                f"refused: {game}: {len(set(labels) - done)} frames unread"
            )
        print(game, len(done), flush=True)

    counts = collections.Counter(
        (m["source"], m.get("band", "ball-free")) for m in meta
    )
    unused = {k: counts["unused", k] for k in EXPECTED}
    if unused != EXPECTED:
        raise SystemExit(f"refused: unused labels are {unused}, not {EXPECTED}")
    (a.out / "meta.json").write_text(json.dumps(meta))
    for k, v in sorted(counts.items()):
        print(*k, v)
    for source in ("cleveland", "unused"):
        close = sum(
            m.get("near_training", False) for m in meta if m["source"] == source
        )
        print(f"{source}: {close} balls within {CLOSE} frames of a training frame")


if __name__ == "__main__":
    main()
