"""Can movement between neighbouring frames pick the few crops the hare has to search?

The camera does not move, so a pixel that differs from the frames on both sides belongs to something that
is at that place only now. Touching pixels make a blob, and a blob about the size of a ball there is a
place to look. The blobs inside the field outline are covered with as few hare crops as a simple greedy
pass finds. ``small`` uses ball-sized blobs only; ``any`` uses every blob, which also covers a ball
touching a player.

On each frame with a human ball mark (chosen as ``field_score`` does) this records how many crops would be
searched, whether one holds the ball at least ``EDGE`` px from its border, and how long the picking took.
A ball at rest does not differ and is missed on purpose: whoever follows the ball knows where it stopped.
The marks only score; they never choose a crop. No model is run.

Usage: python -m training.experiments.hare.motion_gate --game-dir DIR [DIR ...] --stage DIR --out FILE
       --require-clean
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.game_sidecars import label_verdicts, seg_offsets
from training.experiments.hare import run_version
from training.experiments.hare.common import (
    active_ranges,
    keep_active,
    refuse_role,
    verdict_tuples,
)
from training.experiments.hare.field_score import pick_marks, search_grid, staged_frames

LAG = 2  # frames each side, as the hare's own input
CROP = 256
EDGE = 24  # a ball nearer the crop's border than this is not counted as covered
KINDS = ("small", "any")


def moved(before, now, after, level: int, field) -> np.ndarray:
    """Pixels of ``now`` that differ from both neighbours, inside the ``field`` mask."""
    change = cv2.min(cv2.absdiff(now, before), cv2.absdiff(now, after))
    change = cv2.threshold(change, level, 255, cv2.THRESH_BINARY)[1]
    # close one-px holes so that one ball is one blob
    change = cv2.morphologyEx(change, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return cv2.bitwise_and(change, field)


def blobs(mask, diameter) -> tuple[np.ndarray, np.ndarray]:
    """Centres of all blobs of three px or more, and which of them are ball-sized."""
    _, _, stats, centres = cv2.connectedComponentsWithStats(mask, connectivity=8)
    stats, centres = stats[1:], centres[1:]
    big = stats[:, cv2.CC_STAT_AREA] >= 3
    stats, centres = stats[big], centres[big]
    if not len(centres):
        return centres, np.zeros(0, bool)
    d = np.asarray(diameter(centres), float)
    long = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    # a fast ball leaves a streak; a thin or cut-off ball can be under half its width
    return centres, (long >= 0.4 * d) & (long <= 3 * d)


def cover(points, width: int, height: int) -> list[tuple[int, int]]:
    """Crop centres that hold every point ``EDGE`` px or more inside, greedily from the left."""
    left = np.asarray(points, float).reshape(-1, 2)
    left = left[np.argsort(left[:, 0], kind="stable")]
    inner, out = CROP - 2 * EDGE, []
    while len(left):
        x0 = left[0, 0]
        column = left[left[:, 0] <= x0 + inner]
        y0 = column[np.abs(column[:, 1] - left[0, 1]) <= inner / 2, 1].min()
        centre = (
            int(np.clip(x0 + inner / 2, CROP // 2, width - CROP // 2)),
            int(np.clip(y0 + inner / 2, CROP // 2, height - CROP // 2)),
        )
        held = (left[:, 0] <= x0 + inner) & (left[:, 1] >= y0)
        held &= left[:, 1] <= y0 + inner
        out.append(centre)
        left = left[~held]
    return out


def covered(centres, xy) -> bool:
    reach = CROP / 2 - EDGE
    return any(abs(xy[0] - x) <= reach and abs(xy[1] - y) <= reach for x, y in centres)


def summarize(rows, near_y: float) -> dict:
    out = {}
    for name, part in (
        ("all", rows),
        ("near", [r for r in rows if r["xy"][1] >= near_y]),
        ("far", [r for r in rows if r["xy"][1] < near_y]),
    ):
        out[name] = {"marks": len(part)}
        for level in part[0]["levels"] if part else ():
            got = [r["levels"][level] for r in part]
            out[name][level] = {
                k: {
                    "covered": sum(g[k]["covered"] for g in got),
                    "median_crops": float(np.median([g[k]["crops"] for g in got])),
                    "p90_crops": float(np.percentile([g[k]["crops"] for g in got], 90)),
                }
                for k in KINDS
            } | {"pick_ms": 1000 * float(np.median([g["seconds"] for g in got]))}
    return out


def score_game(a, game_dir: Path, gj: dict) -> dict:
    from video_grouper.inference.world_geometry import (  # noqa: PLC0415
        build_field_geometry,
    )

    segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    offsets = seg_offsets(segments)
    verdicts = verdict_tuples(label_verdicts(game_dir / "ball_labels.jsonl"))
    active = keep_active(verdicts, offsets, active_ranges(gj))
    marks = {offsets[k[0]] + k[1]: v[1] for k, v in active.items() if v[0] == "ball"}
    todo = set(pick_marks(marks, a.near_y, a.far, a.seed))
    if not todo:
        raise SystemExit("refused: no human ball marks inside the two halves")
    width, height = segments[0]["w"], segments[0]["h"]
    polygon = np.asarray(gj["field_polygon"], np.float32)
    geometry = build_field_geometry(polygon, image_size=(width, height))
    field = np.zeros((height, width), np.uint8)
    cv2.fillPoly(field, [polygon.round().astype(np.int32)], 255)
    grow = 2 * int(a.margin) + 1
    field = cv2.dilate(field, np.ones((grow, grow), np.uint8))
    wanted = {t + o for t in todo for o in (-LAG, 0, LAG)}
    rotation = int(gj.get("video_rotation", 0) or 0)
    held, rows = {}, []
    for g, img in staged_frames(game_dir, segments, wanted, rotation, a.stage):
        held = {t: f for t, f in held.items() if t >= g - 2 * LAG}
        held[g] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        t = g - LAG
        if t not in todo or t not in held or t - LAG not in held:
            continue
        row = {"t": t, "xy": list(marks[t]), "levels": {}}
        for level in a.levels:
            tick = time.perf_counter()
            mask = moved(held[t - LAG], held[t], held[g], level, field)
            centres, small = blobs(mask, geometry.expected_ball_diameter_px)
            crops = {
                "small": cover(centres[small], width, height),
                "any": cover(centres, width, height),
            }
            row["levels"][str(level)] = {
                "seconds": time.perf_counter() - tick,
                "blobs": len(centres),
                "small_blobs": int(small.sum()),
            } | {
                k: {"crops": len(c), "covered": covered(c, marks[t])}
                for k, c in crops.items()
            }
        rows.append(row)
    missing = sorted(todo - {r["t"] for r in rows})
    if missing:
        raise SystemExit(f"refused: {len(missing)} frames not decoded: {missing[:5]}")
    return {
        "grid_crops": len(search_grid(width, height, CROP, polygon, a.margin)),
        "summary": summarize(rows, a.near_y),
        "rows": rows,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-dir", type=Path, required=True, nargs="+")
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--levels", type=int, nargs="+", default=[8, 12, 20])
    ap.add_argument("--margin", type=float, default=100)
    ap.add_argument("--near-y", type=float, default=1000)
    ap.add_argument("--far", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    games = [(d, json.loads((d / "game.json").read_bytes())) for d in a.game_dir]
    for _, gj in games:
        refuse_role(gj["game_id"], "test")
    a.stage.mkdir(parents=True, exist_ok=True)
    done, pooled = {}, []
    for game_dir, gj in games:
        done[gj["game_id"]] = doc = score_game(a, game_dir, gj)
        pooled += doc["rows"]
        print(json.dumps({"game": gj["game_id"], **doc["summary"]}), flush=True)
    if a.require_clean:
        run_version.check_unchanged(version)
    total = summarize(pooled, a.near_y)
    a.out.write_text(
        json.dumps(
            {
                "schema": "hare_motion_gate/1",
                "version": version,
                "games": done,
                "total": total,
            }
        )
    )
    print(json.dumps({"game": "total", **total}), flush=True)


if __name__ == "__main__":
    main()
