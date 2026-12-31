"""Counts and a 40-look spot check of the hard looks (PLAN.md, 2026-12-31, arm A2).

Reads the searches of hard_looks.py, one folder for each model, the shipped one first. Changes no data.

    python -m training.experiments.hare.hard_counts --runs hard hard-p0a hard-p0b \
        --data DIR --out DIR
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from training.experiments.hare.common import active_ranges
from training.experiments.hare.hard_looks import HARD_RANK
from training.experiments.hare.mine_finds import RADIUS
from training.experiments.tile_gate.common import unjpeg

EPISODE_GAP, PER_EPISODE, PER_GAME, BLOCK_S = 40, 3, 100, 60
BLOCK_CAPS = (4, 6, 8)
SAME_FRAMES, SAME_PX = 40, 60
SAMPLE = 40


def missed(look: dict) -> bool:
    return look["rank"] is None or look["rank"] >= HARD_RANK


def merge_negatives(found: list[tuple]) -> list[tuple]:
    """``[(t, x, y)]`` without those within SAME_FRAMES and SAME_PX of one already kept."""
    kept: list[tuple] = []
    for t, x, y in sorted(found):
        if not any(
            t - u <= SAME_FRAMES and (x - a) ** 2 + (y - b) ** 2 <= SAME_PX**2
            for u, a, b in kept
        ):
            kept.append((t, x, y))
    return kept


def episodes(ts: list[int]) -> list[list[int]]:
    runs: list[list[int]] = []
    for t in sorted(ts):
        if runs and t - runs[-1][-1] <= EPISODE_GAP:
            runs[-1].append(t)
        else:
            runs.append([t])
    return runs


def capped(ts: list[int], block_of, block_cap: int, rng) -> list[int]:
    picked = [
        t for run in episodes(ts) for t in rng.sample(run, min(PER_EPISODE, len(run)))
    ]
    rng.shuffle(picked)
    used: Counter = Counter()
    out = []
    for t in picked:
        if used[block_of(t)] < block_cap and len(out) < PER_GAME:
            used[block_of(t)] += 1
            out.append(t)
    return sorted(out)


def picture(folder: Path, name: str, at, window) -> np.ndarray:
    """The middle picture around ``at``: with corner ticks on the left, plain on the right."""
    with np.load(folder / f"{name}.npz") as z:
        img = unjpeg(z[f"f{RADIUS}"], False)
    x, y = int(round(at[0] - window[0])), int(round(at[1] - window[1]))
    pad = cv2.copyMakeBorder(img, 48, 48, 48, 48, cv2.BORDER_CONSTANT)
    part = pad[y : y + 96, x : x + 96]
    plain = cv2.resize(part, (384, 384), interpolation=cv2.INTER_CUBIC)
    ticked = plain.copy()
    for dx in (-1, 1):
        for dy in (-1, 1):
            corner = (192 + 60 * dx, 192 + 60 * dy)
            cv2.line(ticked, corner, (corner[0] - 20 * dx, corner[1]), (0, 255, 255), 2)
            cv2.line(ticked, corner, (corner[0], corner[1] - 20 * dy), (0, 255, 255), 2)
    return np.hstack([ticked, plain])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--data", type=Path, required=True, help="for manifest.json")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    man = json.loads((a.data / "manifest.json").read_bytes())
    names = [r.name for r in a.runs]
    a.out.mkdir(parents=True, exist_ok=True)

    total: Counter = Counter()
    per_game: dict[str, Counter] = {}
    negatives: dict[str, list] = {}
    pool = []
    for path in sorted(a.runs[0].glob("*.json")):
        gid = path.stem
        runs = [json.loads((r / path.name).read_bytes())["looks"] for r in a.runs]
        first = [(x["t"], x["mark"]) for x in runs[0]]
        if any([(x["t"], x["mark"]) for x in other] != first for other in runs[1:]):
            raise SystemExit(f"refused: the searches of {gid} are of other looks")
        gj = json.loads(
            (Path(man["games"][gid]["game_dir"]) / "game.json").read_bytes()
        )
        halves = active_ranges(gj)
        fps = float(gj["segments"][0]["fps"])

        def block_of(t, halves=halves, fps=fps):
            half = next(n for n, (lo, hi) in enumerate(halves) if lo <= t < hi)
            return half, int((t - halves[half][0]) / (BLOCK_S * fps))

        c = per_game[gid] = Counter()
        union, outranked, found = [], set(), []
        for looks in zip(*runs, strict=True):
            x = looks[0]
            band, seen = x["band"], "seen" if x["seen"] else "unseen"
            c["looks"] += 1
            for name, look in zip(names, looks, strict=True):
                total[f"{name}: missed"] += missed(look)
                total[f"{name}: no find"] += look["rank"] is None
            c["shipped rank 2 (a find above, ball in the top two)"] += x["rank"] == 2
            by = [
                (r, look) for r, look in zip(a.runs, looks, strict=True) if missed(look)
            ]
            if not by:
                continue
            union.append(x["t"])
            kind = "outranked" if any(k["rank"] for _, k in by) else "no find"
            c[f"union {kind}"] += 1
            c[f"missed by {len(by)} of {len(names)}"] += 1
            total[f"union {kind} {band} {seen}"] += 1
            total[f"union {band}"] += 1
            if kind == "outranked":
                outranked.add(x["t"])
                for _, look in by:
                    if look["rank"]:
                        found += [(x["t"], *n["at"]) for n in look["negatives"]]
            folder, look = by[0]
            pool.append((gid, band, seen, kind, len(by), folder / gid, look))
        c["union"] = len(union)
        c["episodes"] = len(episodes(union))
        for cap in BLOCK_CAPS:
            kept = capped(union, block_of, cap, random.Random(0))
            c[f"kept, block cap {cap}"] = len(kept)
            c[f"kept and outranked, block cap {cap}"] = sum(
                t in outranked for t in kept
            )
        negatives[gid] = found
        c["negatives before merging"] = len(found)
        c["negatives merged"] = len(merge_negatives(found))
    for c in per_game.values():
        total.update(c)

    rng = random.Random(0)
    groups: dict[tuple, list] = {}
    for item in pool:
        groups.setdefault((item[1], item[2]), []).append(item)
    for items in groups.values():
        rng.shuffle(items)
    sample: list = []
    while len(sample) < min(SAMPLE, len(pool)):
        for key in sorted(groups):
            if groups[key] and len(sample) < SAMPLE:
                sample.append(groups[key].pop())
    tiles, key_rows = [], []
    for n, (gid, band, seen, kind, share, folder, look) in enumerate(sample, 1):
        tile = picture(folder, f"t{look['t']}", look["mark"], look["window"])
        cv2.putText(tile, f"{n} {band} {seen}", (6, 22), 0, 0.7, (0, 255, 255), 2)
        tiles.append(tile)
        key_rows.append(
            {"n": n, "game": gid, "t": look["t"], "band": band, "seen": seen, "kind": kind, "missed by": share}
        )  # fmt: skip
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)]
    for n in range(0, len(rows), 5):
        cv2.imwrite(str(a.out / f"sheet{n // 5 + 1}.jpg"), np.vstack(rows[n : n + 5]))
    out = {
        "runs": names,
        "total": dict(total),
        "per game": {g: dict(c) for g, c in per_game.items()},
        "sample": key_rows,
    }
    (a.out / "counts.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["total"], indent=1))
    for gid, c in out["per game"].items():
        print(gid, json.dumps(c))


if __name__ == "__main__":
    main()
