"""The training data of arm A2 (PLAN.md, 2026-12-31): hard looks drawn more often and the finds above the ball
taught as not the ball, each in the place of an ordinary item of its kind.

``plan`` reads the searches and writes what is to be added; ``apply`` builds the data folder and selection.

    python -m training.experiments.hare.hard_arm plan --runs hard hard-p0a hard-p0b --data DIR \
        --selection set.json --out PACK
    python -m training.experiments.hare.hard_arm apply --pack PACK --data DIR --selection set.json \
        --out NEWDATA --out-selection NEW.json
"""

import argparse
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from training.experiments.hare.common import (  # fmt: skip
    active_ranges,
    depth_band,
    sha256_bytes,
    store_window,
)
from training.experiments.hare.hard_counts import (  # fmt: skip
    BLOCK_S,
    capped,
    merge_negatives,
    missed,
)
from training.experiments.hare.mine_finds import RADIUS, SIDE, STORE

EXTRA, BLOCK_CAP, SEED = 786, 6, 0


def shared(total: int, shares: list[float], rng) -> list[int]:
    """``total`` whole draws in proportion to ``shares``; the remainders go by size, ties at random."""
    exact = [total * s / sum(shares) for s in shares]
    out = [int(x) for x in exact]
    order = sorted(range(len(shares)), key=lambda i: (-round(exact[i] - out[i], 9), rng.random()))  # fmt: skip
    for i in order[: total - sum(out)]:
        out[i] += 1
    return out


def kept_rows(data: Path, selection: dict, gid: str) -> list[dict]:
    keep = set(selection["keep"][gid])
    with open(data / gid / "samples.jsonl") as fh:
        return [r for r in map(json.loads, fh) if r["i"] in keep]


def plan(a) -> None:
    man = json.loads((a.data / "manifest.json").read_bytes())
    selection = json.loads(a.selection.read_bytes())
    looks_out, negatives, facts = [], [], Counter()
    a.out.mkdir(parents=True)
    (a.out / "negatives").mkdir()
    for path in sorted(a.runs[0].glob("*.json")):
        gid = path.stem
        runs = [json.loads((r / path.name).read_bytes())["looks"] for r in a.runs]
        gj = json.loads(
            (Path(man["games"][gid]["game_dir"]) / "game.json").read_bytes()
        )
        halves, fps = active_ranges(gj), float(gj["segments"][0]["fps"])
        size = (int(gj["segments"][0]["w"]), int(gj["segments"][0]["h"]))
        polygon = np.asarray(gj["field_polygon"], np.float32)

        def block_of(t, halves=halves, fps=fps):
            half = next(n for n, (lo, hi) in enumerate(halves) if lo <= t < hi)
            return half, int((t - halves[half][0]) / (BLOCK_S * fps))

        positives = {r["t"] for r in kept_rows(a.data, selection, gid) if r["kind"] == "ball"}  # fmt: skip
        union, by_t, ranks = [], {}, {}
        for looks in zip(*runs, strict=True):
            t = looks[0]["t"]
            by = [(r, x) for r, x in zip(a.runs, looks, strict=True) if missed(x)]
            facts["looks"] += 1
            facts["looks more than 8 frames from any training positive"] += not looks[0]["seen"]  # fmt: skip
            facts["looks with no training positive at their frame"] += (
                t not in positives
            )
            facts["of those, missed by any run"] += bool(by) and t not in positives
            if by:
                union.append(t)
                by_t[t], ranks[t] = by, [x["rank"] for x in looks]
        found, where = [], {}
        for t in capped(union, block_of, BLOCK_CAP, random.Random(SEED)):
            looks_out.append({"game": gid, "t": t, "share": len(by_t[t]) / len(a.runs), "ranks": ranks[t]})  # fmt: skip
            if t not in positives:
                raise SystemExit(f"refused: a kept look of {gid} is no training positive")  # fmt: skip
            for folder, x in by_t[t]:
                if not x["rank"]:
                    continue
                for n, neg in enumerate(x["negatives"]):
                    key = (t, *neg["at"])
                    found.append(key)
                    where.setdefault(key, (folder / gid / f"t{t}n{n}.npz", neg, x))
        for key in merge_negatives(found):
            source, neg, x = where[key]
            (nx, ny), (x0, y0) = neg["at"], neg["window"]
            px, py = store_window(nx, ny, *size, SIDE)
            name = f"{len(negatives)}.npz"
            shutil.copyfile(source, a.out / "negatives" / name)
            negatives.append({
                "game": gid, "file": name, "role": "train", "clip": None, "t": key[0], "seg": x["seg"], "f": x["f"],
                "frame_wh": list(size), "band": depth_band(ny, polygon), "kind": "empty", "window": [x0, y0],
                "ball_store": None, "d_px": None, "taught": [px - x0, py - y0, px + SIDE - x0, py + SIDE - y0],
                "around": [round(nx - x0, 2), round(ny - y0, 2)], "label": "outranked the ball", "score": neg["score"],
            })  # fmt: skip
    rng = random.Random(SEED)
    for look, n in zip(looks_out, shared(EXTRA, [x["share"] for x in looks_out], rng), strict=True):  # fmt: skip
        look["extra"] = n
    facts["kept looks"], facts["extra positive draws"] = len(looks_out), sum(x["extra"] for x in looks_out)  # fmt: skip
    facts["negatives"] = len(negatives)
    out = {"schema": "hare_hard_arm/1", "store": STORE, "radius": RADIUS, "seed": SEED, "selection_sha256": sha256_bytes(a.selection.read_bytes()), "facts": dict(facts), "looks": looks_out, "negatives": negatives}  # fmt: skip
    (a.out / "plan.json").write_text(json.dumps(out))
    print(json.dumps(out["facts"], indent=1))


def apply(a) -> None:
    pack = json.loads((a.pack / "plan.json").read_bytes())
    raw = (a.data / "manifest.json").read_bytes()
    man, selection = json.loads(raw), json.loads(a.selection.read_bytes())
    if pack["selection_sha256"] != sha256_bytes(a.selection.read_bytes()) or selection["dataset_manifest_sha256"] != sha256_bytes(raw):  # fmt: skip
        raise SystemExit("refused: another selection or data folder than the plan was made from")  # fmt: skip
    if (man["spec"]["store"], man["spec"]["radius"]) != (pack["store"], pack["radius"]):
        raise SystemExit("refused: the data was cut with other windows")
    if a.out.exists() or a.out_selection.exists():
        raise SystemExit("refused: the output exists")
    again = selection.get("again") or {}
    rows = {g: kept_rows(a.data, selection, g) for g in selection["keep"]}
    before = sum(map(len, rows.values())) + sum(sum(m.values()) for m in again.values())

    taken, hard = {}, set()
    for look in pack["looks"]:
        gid = look["game"]
        sample = min(r["i"] for r in rows[gid] if r["kind"] == "ball" and r["t"] == look["t"])  # fmt: skip
        hard.add((gid, sample))
        if look["extra"]:
            taken.setdefault(gid, {})[str(sample)] = look["extra"]
    busy = hard | {(g, int(i)) for g, m in again.items() for i in m}
    rng = random.Random(pack["seed"])
    positives = [(g, r["i"]) for g in sorted(rows) for r in rows[g] if r["kind"] == "ball" and (g, r["i"]) not in busy]  # fmt: skip
    empties = [(g, r["i"]) for g in sorted(rows) for r in rows[g] if r["kind"] != "ball" and not r.get("taught") and (g, r["i"]) not in busy]  # fmt: skip
    out_of = set(rng.sample(positives, sum(x["extra"] for x in pack["looks"])))
    out_of |= set(rng.sample(empties, len(pack["negatives"])))

    for gid, info in man["games"].items():
        into, old = a.out / gid, a.data / gid
        (into / "samples").mkdir(parents=True)
        for f in (old / "samples").iterdir():
            os.link(f, into / "samples" / f.name)
        text = (old / "samples.jsonl").read_bytes()
        if sha256_bytes(text) != info["samples_jsonl_sha256"]:
            raise SystemExit(f"refused: the sample list of {gid} changed")
        mine = [r for r in pack["negatives"] if r["game"] == gid]
        n = max((json.loads(line)["i"] for line in text.splitlines()), default=-1) + 1
        if gid in selection["keep"]:
            selection["keep"][gid] = [i for i in selection["keep"][gid] if (gid, i) not in out_of]  # fmt: skip
        for r in mine:
            os.link(a.pack / "negatives" / r["file"], into / "samples" / f"{n}.npz")
            text += (json.dumps({k: v for k, v in r.items() if k != "file"} | {"i": n}) + "\n").encode()  # fmt: skip
            selection["keep"][gid].append(n)
            n += 1
        (into / "samples.jsonl").write_bytes(text)
        info |= {"samples_jsonl_sha256": sha256_bytes(text), "samples": info["samples"] + len(mine), "empties": info["empties"] + len(mine)}  # fmt: skip
        (into / "DONE").write_text(json.dumps(info, indent=1))
    for gid, extra in taken.items():
        merged = again.setdefault(gid, {})
        for i, k in extra.items():
            merged[i] = merged.get(i, 0) + k
    selection["again"] = again
    after = sum(map(len, selection["keep"].values())) + sum(sum(m.values()) for m in again.values())  # fmt: skip
    if after != before:
        raise SystemExit(f"refused: {after} draws an epoch, the baseline has {before}")
    man["hard_arm"] = {"plan_sha256": sha256_bytes((a.pack / "plan.json").read_bytes()), "from_manifest_sha256": sha256_bytes(raw)}  # fmt: skip
    new_raw = json.dumps(man, indent=1).encode()
    (a.out / "manifest.json").write_bytes(new_raw)
    selection["dataset_manifest_sha256"] = sha256_bytes(new_raw)
    a.out_selection.write_text(json.dumps(selection))
    print(f"draws an epoch {after} (baseline {before}); ordinary taken out {len(out_of)}; looks drawn more {sum(map(len, taken.values()))}")  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    q = sub.add_parser("apply")
    q.add_argument("--pack", type=Path, required=True)
    q.add_argument("--out-selection", type=Path, required=True)
    for s in (p, q):
        for name in ("data", "selection", "out"):
            s.add_argument(f"--{name}", type=Path, required=True)
    a = ap.parse_args(argv)
    plan(a) if a.step == "plan" else apply(a)


if __name__ == "__main__":
    main()
