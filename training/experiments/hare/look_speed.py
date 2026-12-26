"""Does searching many crops at once find the same as one by one, and how much faster is it?

Compares files of ``clip_finds`` made from the same looks. The first file is the reference. For every other
one: the seconds a look, the graphics memory, the looks whose first find changed, and the finds of
``SCORE`` or more without a partner (within ``PLACE`` px and ``CHANGE`` of the score) in the other file. A way
of searching is the same when no first find changed and every such find has its partner.

A first find that only changed places is a tie, counted apart and no change (2026-12-26, after two finds at 0.64769 and 0.64765 had been turned
by rounding): the first find of each file has its partner in the other one, and the two score within twice ``CHANGE``.

``--least-share 0.99`` is for a check inside a run: ``--score`` and ``--change`` say which finds count and how far a score may
move, this share of them needs a partner, the reference may hold only some of the other file's looks, and a difference stops the run.
So does a reference with fewer such finds than ``--least-finds``: a check of nothing must not pass.

A folder of ``field_score`` is taken as one file, with the finds at the marks of all its games.

Usage: python -m training.experiments.hare.look_speed --finds REFERENCE.json OTHER.json [...] --out FILE
       [--score 0.05 --change 0.01 --least-share 0.99]
"""

import argparse
import json
import math
from pathlib import Path

from training.experiments.hare import run_version

SCORE, PLACE, CHANGE = 0.2, 1.0, 0.005


def alike(p, q, change=CHANGE) -> bool:
    # a score that moved by exactly ``change`` counts as alike
    return math.dist(p[:2], q[:2]) <= PLACE and abs(p[2] - q[2]) <= change + 1e-9


def alone(rows, others, score=SCORE, change=CHANGE) -> int:
    """How many of the clear finds in ``rows`` have no partner in ``others``."""
    return sum(p[2] >= score and not any(alike(p, q, change) for q in others) for p in rows)  # fmt: skip


def turned(rows, others, change) -> bool:
    """Do both lists hold the two first finds, and only their order differs?"""
    return (
        bool(rows and others)
        and any(alike(rows[0], q, change) for q in others)
        and any(alike(others[0], p, change) for p in rows)
        and abs(rows[0][2] - others[0][2]) <= 2 * change + 1e-9
    )


def compare(before: dict, after: dict, score=SCORE, change=CHANGE, least=1.0) -> dict:
    if before.keys() != after.keys():
        raise SystemExit("refused: the files do not hold the same looks")
    first = ties = missing = clear = 0
    for t, rows in before.items():
        others = after[t]
        if bool(rows) != bool(others) or rows and not alike(rows[0], others[0], change):
            tie = turned(rows, others, change)
            ties, first = ties + tie, first + (not tie)
        missing += alone(rows, others, score, change) + alone(others, rows, score, change)  # fmt: skip
        clear += sum(p[2] >= score for p in [*rows, *others])
    share = 1 - missing / clear if clear else 1.0
    return {"looks": len(before), "first_find_changed": first, "first_finds_tied": ties, "finds": clear, "finds_without_partner": missing, "same": not first and share >= least}  # fmt: skip


def read(path: Path) -> dict:
    if not path.is_dir():
        return json.loads(path.read_bytes())
    total = json.loads((path / "total.json").read_bytes())
    games = {g: json.loads((path / f"{g}.json").read_bytes()) for g in sorted(total["games"])}  # fmt: skip
    frames = {f"{g} {r['t']}": r["hare"] for g, d in games.items() for r in d["rows"]}
    seconds = sum(d["seconds_per_frame"] * len(d["rows"]) for d in games.values())
    return {
        "source_sha256": f"{' '.join(games)}, {total.get('margin')} px",
        "onnx_sha256": total["onnx_sha256"],
        "batch": next(iter(games.values())).get("batch"),
        "seconds_per_look": seconds / len(frames),
        "frames": frames,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--finds", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--score", type=float, default=SCORE)
    ap.add_argument("--change", type=float, default=CHANGE)
    ap.add_argument("--least-share", type=float)
    ap.add_argument("--least-finds", type=int, default=500, help="with --least-share")
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    docs = [read(p) for p in a.finds]
    if len({(d["source_sha256"], d["onnx_sha256"]) for d in docs}) != 1:
        raise SystemExit("refused: the files are of different clips or models")
    looks = docs[0]["frames"]
    if a.least_share is not None:
        if not looks or any(looks.keys() - d["frames"].keys() for d in docs):
            raise SystemExit(
                "refused: no looks, or one that another file does not hold"
            )
        clear = sum(f[2] >= a.score for rows in looks.values() for f in rows)
        if clear < a.least_finds:
            raise SystemExit(
                f"refused: only {clear} finds of {a.score} or more to compare"
            )
        for d in docs:
            d["frames"] = {t: d["frames"][t] for t in looks}
    rule = (a.score, a.change, 1.0 if a.least_share is None else a.least_share)
    rows = []
    for path, doc in zip(a.finds, docs, strict=True):
        cost = {k: doc.get(k) for k in ("batch", "seconds_per_look", "seconds_per_look_by_part", "gpu_memory_mb")}  # fmt: skip
        rows.append({"file": path.stem, **cost, **compare(looks, doc["frames"], *rule)})  # fmt: skip
        rows[-1]["times_faster"] = docs[0]["seconds_per_look"] / doc["seconds_per_look"]
    a.out.write_text(json.dumps({"schema": "hare_look_speed/1", "version": version, "rows": rows}, indent=1))  # fmt: skip
    print(json.dumps(rows, indent=1))
    if a.least_share is not None and not all(r["same"] for r in rows):
        raise SystemExit("refused: the ways of searching do not find the same")


if __name__ == "__main__":
    main()
