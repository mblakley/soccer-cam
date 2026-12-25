"""Does searching many crops at once find the same as one by one, and how much faster is it?

Compares files of ``clip_finds`` made from the same looks. The first file is the reference. For every other
one: the seconds a look, the graphics memory, the looks whose first find changed, and the finds of
``SCORE`` or more without a partner (within ``PLACE`` px and ``CHANGE`` of the score) in the other file. A way
of searching is the same when no first find changed and every such find has its partner.

Usage: python -m training.experiments.hare.look_speed --finds REFERENCE.json OTHER.json [...] --out FILE
"""

import argparse
import json
import math
from pathlib import Path

from training.experiments.hare import run_version

SCORE, PLACE, CHANGE = 0.2, 1.0, 0.005


def alike(p, q) -> bool:
    return math.dist(p[:2], q[:2]) <= PLACE and abs(p[2] - q[2]) <= CHANGE


def alone(rows, others) -> int:
    """How many of the clear finds in ``rows`` have no partner in ``others``."""
    return sum(p[2] >= SCORE and not any(alike(p, q) for q in others) for p in rows)


def compare(before: dict, after: dict) -> dict:
    if before.keys() != after.keys():
        raise SystemExit("refused: the files do not hold the same looks")
    first = missing = 0
    for t, rows in before.items():
        others = after[t]
        first += bool(rows) != bool(others) or bool(rows) and not alike(rows[0], others[0])  # fmt: skip
        missing += alone(rows, others) + alone(others, rows)
    return {"looks": len(before), "first_find_changed": first, "finds_without_partner": missing, "same": not first and not missing}  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--finds", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    docs = [json.loads(p.read_bytes()) for p in a.finds]
    if len({(d["source_sha256"], d["onnx_sha256"]) for d in docs}) != 1:
        raise SystemExit("refused: the files are of different clips or models")
    rows = []
    for path, doc in zip(a.finds, docs, strict=True):
        cost = {k: doc.get(k) for k in ("batch", "seconds_per_look", "seconds_per_look_by_part", "gpu_memory_mb")}  # fmt: skip
        rows.append({"file": path.stem, **cost, **compare(docs[0]["frames"], doc["frames"])})  # fmt: skip
        rows[-1]["times_faster"] = docs[0]["seconds_per_look"] / doc["seconds_per_look"]
    a.out.write_text(json.dumps({"schema": "hare_look_speed/1", "version": version, "rows": rows}, indent=1))  # fmt: skip
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
