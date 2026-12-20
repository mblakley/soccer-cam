"""When the hare misses a labelled ball, does the tortoise (the full-field detector) have it?

Joins the detector's *stored* full-game rows (``b_person_rows/1``: per frame, ``[x, y, score, ..]``
as fractions of the frame) with each hare run's result on the dataset's test labels; nothing is
decoded and the detector is not run again. "Found" means within ``--hit`` px of the human label:
the detector's top-scored candidate, and any of its candidates, are both reported, with the
number of candidates per frame (a long candidate list makes "any" easy).
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from training.experiments.hare.common import decode_top
from training.experiments.hare.train import Crops, load_items


def stored_rows(pattern):
    rows, size, shas = {}, None, set()
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"refused: no stored rows match {pattern}")
    for path in files:
        doc = json.loads(Path(path).read_bytes())
        if doc["schema"] != "b_person_rows/1":
            raise SystemExit(f"refused: {path} is {doc['schema']}")
        rows.update(zip(doc["frames"], doc["balls"], strict=True))
        size = (doc["width"], doc["height"])
        shas.add(doc["b_sha256"])
    return rows, size, sorted(shas)


def hare_errors(root, run, items):
    import onnxruntime as ort  # noqa: PLC0415

    spec = json.loads((run / "manifest.json").read_bytes())["input"]
    session = ort.InferenceSession(
        str(run / "hare.onnx"), providers=["CPUExecutionProvider"]
    )
    errors = []
    loader = torch.utils.data.DataLoader(Crops(root, items, spec, False, 1234), 16)
    for x, *_, bc in loader:
        heat, offset, _ = session.run(
            ["heat", "offset", "ball_present"], {"crops": x.numpy()}
        )
        for k, ball in enumerate(bc.numpy()):
            px, py, _score = decode_top(heat[k, 0], offset[k])
            errors.append(float(np.hypot(px - ball[0], py - ball[1])))
    return errors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--rows", required=True, nargs="+", help="GAME_ID=glob")
    ap.add_argument("--runs", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hit", type=float, default=15.0)
    a = ap.parse_args(argv)
    root = Path(a.data)
    _, items = load_items(root, "test")
    games = dict(spec.split("=", 1) for spec in a.rows)
    stored = {gid: stored_rows(pattern) for gid, pattern in games.items()}
    result = {"hit_px": a.hit, "detector_sha256": {g: s[2] for g, s in stored.items()}}
    for run in map(Path, a.runs):
        if not (run / "scores_test.json").exists():
            print(f"{run.name}: not finished, skipped", flush=True)
            continue
        table = {}
        for it, err in zip(items, hare_errors(root, run, items), strict=True):
            if it.get("ball_store") is None or it["game"] not in stored:
                continue
            rows, (width, height), _ = stored[it["game"]]
            x, y = (w + b for w, b in zip(it["window"], it["ball_store"], strict=True))
            cands = rows[it["t"]]  # a missing labelled frame must stop the run
            near = [
                np.hypot(c[0] * width - x, c[1] * height - y) <= a.hit for c in cands
            ]
            best = max(range(len(cands)), key=lambda k: cands[k][2], default=None)
            top1 = best is not None and bool(near[best])
            c = table.setdefault(
                it["game"], {"hit": [0, 0, 0], "miss": [0, 0, 0], "cands": []}
            )
            row = c["hit" if err <= a.hit else "miss"]
            for k, v in enumerate((1, top1, any(near))):
                row[k] += int(v)
            c["cands"].append(len(cands))
        result[run.name] = {}
        for gid, c in table.items():
            entry = {
                "labels": c["hit"][0] + c["miss"][0],
                "hare_hit": c["hit"][0],
                "tortoise_top1": c["hit"][1] + c["miss"][1],
                "tortoise_any": c["hit"][2] + c["miss"][2],
                "hare_missed": c["miss"][0],
                "tortoise_top1_on_hare_miss": c["miss"][1],
                "tortoise_any_on_hare_miss": c["miss"][2],
                "candidates_per_frame_median": float(np.median(c["cands"])),
            }
            result[run.name][gid] = entry
            print(run.name, gid[6:34], entry, flush=True)
    Path(a.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
