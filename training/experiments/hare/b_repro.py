"""Train detector B again as on 2026-12-05, whole or without one game: the rule is in PLAN.md.

    python -m training.experiments.hare.b_repro --tiles tiles.zip --pretrain rf-detr-small.pth \
        --recipe training_config.json --work DIR --out DIR [--without GAME_ID --boxes N]
"""

import argparse
import collections
import datetime as dt
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

PRETRAIN_SHA = "d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33"
TRAIN_BOXES, VALID_BOXES = 2585, 416
FLOOR_GB, RUN_GB = 60.0, 2.5
SETTINGS = {
    "epochs": 40,
    "batch_size": 4,
    "grad_accum_steps": 4,
    "lr": 1e-4,
    "early_stopping": True,
    "early_stopping_patience": 5,
    "early_stopping_min_delta": 0.001,
    "num_workers": 2,
    "seed": 20261230,  # every run of this series (lead, 2026-12-30); B had none
    "amp_dtype": "fp16",  # what B's "auto" resolved to on its GTX 1060
    "checkpoint_interval": 1000,  # disk only: no periodic checkpoints
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def prepare(zip_path: Path, tiles: Path, without: str | None, boxes: int) -> dict:
    """Unpack the builder's tiles and, for a reference run, take one game's tiles out of training."""
    if tiles.exists():
        shutil.rmtree(tiles)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tiles)
    counts = {}
    for split, expected in (("train", TRAIN_BOXES), ("valid", VALID_BOXES)):
        path = tiles / split / "_annotations.coco.json"
        coco = json.loads(path.read_bytes())
        if len(coco["annotations"]) != expected:
            raise SystemExit(f"refused: {split} has not {expected} boxes")
        if split == "train" and without:
            out = {
                i["id"]
                for i in coco["images"]
                if re.match(r"(.*)_\d+_\d+_\d+\.jpg$", i["file_name"]).group(1)
                == without
            }
            kept = [a for a in coco["annotations"] if a["image_id"] not in out]
            if len(coco["annotations"]) - len(kept) != boxes:
                raise SystemExit(f"refused: {without} has not {boxes} boxes")
            coco["images"] = [i for i in coco["images"] if i["id"] not in out]
            coco["annotations"] = kept
            path.write_text(json.dumps(coco))
        counts[split] = {
            "images": len(coco["images"]),
            "boxes": len(coco["annotations"]),
        }
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("--tiles", "--pretrain", "--recipe", "--work", "--out"):
        ap.add_argument(name, type=Path, required=True)
    ap.add_argument("--without")
    ap.add_argument("--boxes", type=int, default=0)
    a = ap.parse_args(argv)
    if (a.out / "done.json").exists():
        print("done already")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(a.out).free / 2**30
    if free < FLOOR_GB + RUN_GB:
        raise SystemExit(
            f"refused: {free:.1f} GB free, a run needs {FLOOR_GB + RUN_GB}"
        )
    if sha256(a.pretrain) != PRETRAIN_SHA:
        raise SystemExit("refused: not the pretrain file B started from")
    tiles = a.work / "tiles"
    counts = prepare(a.tiles, tiles, a.without, a.boxes)
    print(counts, flush=True)

    import rfdetr  # noqa: PLC0415

    kw = SETTINGS | {
        "dataset_dir": str(tiles),
        "output_dir": str(a.out),
        "device": "cuda",
    }
    if (a.out / "last.ckpt").exists():
        kw["resume"] = str(a.out / "last.ckpt")
    started = dt.datetime.now(dt.UTC)
    rfdetr.RFDETRSmall(pretrain_weights=str(a.pretrain), device="cuda").train(**kw)

    best = a.out / "checkpoint_best_ema.pth"
    mine = json.loads((a.out / "training_config.json").read_bytes())
    theirs = json.loads(a.recipe.read_bytes())
    differs = {
        f"{part}.{k}": [theirs[part].get(k), mine[part].get(k)]
        for part in ("train_config", "model_config")
        for k in sorted(set(theirs[part]) | set(mine[part]))
        if theirs[part].get(k) != mine[part].get(k)
    }
    epochs = collections.defaultdict(dict)
    with (a.out / "metrics.csv").open() as f:
        import csv  # noqa: PLC0415

        for row in csv.DictReader(f):
            if row.get("val/ema_mAP_50_95"):
                epochs[int(row["epoch"])] = float(row["val/ema_mAP_50_95"])
    done = {
        "file": best.name,
        "sha256": sha256(best),
        "without": a.without,
        "counts": counts,
        "last_epoch": max(epochs),
        "best_epoch": max(epochs, key=epochs.get),
        "best_val_ema_map_50_95": max(epochs.values()),
        "differs_from_b": differs,
        "started_utc": started.isoformat(),
        "seconds": round((dt.datetime.now(dt.UTC) - started).total_seconds()),
    }
    (a.out / "done.json").write_text(json.dumps(done, indent=1))
    shutil.rmtree(tiles)
    for p in [
        *a.out.glob("*.ckpt"),
        a.out / "checkpoint_best_total.pth",
        a.out / "last_ema.pth",
    ]:
        p.unlink(missing_ok=True)
    print(json.dumps(done, indent=1))


if __name__ == "__main__":
    main()
