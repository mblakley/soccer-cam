"""One control fold: B trained without one game, every epoch kept, scored and picked from.

The rule is in PLAN.md, 2026-12-30. Settings and tiles are ``b_repro``'s, with no early stop:
the 12-05 rule's checkpoint is read off the same run.

    python -m training.experiments.hare.b_fold --tiles tiles_link.zip --val val.zip \
        --pretrain rf-detr-small.pth --work DIR --out DIR --without GAME_ID --boxes N
"""

import argparse
import collections
import csv
import datetime as dt
import json
import shutil
import zipfile
from pathlib import Path

from training.experiments.hare import val_score
from training.experiments.hare.b_repro import (
    FLOOR_GB,
    PRETRAIN_SHA,
    SETTINGS,
    prepare,
    sha256,
)

RUN_GB = 7.5  # tiles, one resume file and forty epochs of 0.128 GB
EPOCH_GB = 0.13


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 2**30


def keep_every_epoch(folder: Path) -> None:
    """After the library's own checkpointing, write this epoch's EMA weights as it writes its best."""
    from rfdetr.training.callbacks.best_model import BestModelCallback  # noqa: PLC0415

    library = BestModelCallback.on_validation_end

    def on_validation_end(self, trainer, pl_module):
        library(self, trainer, pl_module)
        if free_gb(folder) < FLOOR_GB + EPOCH_GB:
            raise RuntimeError(f"refused: {free_gb(folder):.1f} GB free, at the floor")
        self._write_ema_checkpoint(
            trainer,
            pl_module,
            self._get_ema_model_state_dict(trainer, pl_module),
            folder / f"epoch_{trainer.current_epoch:02d}.pth",
        )

    BestModelCallback.on_validation_end = on_validation_end


def score(out: Path, val: Path, maps: dict[int, float]) -> list[dict]:
    import rfdetr  # noqa: PLC0415
    import torch  # noqa: PLC0415

    meta = json.loads((val / "meta.json").read_bytes())
    tiles = val_score.load_tiles(val / "images", meta)
    files = [out / "epochs" / f"epoch_{e:02d}.pth" for e in sorted(maps)]
    model = rfdetr.RFDETRSmall(pretrain_weights=str(files[0]), device="cuda")
    module = model.model.model.to("cuda").eval()
    rows = []
    for epoch, path in zip(sorted(maps), files, strict=True):
        state = torch.load(path, map_location="cuda", weights_only=False)["model"]
        module.load_state_dict(state)
        fig = val_score.figures(meta, val_score.outputs(module, tiles))
        rows.append(val_score.flat(epoch, maps[epoch], fig))
        print(json.dumps(rows[-1]), flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("--tiles", "--val", "--pretrain", "--work", "--out"):
        ap.add_argument(name, type=Path, required=True)
    ap.add_argument("--without", required=True)
    ap.add_argument("--boxes", type=int, required=True)
    a = ap.parse_args(argv)
    if (a.out / "done.json").exists():
        print("done already")
        return
    epochs_dir = a.out / "epochs"
    epochs_dir.mkdir(parents=True, exist_ok=True)
    have = sum(p.stat().st_size for p in a.out.rglob("*.p*")) / 2**30
    if free_gb(a.out) + have < FLOOR_GB + RUN_GB:
        raise SystemExit(
            f"refused: {free_gb(a.out):.1f} GB free, a fold needs {FLOOR_GB + RUN_GB}"
        )
    if sha256(a.pretrain) != PRETRAIN_SHA:
        raise SystemExit("refused: not the pretrain file B started from")
    val = a.work / "val"
    if val.exists():
        shutil.rmtree(val)
    with zipfile.ZipFile(a.val) as z:  # before training: no scoring, no fold
        z.extractall(val)
    tiles = a.work / "tiles"
    counts = prepare(a.tiles, tiles, a.without, a.boxes)
    print(counts, flush=True)

    import rfdetr  # noqa: PLC0415

    keep_every_epoch(epochs_dir)
    kw = SETTINGS | {
        "early_stopping": False,
        "dataset_dir": str(tiles),
        "output_dir": str(a.out),
        "device": "cuda",
    }
    if (a.out / "last.ckpt").exists():
        kw["resume"] = str(a.out / "last.ckpt")
    started = dt.datetime.now(dt.UTC)
    if not (epochs_dir / f"epoch_{SETTINGS['epochs'] - 1:02d}.pth").exists():
        rfdetr.RFDETRSmall(pretrain_weights=str(a.pretrain), device="cuda").train(**kw)

    maps = collections.OrderedDict()
    with (a.out / "metrics.csv").open() as f:
        for row in csv.DictReader(f):
            if row.get("val/ema_mAP_50_95"):
                maps[int(row["epoch"])] = float(row["val/ema_mAP_50_95"])
    if sorted(maps) != list(range(SETTINGS["epochs"])):
        raise SystemExit(f"refused: validation figures for epochs {sorted(maps)}")
    rows = score(a.out, val, maps)
    with (a.out / "epochs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    chosen = val_score.picks(rows)
    for name, pick in chosen.items():
        if pick["epoch"] is None:
            continue
        kept = a.out / f"{name}.pth"
        shutil.copyfile(epochs_dir / f"epoch_{pick['epoch']:02d}.pth", kept)
        pick |= {"file": kept.name, "sha256": sha256(kept)}
    done = {
        "without": a.without,
        "counts": counts,
        "picks": chosen,
        "started_utc": started.isoformat(),
        "seconds": round((dt.datetime.now(dt.UTC) - started).total_seconds()),
    }
    (a.out / "done.json").write_text(json.dumps(done, indent=1))
    shutil.rmtree(epochs_dir)
    shutil.rmtree(tiles)
    shutil.rmtree(val)
    for p in [*a.out.glob("*.ckpt"), *a.out.glob("checkpoint_best_*.pth")]:
        p.unlink()
    (a.out / "last_ema.pth").unlink(missing_ok=True)
    print(json.dumps(done, indent=1))


if __name__ == "__main__":
    main()
