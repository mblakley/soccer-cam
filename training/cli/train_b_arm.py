"""Train one arm of EXP-HYB-07: RF-DETR Small on a COCO tile set with detector B's own recipe.

The recipe is B's ``training_config.json`` (run ``B_conv``), pinned by sha256. Every train setting
and the model config are B's, except:

- ``dataset_dir`` and ``output_dir``: the arm's;
- ``epochs`` 19 with early stopping off: a fixed length, so no checkpoint is chosen on a validation
  game. The result is the EMA weights at the end (``last_ema.pth``). B's managed "step" schedule
  drops the learning rate only after ``lr_drop`` (100) epochs, and warmup is 0, so 19 epochs follow
  B's first 19 exactly in schedule (B's best EMA came at its 19th epoch);
- ``seed`` 0 (B's was unset);
- the pretrain weights: the given file, pinned by sha256, in place of B's machine path;
- precision: ``amp_dtype`` stays B's "auto", which resolves per GPU (bf16 on Ampere and newer,
  fp16 before; B ran fp16 on a GTX 1060); rfdetr sets float32 matmul precision "high" (TF32 on
  Ampere) when imported. Before training, the pretrained model's outputs on 16 train tiles under
  that autocast dtype and TF32 are compared with plain fp32 (TF32 off); the run stops unless every
  query scoring at least 0.1 in fp32 agrees within 0.02 in score and 1 px (at 512 px) in box.
  On a CPU the run is plain fp32 and the check does not apply.

If ``<out>/last.ckpt`` exists, training resumes from it (the GPU queue's guard can stop a job).
``<out>/hyb07_run.json`` records the provenance at the start and the result at the end.

    python -m training.cli.train_b_arm --recipe training_config.json --recipe-sha256 <hex> \\
        --pretrain rf-detr-small.pth --pretrain-sha256 <hex> --dataset <arm dir> --out <run dir>
"""

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path

from training.cli.ball_box_measure import code_revision

EPOCHS = 19
SEED = 0
CHECK_TILES = 16
CHECK_MIN_SCORE = 0.1
CHECK_SCORE_TOL = 0.02
CHECK_BOX_TOL_PX = 1.0
# keys of the recipe's train config that the arm sets itself
OVERRIDES = ("dataset_dir", "output_dir", "epochs", "early_stopping", "seed", "resume")
# model config keys allowed to differ from the recipe's
MODEL_FREE = ("pretrain_weights", "device")
# set by training from the dataset (the pretrained model has COCO's classes): checked after training
SET_BY_TRAINING = ("num_classes", "model_name")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_kwargs(
    recipe: dict, dataset: Path, out: Path, resume: Path | None, cpu: bool
) -> dict:
    """B's train settings with the arm's overrides (see the module doc)."""
    kw = {k: v for k, v in recipe["train_config"].items() if k not in OVERRIDES}
    kw.update(
        dataset_dir=str(dataset),
        output_dir=str(out),
        epochs=EPOCHS,
        early_stopping=False,
        seed=SEED,
        resume=str(resume) if resume else None,
    )
    if cpu:
        kw["amp_dtype"] = None
    return kw


def check_model_config(model, recipe: dict, free=MODEL_FREE) -> None:
    got = model.model_config.model_dump()
    want = recipe["model_config"]
    diff = {
        k: (got.get(k), v) for k, v in want.items() if k not in free and got.get(k) != v
    }
    if diff:
        raise SystemExit(f"model config differs from the recipe: {diff}")


def precision_check(model, dataset: Path, device: str) -> dict:
    """Pretrained outputs under the run's autocast dtype + TF32 against fp32 (TF32 off)."""
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    coco = json.loads((dataset / "train" / "_annotations.coco.json").read_bytes())
    with_ball = sorted({a["image_id"] for a in coco["annotations"]})[:CHECK_TILES]
    names = {im["id"]: im["file_name"] for im in coco["images"]}
    res = model.model_config.resolution
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    batch = []
    for i in with_ball:
        bgr = cv2.imread(str(dataset / "train" / names[i]), cv2.IMREAD_COLOR)
        rgb = cv2.resize(bgr, (res, res), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        batch.append(((rgb.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1))
    x = torch.from_numpy(np.stack(batch)).to(device)
    net = model.model.model.eval()
    amp = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported(including_emulation=False)
        else torch.float16
    )
    matmul, cudnn = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    try:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        with torch.no_grad():
            ref = net(x)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        with torch.no_grad(), torch.autocast("cuda", dtype=amp):
            fast = net(x)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = (
            matmul,
            cudnn,
        )
    s_ref = ref["pred_logits"].float().sigmoid().amax(-1)
    s_fast = fast["pred_logits"].float().sigmoid().amax(-1)
    keep = s_ref >= CHECK_MIN_SCORE
    if int(keep.sum()) == 0:
        raise SystemExit(
            "precision check: no query scores >= 0.1 in fp32; nothing to compare"
        )
    d_score = float((s_ref - s_fast).abs()[keep].max())
    d_box = float(
        ((ref["pred_boxes"].float() - fast["pred_boxes"].float()).abs() * res)
        .amax(-1)[keep]
        .max()
    )
    out = {
        "autocast_dtype": str(amp).replace("torch.", ""),
        "tf32": True,
        "tiles": len(batch),
        "queries_compared": int(keep.sum()),
        "max_score_diff": round(d_score, 5),
        "max_box_diff_px": round(d_box, 4),
        "tolerance": {
            "score": CHECK_SCORE_TOL,
            "box_px": CHECK_BOX_TOL_PX,
            "min_score": CHECK_MIN_SCORE,
        },
        "pass": d_score <= CHECK_SCORE_TOL and d_box <= CHECK_BOX_TOL_PX,
    }
    net.train()
    return out


def coco_digests(dataset: Path) -> dict:
    return {
        s: sha256_file(dataset / s / "_annotations.coco.json")
        for s in ("train", "valid", "test")
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--recipe-sha256", required=True)
    p.add_argument("--pretrain", type=Path, required=True)
    p.add_argument("--pretrain-sha256", required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument(
        "--dataset-train-sha256", required=True, help="the arm's train annotation file"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    # rfdetr's progress tables are unicode; a job's redirected cp1252 stdout cannot encode them
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    for path, want in ((a.recipe, a.recipe_sha256), (a.pretrain, a.pretrain_sha256)):
        got = sha256_file(path)
        if got != want.lower():
            raise SystemExit(f"{path}: sha256 {got} is not the pinned {want}")
    digests = coco_digests(a.dataset)
    if digests["train"] != a.dataset_train_sha256.lower():
        raise SystemExit(
            f"train annotations sha256 {digests['train']} is not the pinned one"
        )
    recipe = json.loads(a.recipe.read_bytes())
    if recipe.get("model_config_type") != "RFDETRSmallConfig":
        raise SystemExit("the recipe is not an RF-DETR Small run")

    import rfdetr  # noqa: PLC0415
    import torch  # noqa: PLC0415

    cpu = a.device == "cpu"
    a.out.mkdir(parents=True, exist_ok=True)
    resume = a.out / "last.ckpt"
    resume = resume if resume.exists() else None
    model = rfdetr.RFDETRSmall(
        device=a.device,
        resolution=recipe["model_config"]["resolution"],
        pretrain_weights=str(a.pretrain),
    )
    check_model_config(model, recipe, MODEL_FREE + SET_BY_TRAINING)
    prov_path = a.out / "hyb07_run.json"
    prov = json.loads(prov_path.read_bytes()) if prov_path.exists() else {"starts": []}
    if cpu:
        check = {"applies": False, "reason": "cpu run is plain fp32"}
    else:
        check = precision_check(model, a.dataset, a.device)
        if not check["pass"]:
            prov_path.write_text(
                json.dumps({**prov, "precision_check_failed": check}, indent=1)
            )
            raise SystemExit(f"precision check failed: {check}")
    kw = train_kwargs(recipe, a.dataset, a.out, resume, cpu)
    prov.update(
        experiment="EXP-HYB-07",
        recipe_source={
            "path": str(a.recipe),
            "sha256": a.recipe_sha256.lower(),
            "run": "B_conv",
        },
        pretrain={"path": str(a.pretrain), "sha256": a.pretrain_sha256.lower()},
        dataset={"dir": str(a.dataset), "coco_sha256": digests},
        code_revision=code_revision(),
        overrides={k: kw[k] for k in OVERRIDES if k != "resume"}
        | ({"amp_dtype": None} if cpu else {}),
        versions={
            p: importlib.metadata.version(p)
            for p in ("rfdetr", "torch", "pytorch-lightning")
        },
        gpu=None if cpu else torch.cuda.get_device_name(0),
    )
    prov["starts"].append(
        {
            "utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "resume": str(resume) if resume else None,
            "precision_check": check,
            "machine": os.environ.get("COMPUTERNAME"),
        }
    )
    prov_path.write_text(json.dumps(prov, indent=1))
    print(json.dumps(prov, indent=1), flush=True)

    model.train(**kw)
    check_model_config(model, recipe)

    ema = a.out / "last_ema.pth"
    if not ema.exists():
        raise SystemExit(f"training ended without {ema}")
    ck = torch.load(ema, map_location="cpu", weights_only=False)
    epoch = ck.get("epoch") if isinstance(ck, dict) else None
    if epoch is not None and int(epoch) != EPOCHS - 1:
        raise SystemExit(f"{ema} is from epoch {epoch}, not the last ({EPOCHS - 1})")
    prov["result"] = {
        "utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "weights": str(ema),
        "weights_sha256": sha256_file(ema),
        "epoch": epoch,
    }
    prov_path.write_text(json.dumps(prov, indent=1))
    print(json.dumps(prov["result"], indent=1), flush=True)


if __name__ == "__main__":
    main()
