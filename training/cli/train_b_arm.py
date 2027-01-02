"""Train one arm of EXP-HYB-07: RF-DETR Small on a COCO tile set with detector B's own recipe.

The recipe is B's ``training_config.json`` (run ``B_conv``), pinned by sha256. Every train setting
and the model config are B's, except:

- ``dataset_dir`` and ``output_dir``: the arm's;
- ``epochs`` 19 with early stopping off: a fixed length, so no checkpoint is chosen on a validation
  game. The result is the EMA weights at the end (``last_ema.pth``, stamped epoch 19 by rfdetr).
  B's managed "step" schedule drops the learning rate only after ``lr_drop`` (100, rfdetr's
  default; the recipe sets none) epochs, and warmup is 0, so 19 epochs follow B's first 19 in
  schedule (B's best EMA came at its 19th epoch). The run stops unless the recipe holds this
  (:func:`check_recipe`);
- ``seed`` 0 (B's was unset; ``--seed`` sets another for the spread reruns);
- the pretrain weights: the given file, pinned by sha256, in place of B's machine path;
- precision: ``amp_dtype`` "fp16", the dtype B itself trained in (its "auto" resolved to fp16 on a
  GTX 1060; on Ampere "auto" would pick bf16, which on the check below moves scores up to 0.07 and
  boxes up to 10 px). rfdetr sets float32 matmul precision "high" (TF32 on Ampere) when imported.
  Before training, the pretrained model's outputs on 16 train tiles under fp16 autocast and TF32 are
  compared with plain fp32 (TF32 off). RF-DETR picks its decoder queries by top-k over encoder
  proposals, so query i is not the same object in two runs: each fp32 detection scoring at least
  0.3 is paired with the fp16 detection of highest IoU, and the run stops unless every pair agrees
  within 0.03 in score and 2 px (at 512 px) in box. On a CPU the run is plain fp32 and the check
  does not apply.

If ``<out>/last.ckpt`` exists, training resumes from it (the GPU queue's guard can stop a job): the
optimizer, schedule, EMA and epoch come back, the random streams do not (rfdetr seeds again at
each start, so a resumed arm's later epochs draw as from a fresh start). A run directory is only
re-entered by the same recipe, pretrain and data. The precision check runs on the pretrained model,
forward only.
The end EMA weights are exported to a portable fp32 ONNX (``<out>/arm.onnx``, rfdetr's exporter, as
B.onnx was made) after checking the loaded model holds exactly the stored EMA tensors, and checked
against the same weights in PyTorch fp32 on CPU (scores within 1e-3, boxes within 0.1 px). ``<out>/hyb07_run.json`` records the provenance at each start, the result
and the export; a re-run skips the steps it records as done.

    python -m training.cli.train_b_arm --recipe training_config.json --recipe-sha256 <hex> \\
        --pretrain rf-detr-small.pth --pretrain-sha256 <hex> --dataset <arm dir> --out <run dir>
"""

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import sys
from pathlib import Path

from training.cli.ball_box_measure import code_revision
from training.data_prep import game_use

EPOCHS = 19
SEED = 0
CHECK_TILES = 16
CHECK_MIN_SCORE = 0.3
CHECK_SCORE_TOL = 0.03
CHECK_BOX_TOL_PX = 2.0
AMP_DTYPE = "fp16"  # B's own training dtype (see the module doc)
PARITY_TILES = 4
PARITY_SCORE_TOL = 1e-3
PARITY_BOX_TOL_PX = 0.1
PARITY_MIN_SCORE = 0.05
LR_DROP_DEFAULT = (
    100  # rfdetr 1.12.1's managed "step" schedule when lr_scheduler_kwargs has none
)
# keys of the recipe's train config that the arm sets itself
OVERRIDES = (
    "dataset_dir",
    "output_dir",
    "epochs",
    "early_stopping",
    "seed",
    "resume",
    "amp_dtype",
)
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
    recipe: dict,
    dataset: Path,
    out: Path,
    resume: Path | None,
    cpu: bool,
    seed: int = SEED,
) -> dict:
    """B's train settings with the arm's overrides (see the module doc)."""
    kw = {k: v for k, v in recipe["train_config"].items() if k not in OVERRIDES}
    kw.update(
        dataset_dir=str(dataset),
        output_dir=str(out),
        epochs=EPOCHS,
        early_stopping=False,
        seed=seed,
        resume=str(resume) if resume else None,
    )
    kw["amp_dtype"] = None if cpu else AMP_DTYPE
    return kw


def matched_diffs(ref_s, ref_b, s, b, floor: float, res: int):
    """Per reference detection scoring at least ``floor``: |score diff| and max |box coord diff| in
    px against the other output's detection (score >= 0.05) of highest IoU on the same tile. Arrays are
    numpy: scores (tiles, queries), boxes (tiles, queries, 4) as cx, cy, w, h in [0, 1]."""
    import numpy as np  # noqa: PLC0415

    def xyxy(v):
        return np.concatenate(
            [v[..., :2] - v[..., 2:] / 2, v[..., :2] + v[..., 2:] / 2], -1
        )

    d_s, d_b = [], []
    for t in range(len(ref_s)):
        a, o = xyxy(ref_b[t]), xyxy(b[t])
        area_o = np.prod(o[:, 2:] - o[:, :2], -1)
        for q in np.flatnonzero(ref_s[t] >= floor):
            inter = np.prod(
                np.clip(
                    np.minimum(a[q, 2:], o[:, 2:]) - np.maximum(a[q, :2], o[:, :2]),
                    0,
                    None,
                ),
                -1,
            )
            iou = inter / (np.prod(a[q, 2:] - a[q, :2]) + area_o - inter + 1e-9)
            j = int(np.argmax(np.where(s[t] >= 0.05, iou, -1.0)))
            d_s.append(abs(float(ref_s[t, q]) - float(s[t, j])))
            d_b.append(float(np.abs(ref_b[t, q] - b[t, j]).max()) * res)
    return d_s, d_b


def check_recipe(recipe: dict, train_fields) -> None:
    """Stop unless the recipe holds what the arm relies on: a managed "step" schedule whose drop
    comes after the arm's last epoch, no warmup, ``last.ckpt`` written each epoch (resume needs it:
    rfdetr skips it when ``checkpoint_interval`` is 1), and every train setting of the installed
    rfdetr given (a missing one would silently take this version's default)."""
    tc = recipe["train_config"]
    drop = int((tc.get("lr_scheduler_kwargs") or {}).get("lr_drop", LR_DROP_DEFAULT))
    problems = []
    if tc.get("lr_scheduler") != "step" or drop <= EPOCHS:
        problems.append(f"schedule {tc.get('lr_scheduler')!r} drops at epoch {drop}")
    if tc.get("warmup_epochs"):
        problems.append(f"warmup_epochs {tc['warmup_epochs']}")
    if tc.get("checkpoint_interval") == 1:
        problems.append("checkpoint_interval 1 writes no last.ckpt to resume from")
    missing = sorted(set(train_fields) - set(tc) - set(OVERRIDES))
    if missing:
        problems.append(f"train settings not in the recipe: {missing}")
    if problems:
        raise SystemExit(f"the recipe does not fit this arm: {problems}")


def check_same_run(
    prov: dict, recipe_sha: str, pretrain_sha: str, digests: dict, seed: int = SEED
) -> None:
    """A run directory resumed or re-entered must be this arm's: same recipe, pretrain, data and seed."""
    if not prov.get("recipe_source"):
        return
    was = (
        prov["recipe_source"]["sha256"],
        prov["pretrain"]["sha256"],
        prov["dataset"]["coco_sha256"],
        prov.get("overrides", {}).get("seed", SEED),
    )
    if was != (recipe_sha, pretrain_sha, digests, seed):
        raise SystemExit(
            f"{prov.get('dataset', {}).get('dir')}: the run directory is another run's"
        )


def check_end_ema(ck) -> int:
    """The end EMA must be the end of the arm's last epoch. rfdetr stamps ``last_ema.pth`` in
    ``on_fit_end`` with Lightning's epoch counter, which by then counts the finished epochs."""
    epoch = ck.get("epoch") if isinstance(ck, dict) else None
    if epoch is None or int(epoch) != EPOCHS:
        raise SystemExit(
            f"last_ema.pth is stamped epoch {epoch}, not the end of {EPOCHS}"
        )
    return int(epoch)


def check_model_config(model, recipe: dict, free=MODEL_FREE) -> None:
    got = model.model_config.model_dump()
    want = recipe["model_config"]
    diff = {
        k: (got.get(k), v) for k, v in want.items() if k not in free and got.get(k) != v
    }
    if diff:
        raise SystemExit(f"model config differs from the recipe: {diff}")


def tile_batch(dataset: Path, n: int, res: int):
    """The first ``n`` train tiles holding a ball, resized and normalised as the model takes them
    (float32 NCHW, ImageNet mean and std)."""
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    coco = json.loads((dataset / "train" / "_annotations.coco.json").read_bytes())
    with_ball = sorted({a["image_id"] for a in coco["annotations"]})[:n]
    names = {im["id"]: im["file_name"] for im in coco["images"]}
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    batch = []
    for i in with_ball:
        bgr = cv2.imread(str(dataset / "train" / names[i]), cv2.IMREAD_COLOR)
        rgb = cv2.resize(bgr, (res, res), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        batch.append(((rgb.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1))
    return np.ascontiguousarray(np.stack(batch))


def precision_check(model, dataset: Path, device: str) -> dict:
    """Pretrained outputs under fp16 autocast + TF32 against fp32 (TF32 off), IoU-matched."""
    import torch  # noqa: PLC0415

    res = model.model_config.resolution
    batch = tile_batch(dataset, CHECK_TILES, res)
    x = torch.from_numpy(batch).to(device)
    # rfdetr builds the model on the CPU and moves it to ``device`` only when it predicts or trains;
    # this check calls the module directly, so it moves it first (training builds its own copy; this one
    # stays on the device, one extra set of weights, small for RF-DETR Small)
    net = model.model.model.to(device).eval()
    amp = torch.float16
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

    def arrays(o):
        return (
            o["pred_logits"].float().sigmoid().amax(-1).cpu().numpy(),
            o["pred_boxes"].float().cpu().numpy(),
        )

    d_s, d_b = matched_diffs(*arrays(ref), *arrays(fast), CHECK_MIN_SCORE, res)
    if not d_s:
        raise SystemExit(
            f"precision check: no detection scores >= {CHECK_MIN_SCORE} in fp32; nothing to compare"
        )
    d_score, d_box = max(d_s), max(d_b)
    out = {
        "autocast_dtype": str(amp).replace("torch.", ""),
        "tf32": True,
        "tiles": len(batch),
        "detections_compared": len(d_s),
        "matching": "each fp32 detection to the fp16 detection of highest IoU",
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


def _installed(dist: str) -> bool:
    try:
        importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def export_onnx(ema: Path, out: Path, recipe: dict, dataset: Path) -> dict:
    """The end EMA weights as a portable fp32 ONNX (rfdetr's exporter, as B.onnx was made), checked
    against the same weights in PyTorch fp32 on CPU over ``PARITY_TILES`` tiles."""
    import numpy as np  # noqa: PLC0415
    import onnxruntime as ort  # noqa: PLC0415
    import rfdetr  # noqa: PLC0415
    import torch  # noqa: PLC0415

    res = recipe["model_config"]["resolution"]
    model = rfdetr.RFDETRSmall(
        resolution=res, device="cpu", pretrain_weights=str(ema), num_classes=1
    )
    # model_name is a label training sets; a model built from weights leaves it unset
    check_model_config(model, recipe, MODEL_FREE + ("model_name",))
    # rfdetr loads weights non-strictly: the model must hold exactly the EMA's tensors
    want = torch.load(ema, map_location="cpu", weights_only=False)["model"]
    have = model.model.model.state_dict()
    bad = sorted(
        k
        for k in set(want) | set(have)
        if k not in want
        or k not in have
        or not torch.equal(want[k].float(), have[k].float())
    )
    if bad:
        raise SystemExit(
            f"{ema}: {len(bad)} tensors did not load as stored, first {bad[:3]}"
        )
    tmp = out / "_onnx"
    if tmp.exists():
        shutil.rmtree(tmp)
    got = Path(model.export(output_dir=str(tmp), shape=(res, res)))
    src = got if got.suffix == ".onnx" else next(tmp.rglob("*.onnx"))
    dst = out / "arm.onnx"
    src.replace(dst)
    shutil.rmtree(tmp, ignore_errors=True)

    batch = tile_batch(dataset, PARITY_TILES, res)
    net = model.model.model.eval()
    sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    # the decoder's queries are a top-k over encoder scores, so a near-tie can swap two slots between
    # PyTorch and ONNX (seen on the GPU smoke: two queries scoring < 0.02, 24 slots moved). So the
    # check is order-free: detections scoring >= PARITY_MIN_SCORE in either output, IoU-paired with
    # the other's, and all 300 query scores compared sorted.
    d_score = d_box = d_sorted = 0.0
    n_pairs = 0
    for x in batch:
        with torch.no_grad():
            ref = net(torch.from_numpy(x[None]))
        outs = sess.run(None, {name: x[None]})
        boxes = next(o for o in outs if o.shape[-1] == 4)
        logits = next(o for o in outs if o.shape[-1] != 4)
        s_ref = ref["pred_logits"].float().sigmoid().amax(-1).numpy()
        s_onnx = (1.0 / (1.0 + np.exp(-logits.astype(np.float64)))).max(-1)
        b_ref = ref["pred_boxes"].float().numpy()
        for args in ((s_ref, b_ref, s_onnx, boxes), (s_onnx, boxes, s_ref, b_ref)):
            ds, db = matched_diffs(*args, PARITY_MIN_SCORE, res)
            n_pairs += len(ds)
            d_score, d_box = max([d_score, *ds]), max([d_box, *db])
        # every query's score, order-free (a model early in training may have no detections)
        d_sorted = max(
            d_sorted, float(np.abs(np.sort(s_ref, -1) - np.sort(s_onnx, -1)).max())
        )
    info = {
        "path": str(dst),
        "sha256": sha256_file(dst),
        "versions": {
            p: importlib.metadata.version(p)
            for p in ("rfdetr", "torch", "onnx", "onnxruntime-gpu")
            if _installed(p)
        },
        "parity": {
            "tiles": len(batch),
            "detection_pairs": n_pairs,
            "max_score_diff": round(d_score, 6),
            "max_box_diff_px": round(d_box, 4),
            "max_sorted_score_diff": round(d_sorted, 6),
            "matching": f"detections >= {PARITY_MIN_SCORE} both ways by IoU; all scores sorted",
            "tolerance": {"score": PARITY_SCORE_TOL, "box_px": PARITY_BOX_TOL_PX},
        },
    }
    if max(d_score, d_sorted) > PARITY_SCORE_TOL or d_box > PARITY_BOX_TOL_PX:
        raise SystemExit(f"ONNX export differs from the weights: {info['parity']}")
    return info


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
    p.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="0 for the arms; others for spread reruns",
    )
    a = p.parse_args()
    # rfdetr's progress tables are unicode; a job's redirected cp1252 stdout cannot encode them
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    for path, want in ((a.recipe, a.recipe_sha256), (a.pretrain, a.pretrain_sha256)):
        got = sha256_file(path)
        if got != want.lower():
            raise SystemExit(f"{path}: sha256 {got} is not the pinned {want}")
    # the names of the pictures say whose they are: ask before anything about them is read
    uses = {"train": "train", "valid": "develop"}
    pictures = {s: {p.name for p in (a.dataset / s).glob("*.jpg")} for s in uses}
    for split, use in uses.items():
        games = sorted({re.sub(r"_\d+_\d+_\d+\.jpg$", "", n) for n in pictures[split]})
        game_use.require(games, use)
    digests = coco_digests(a.dataset)
    if digests["train"] != a.dataset_train_sha256.lower():
        raise SystemExit(
            f"train annotations sha256 {digests['train']} is not the pinned one"
        )
    for split in uses:
        coco = json.loads((a.dataset / split / "_annotations.coco.json").read_bytes())
        if not {im["file_name"] for im in coco["images"]} <= pictures[split]:
            raise SystemExit(f"{split}: annotations of pictures that are not there")
    recipe = json.loads(a.recipe.read_bytes())
    if recipe.get("model_config_type") != "RFDETRSmallConfig":
        raise SystemExit("the recipe is not an RF-DETR Small run")

    from rfdetr.config import TrainConfig  # noqa: PLC0415

    check_recipe(recipe, TrainConfig.model_fields)
    cpu = a.device == "cpu"
    a.out.mkdir(parents=True, exist_ok=True)
    prov_path = a.out / "hyb07_run.json"
    prov = json.loads(prov_path.read_bytes()) if prov_path.exists() else {"starts": []}
    check_same_run(
        prov, a.recipe_sha256.lower(), a.pretrain_sha256.lower(), digests, a.seed
    )
    if (a.out / "last.ckpt").exists() and not prov.get("recipe_source"):
        raise SystemExit(f"{a.out}: last.ckpt without this arm's provenance")
    if "result" not in prov:
        train(a, recipe, digests, prov, prov_path, cpu)
    if "onnx" not in prov:
        prov["onnx"] = export_onnx(
            Path(prov["result"]["weights"]), a.out, recipe, a.dataset
        )
        prov_path.write_text(json.dumps(prov, indent=1))
        print(json.dumps(prov["onnx"], indent=1), flush=True)


def train(
    a, recipe: dict, digests: dict, prov: dict, prov_path: Path, cpu: bool
) -> None:
    """Train the arm (resuming from ``last.ckpt``), then record the end EMA weights in ``prov``."""
    import rfdetr  # noqa: PLC0415
    import torch  # noqa: PLC0415

    resume = a.out / "last.ckpt"
    resume = resume if resume.exists() else None
    model = rfdetr.RFDETRSmall(
        device=a.device,
        resolution=recipe["model_config"]["resolution"],
        pretrain_weights=str(a.pretrain),
    )
    check_model_config(model, recipe, MODEL_FREE + SET_BY_TRAINING)
    if cpu:
        check = {"applies": False, "reason": "cpu run is plain fp32"}
    else:
        check = precision_check(model, a.dataset, a.device)
        if not check["pass"]:
            prov_path.write_text(
                json.dumps({**prov, "precision_check_failed": check}, indent=1)
            )
            raise SystemExit(f"precision check failed: {check}")
    # a failed check from an earlier start of this arm is superseded by this one's pass
    prov.pop("precision_check_failed", None)
    kw = train_kwargs(recipe, a.dataset, a.out, resume, cpu, a.seed)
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
        overrides={k: kw[k] for k in OVERRIDES if k != "resume"},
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
    epoch = check_end_ema(ck)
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
