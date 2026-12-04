"""Evaluate field-outline models against human-set polygons.

Scores one or more models on a held-out split of the human-labelled dataset:
per-point pixel error (768x384 space, over points inside the frame), polygon
IoU, and the runtime gate (a polygon is trusted when at least
``MIN_CONFIDENT_KPTS`` of its 10 points score ``>= KPT_SCORE_MIN``; every
labelled frame shows a field, so the gate should pass). With two models it
also reports how often their gate decisions agree. Breaks results down per
team and per placement cluster, and renders overlay PNGs for visual QA.

A model is a training checkpoint (``.pt``) or an exported ``.onnx``, so a
published model can be compared directly. Run on the GPU server.

Usage::

    python -m training.cli.eval_field_outline \\
        --dataset-root F:/training_data/field_outline_human --split test \\
        --model v3=training/runs/field_outline_v3/weights/best.pt \\
        --model v2=G:/models/field_outline_v2.onnx \\
        --overlays-dir G:/pipeline_work/test/fo_eval
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from training.field_outline import (
    INPUT_H,
    INPUT_W,
    KPT_SCORE_MIN,
    MIN_CONFIDENT_KPTS,
    NUM_KEYPOINTS,
)
from training.field_outline.augment import COORD_SCORE_MIN, augment_sample
from training.field_outline.dataset import build_datasets, polygon_iou

logger = logging.getLogger(__name__)

_COLORS = [(0, 0, 255), (255, 0, 255), (255, 255, 0)]
_COLOR_NAMES = ["red", "magenta", "cyan"]  # names of _COLORS (BGR), for the legend


def gate_pass(scores: np.ndarray) -> bool:
    """Runtime acceptance gate on one frame's 10 per-point scores."""
    return int((np.asarray(scores) >= KPT_SCORE_MIN).sum()) >= MIN_CONFIDENT_KPTS


class _Model:
    """A ``.pt`` checkpoint or ``.onnx`` export behind one ``predict``."""

    def __init__(self, path: Path, device: str | None):
        self.path = path
        if path.suffix.lower() == ".onnx":
            import onnxruntime as ort

            self.sess = ort.InferenceSession(
                str(path), providers=["CPUExecutionProvider"]
            )
            self.kind = "onnx"
            self.epoch = "onnx"
        else:
            import torch

            from training.field_outline.model import FieldOutlineNet

            self.device = torch.device(
                device or ("cuda" if torch.cuda.is_available() else "cpu")
            )
            ckpt = torch.load(path, map_location=self.device)
            net = FieldOutlineNet(ckpt.get("backbone", "resnet18"), pretrained=False)
            net.load_state_dict(ckpt["model"])
            self.net = net.to(self.device).eval()
            self.kind = "pt"
            self.epoch = ckpt.get("epoch", "?")

    def predict(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``img``: float32 RGB [0,1] (384,768,3). Returns normalized kpts, scores."""
        x = img.transpose(2, 0, 1)[None]
        if self.kind == "onnx":
            inp = self.sess.get_inputs()[0]
            dtype = np.float16 if "float16" in inp.type else np.float32
            kpts, scores = self.sess.run(None, {inp.name: x.astype(dtype)})
            k = np.asarray(kpts[0], np.float32) / [INPUT_W, INPUT_H]
            return k.astype(np.float32), np.asarray(scores[0], np.float32)
        import torch

        t = torch.from_numpy(x.copy()).to(self.device)
        with torch.no_grad():
            pk, ps = self.net(t)
        return pk[0].cpu().numpy(), ps[0].cpu().numpy()


def _input(sample) -> np.ndarray:
    bgr = cv2.imread(str(sample.jpg))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img, _, _, _ = augment_sample(
        rgb, sample.kpts, sample.scores, np.random.default_rng(0), train=False
    )
    return img


def evaluate(models: dict[str, _Model], samples) -> list[dict]:
    """Per-sample metrics for every model vs the human label."""
    scale = np.array([INPUT_W, INPUT_H], dtype=np.float32)
    records = []
    for s in samples:
        img = _input(s)
        valid = s.scores >= COORD_SCORE_MIN
        rec = {
            "cluster": s.cluster,
            "team": s.team,
            "game_id": s.game_id,
            "jpg": s.jpg,
            "label": s.kpts,
            "valid": valid,
            "negative": not bool(s.gate_pass) and not s.scores.any(),
            "pred": {},
        }
        for name, m in models.items():
            pk, ps = m.predict(img)
            rec["pred"][name] = {
                "kpts": pk,
                "per_pt_err": np.linalg.norm((pk - s.kpts) * scale, axis=1),
                "iou": polygon_iou(pk, s.kpts),
                "gate": gate_pass(ps),
                "n_conf": int((ps >= KPT_SCORE_MIN).sum()),
            }
        records.append(rec)
    return records


def summarize(records: list[dict], name: str) -> dict:
    negatives = [r for r in records if r["negative"]]
    records = [r for r in records if not r["negative"]]
    no_field = (
        float(np.mean([r["pred"][name]["gate"] for r in negatives]))
        if negatives
        else float("nan")
    )
    if not records:
        return {"n": 0, "n_no_field": len(negatives), "no_field_gate_pass": no_field}
    errs = [r["pred"][name]["per_pt_err"][r["valid"]] for r in records]
    errs = np.concatenate(errs) if errs else np.array([])
    ious = np.array([r["pred"][name]["iou"] for r in records])
    return {
        "n": len(records),
        "px_mean": float(errs.mean()) if errs.size else float("nan"),
        "px_median": float(np.median(errs)) if errs.size else float("nan"),
        "px_p95": float(np.percentile(errs, 95)) if errs.size else float("nan"),
        "iou_mean": float(ious.mean()),
        "iou_ge90": float((ious >= 0.90).mean()),
        "gate_pass": float(np.mean([r["pred"][name]["gate"] for r in records])),
        "mean_conf_pts": float(np.mean([r["pred"][name]["n_conf"] for r in records])),
        "n_no_field": len(negatives),
        "no_field_gate_pass": no_field,
    }


def _json_safe(obj):
    """Replace NaN (a metric with nothing to measure) by null for strict JSON."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def _draw(rec: dict) -> np.ndarray:
    img = cv2.imread(str(rec["jpg"]))
    h, w = img.shape[:2]
    polys = [("human", rec["label"], (0, 255, 0))] + [
        (n, p["kpts"], _COLORS[i % len(_COLORS)])
        for i, (n, p) in enumerate(rec["pred"].items())
    ]
    for _, poly, color in polys:
        pts = (np.asarray(poly) * [w, h]).astype(np.int32)
        cv2.polylines(img, [pts[:5]], False, color, 2)
        cv2.polylines(img, [pts[5:]], False, color, 2)
        for px, py in pts:
            cv2.circle(img, (int(px), int(py)), 4, color, -1)
    legend = "  ".join(
        f"{n}="
        + ("green" if n == "human" else _COLOR_NAMES[(i - 1) % len(_COLOR_NAMES)])
        for i, (n, _, _) in enumerate(polys)
    )
    cv2.putText(
        img, legend, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
    )
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate field-outline models")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="NAME=PATH to a .pt checkpoint or .onnx export (repeatable)",
    )
    parser.add_argument("--split", default="test", choices=["val", "test", "train"])
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--overlays-dir", type=Path, default=None)
    parser.add_argument("--num-overlays", type=int, default=40)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-iou-merge", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    models: dict[str, _Model] = {}
    for spec in args.model:
        name, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--model needs NAME=PATH, got {spec!r}")
        models[name] = _Model(Path(path), args.device)

    train_ds, val_ds, test_ds, _ = build_datasets(
        args.dataset_root, args.seed, iou_merge=not args.no_iou_merge
    )
    ds = {"train": train_ds, "val": val_ds, "test": test_ds}[args.split]
    if not len(ds):
        raise SystemExit(f"Split {args.split!r} is empty")

    records = evaluate(models, ds.samples)
    out: dict = {"split": args.split, "models": {}}
    print(f"\n### Eval on '{args.split}' split vs human polygons ###")
    for name, m in models.items():
        s = summarize(records, name)
        out["models"][name] = {"path": str(m.path), "epoch": m.epoch, "overall": s}
        if not s["n"]:  # no field frames in this split: only the no-field gate
            print(
                f"{name:>6} (epoch {m.epoch}): n=0 no_field_n={s['n_no_field']} "
                f"no_field_gate_pass={s['no_field_gate_pass']:.2f}"
            )
            continue
        print(
            f"{name:>6} (epoch {m.epoch}): n={s['n']} px_mean={s['px_mean']:.2f} "
            f"px_median={s['px_median']:.2f} px_p95={s['px_p95']:.2f} "
            f"iou={s['iou_mean']:.3f} iou>=.90={s['iou_ge90']:.2f} "
            f"gate_pass={s['gate_pass']:.2f} conf_pts={s['mean_conf_pts']:.1f} "
            f"no_field_n={s['n_no_field']} no_field_gate_pass={s['no_field_gate_pass']:.2f}"
        )
    names = list(models)
    if len(names) >= 2:
        a, b = names[0], names[1]
        agree = float(
            np.mean([r["pred"][a]["gate"] == r["pred"][b]["gate"] for r in records])
        )  # over every frame, field and no-field
        out["gate_agreement"] = {f"{a}~{b}": agree}
        print(f"gate agreement {a} vs {b}: {agree:.3f}")

    for title, key in (("team", "team"), ("cluster", "cluster")):
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in records:
            groups[r[key]].append(r)
        print(f"\n=== per {title} ===")
        out[f"per_{title}"] = {}
        for g in sorted(groups):
            if all(r["negative"] for r in groups[g]):
                continue
            row = {n: summarize(groups[g], n) for n in names}
            out[f"per_{title}"][g] = row
            cells = "  ".join(
                f"{n}: px={row[n]['px_mean']:6.2f} iou={row[n]['iou_mean']:.3f} "
                f"gate={row[n]['gate_pass']:.2f}"
                for n in names
            )
            print(f"{g[:34]:34} n={len(groups[g]):4}  {cells}")

    for n in names:
        pp = np.zeros(NUM_KEYPOINTS)
        cnt = np.zeros(NUM_KEYPOINTS)
        for r in records:
            if r["negative"]:
                continue
            pp += np.where(r["valid"], r["pred"][n]["per_pt_err"], 0.0)
            cnt += r["valid"]
        per_pt = [float(pp[i] / cnt[i]) if cnt[i] else None for i in range(10)]
        out["models"][n]["per_point_px"] = per_pt
        print(
            f"\nper-point px error {n}:",
            " ".join(
                f"{i}:{v:.1f}" if v is not None else f"{i}:--"
                for i, v in enumerate(per_pt)
            ),
        )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(_json_safe(out), indent=2), encoding="utf-8"
        )

    if args.overlays_dir:
        args.overlays_dir.mkdir(parents=True, exist_ok=True)
        by_cluster: dict[str, list[dict]] = defaultdict(list)
        for r in records:
            by_cluster[r["cluster"]].append(r)
        per_cluster = max(1, args.num_overlays // max(len(by_cluster), 1))
        first = names[0]
        written = 0
        for cid, recs in by_cluster.items():
            for r in sorted(recs, key=lambda r: r["pred"][first]["iou"])[:per_cluster]:
                name = f"{cid}_{r['jpg'].stem}.png"
                cv2.imwrite(str(args.overlays_dir / name), _draw(r))
                written += 1
        logger.info("Wrote %d overlay PNGs to %s", written, args.overlays_dir)


if __name__ == "__main__":
    main()
