"""Score a trained hare on the held-out (``test``) samples of a ``hare_clips/1`` dataset.

Each test sample's crop is placed at a seeded random offset (``--seed``; the ball stays inside the
crop, as in training), with the run's own input spec. Positions are the human labels themselves (test
samples are never interpolated). Reports, overall, per game and by far / middle / near: the share of
balls whose best peak is within 15 and 50 px (any score and at score >= 0.3 / 0.5), the median
distance, and the share of empty crops with a find >= 0.3 / 0.5. Runs the exported ONNX.

Usage: python -m training.experiments.hare.score --data DIR --run RUN_DIR --out scores.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from training.experiments.hare.common import (
    channel_groups,
    code_hashes,
    decode_top,
    score_predictions,
    sha256_bytes,
)
from training.experiments.hare.train import Crops, load_items


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--provider", default="", help="onnxruntime provider (default: CUDA if present)"
    )
    a = ap.parse_args(argv)
    import onnxruntime as ort  # noqa: PLC0415

    root, run = Path(a.data), Path(a.run)
    rman = json.loads((run / "manifest.json").read_bytes())
    onnx_path = run / "hare.onnx"
    if sha256_bytes(onnx_path.read_bytes()) != rman["onnx_sha256"]:
        raise SystemExit("refused: hare.onnx does not match its run manifest")
    dman, items = load_items(root, "test")
    if not items:
        raise SystemExit("refused: no test samples in the dataset")
    spec = rman["input"]
    if spec.get("ball_px"):
        raise SystemExit("refused: this scorer reads 1x crops only; use field_score")
    if (dman["spec"]["store"], dman["spec"]["radius"]) != (
        spec["store"],
        spec["radius"],
    ):
        raise SystemExit("refused: dataset store/radius differ from the run's")
    provs = (
        [a.provider]
        if a.provider
        else [
            p
            for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if p in ort.get_available_providers()
        ]
    )
    sess = ort.InferenceSession(str(onnx_path), providers=provs)

    def run_all(off=()):
        dl = torch.utils.data.DataLoader(
            Crops(root, items, spec, False, a.seed, off), a.batch, num_workers=a.workers
        )
        preds, balls = [], []
        for x, *_, bc in dl:
            h, o, present = sess.run(
                ["heat", "offset", "ball_present"], {"crops": x.numpy()}
            )
            for k in range(len(h)):
                px, py, s = decode_top(h[k, 0], o[k])
                preds.append((px, py, s, float(present[k])))
            balls += [
                None if b[0] < 0 else (float(b[0]), float(b[1])) for b in bc.numpy()
            ]
        return preds, balls

    preds, balls = run_all()
    meta = [
        {"ball_crop": b, "band": it["band"]} for b, it in zip(balls, items, strict=True)
    ]
    res = {"all": score_predictions(preds, meta)}
    for gid in sorted({it["game"] for it in items}):
        sel = [k for k, it in enumerate(items) if it["game"] == gid]
        res[gid] = score_predictions([preds[k] for k in sel], [meta[k] for k in sel])
    # a model trained with --channel-drop can be read with each group blanked in turn
    without = {}
    if spec.get("drop", 0):
        for name in channel_groups(spec):
            without[name] = score_predictions(run_all((name,))[0], meta)
            print(
                f"without {name}: {json.dumps(without[name]['positives'])}", flush=True
            )
    # one row per labelled ball, so errors can be read against each ball's own size
    per_ball = [
        {
            "game": it["game"],
            "t": it["t"],
            "xy": [it["window"][i] + it["ball_store"][i] for i in (0, 1)],
            "err_px": float(np.hypot(p[0] - b[0], p[1] - b[1])),
            "score": p[2],
        }
        for p, b, it in zip(preds, balls, items, strict=True)
        if b
    ]
    out = {
        "balls": per_ball,
        "without_group": without,
        "schema": "hare_score/1",
        "seed": a.seed,
        "provider": sess.get_providers()[0],
        "run_manifest_sha256": sha256_bytes((run / "manifest.json").read_bytes()),
        "onnx_sha256": rman["onnx_sha256"],
        "dataset_manifest_sha256": sha256_bytes((root / "manifest.json").read_bytes()),
        "code_sha256": code_hashes(),
        "test_samples": len(items),
        "median_err_px_all": float(
            np.median(
                [
                    np.hypot(p[0] - b[0], p[1] - b[1])
                    for p, b in zip(preds, balls, strict=True)
                    if b
                ]
            )
        )
        if any(balls)
        else None,
        "scores": res,
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(res["all"], indent=1), flush=True)


if __name__ == "__main__":
    main()
