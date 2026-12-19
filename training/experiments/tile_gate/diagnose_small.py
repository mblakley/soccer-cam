"""Diagnose the small tile detector (B2) when its validation recall is far below expectation.

Checks, all on the built dataset (no video):
  A. targets as the loader yields them: decode_small run on the TARGET maps must give back B's rows
     (position, size, peak = score), split by B size; overlay crops (raw and augmented) for a visual check.
  B. torch fp32 vs the exported ONNX on the same tiles (max abs difference per output).
  C. a checkpoint scored on TRAINING-game tiles vs validation tiles (same metric as train.eval_small):
     low on both = a bug or underfit; low on validation only = generalisation.
  D. overfit: a few hundred training tiles with rows, no augmentation, constant LR; recall on those same
     tiles must approach 100 % if the model/targets/decode pipeline is sound.

Writes ``diagnosis.json`` and PNGs into ``--out``. CPU is fine (threads capped); CUDA if asked.
"""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from training.experiments.tile_gate import train as T
from training.experiments.tile_gate.common import decode_small


def pick(items, n, rng, need_rows=True):
    idx = [i for i, it in enumerate(items) if (it[4] or not need_rows)]
    return [items[i] for i in rng.permutation(idx)[:n]]


def check_targets(root, items, out, n_png=12):
    ds = T.Tiles(root, items, "small", False)
    res = {
        "rows": 0,
        "missing": 0,
        "pos_err": [],
        "score_err": [],
        "size_err": [],
        "by_size": {},
    }
    for i, it in enumerate(items):
        _x, heat, _t, reg = ds[i]
        dec = decode_small(
            heat[0].numpy(), reg[1].numpy(), reg[2:4].numpy(), floor=0.01, top_k=100
        )
        for bx, by, bs, bd in T.local_rows(it[4], it[5]):
            if bs < T.SIZE_OFFSET_MIN_SCORE:
                continue
            k = "big>=16" if bd >= 16 else "small<16"
            b = res["by_size"].setdefault(
                k, {"rows": 0, "pos_err_max": 0.0, "score_err_max": 0.0}
            )
            res["rows"] += 1
            b["rows"] += 1
            if not dec:
                res["missing"] += 1
                continue
            q = min(dec, key=lambda q: math.hypot(q[0] - bx, q[1] - by))
            pe, se = math.hypot(q[0] - bx, q[1] - by), abs(q[2] - bs)
            res["pos_err"].append(pe)
            res["score_err"].append(se)
            res["size_err"].append(abs(q[3] - bd))
            b["pos_err_max"] = max(b["pos_err_max"], pe)
            b["score_err_max"] = max(b["score_err_max"], se)
    for k in ("pos_err", "score_err", "size_err"):
        v = np.asarray(res[k] or [0.0])
        res[k] = {
            "max": float(v.max()),
            "mean": float(v.mean()),
            "p99": float(np.quantile(v, 0.99)),
        }

    # overlays: biggest and smallest balls, raw and augmented (augmentation must move image and labels together)
    def biggest(it):
        return max((r[3] for r in it[4] if r[2] >= 0.3), default=0)

    with_rows = [it for it in items if any(r[2] >= 0.3 for r in it[4])]
    chosen = sorted(with_rows, key=biggest)
    chosen = chosen[: n_png // 2] + chosen[-n_png // 2 :]
    for aug in (False, True):
        ds = T.Tiles(root, chosen, "small", aug)
        for j in range(len(chosen)):
            x, heat, _t, reg = ds[j]
            img = np.ascontiguousarray(
                (x[:3].permute(1, 2, 0).numpy() * 255).astype(np.uint8)[:, :, ::-1]
            )
            h = heat[0].numpy()
            dec = decode_small(h, reg[1].numpy(), reg[2:4].numpy(), floor=0.2)
            hm = cv2.resize(
                (h * 255).astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST
            )
            over = cv2.addWeighted(
                img, 0.75, cv2.applyColorMap(hm, cv2.COLORMAP_JET), 0.25, 0
            )
            for qx, qy, _qs, qd in dec:
                c = (int(round(qx * 512 / 560)), int(round(qy * 512 / 560)))
                cv2.circle(over, c, max(2, int(qd * 512 / 560 / 2)), (0, 255, 0), 1)
            m2 = cv2.cvtColor((x[3].numpy() * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            p2 = cv2.cvtColor((x[4].numpy() * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            yy, xx = np.unravel_index(h.argmax(), h.shape)
            cx, cy = int((xx + 0.5) * 4), int((yy + 0.5) * 4)
            x0, y0 = max(0, min(384, cx - 64)), max(0, min(384, cy - 64))
            crop = [
                cv2.resize(
                    s[y0 : y0 + 128, x0 : x0 + 128],
                    (320, 320),
                    interpolation=cv2.INTER_NEAREST,
                )
                for s in (over, m2, p2)
            ]
            tag = f"{'big' if j >= len(chosen) // 2 else 'small'}_{j:02d}_{'aug' if aug else 'raw'}_d{biggest(chosen[j]):.0f}"
            cv2.imwrite(str(out / f"target_{tag}.png"), np.hstack(crop))
    return res


@torch.no_grad()
def check_onnx(model, onnx_path, root, items):
    import onnxruntime as ort  # noqa: PLC0415

    ds = T.Tiles(root, items, "small", False)
    x = torch.stack([ds[i][0] for i in range(len(items))])
    model.eval()
    h, s, o = model(x)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    oh, os_, oo = sess.run(["heat", "size", "offset"], {"tiles": x.numpy()})
    return {
        "tiles": len(items),
        "heat_max_abs": float(np.abs(torch.sigmoid(h).numpy() - oh).max()),
        "size_max_abs": float(np.abs(s.numpy() - os_).max()),
        "offset_max_abs": float(np.abs(o.numpy() - oo).max()),
    }


def score(model, root, items, dev, batch=16):
    dl = torch.utils.data.DataLoader(
        T.Tiles(root, items, "small", False), batch, num_workers=0
    )
    return T.eval_small(T.predict(model, "small", dl, dev), items)


def overfit(root, items, dev, steps, lr, variant="soft", clip=0.0):
    torch.manual_seed(0)
    model = T.Small().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    ds = T.Tiles(root, items, "small", False)
    cache = [ds[i] for i in range(len(items))]  # no augmentation: fixed tensors
    rng = np.random.default_rng(0)
    log = []
    t0 = time.time()
    for st in range(1, steps + 1):
        b = rng.choice(len(cache), 16, replace=False)
        x, heat, tt, reg = (
            torch.stack([cache[i][k] for i in b]).to(dev) for k in range(4)
        )
        model.train()
        loss = T.losses("small", list(model(x)), heat, tt, reg, variant)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if st % max(1, steps // 4) == 0:
            m = score(model, root, items, dev)
            log.append(
                {
                    "step": st,
                    "loss": float(loss.detach()),
                    "recall": m["recall"],
                    "recall_any_row_ge_0.05": m["recall_any_row_ge_0.05"],
                    "recall_by_size": m["recall_by_size"],
                    "score_err_mean": m["score_err_mean"],
                    "seconds": round(time.time() - t0),
                }
            )
            print(json.dumps(log[-1]), flush=True)
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument(
        "--run",
        required=True,
        help="small training run folder (epoch_*.pt, small.onnx, manifest.json)",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n-eval", type=int, default=3000)
    ap.add_argument("--n-overfit", type=int, default=300)
    ap.add_argument("--overfit-steps", type=int, default=800)
    ap.add_argument(
        "--overfit-only",
        default="",
        help="comma list of heat-loss variants: skip A-C, run the overfit test once per variant",
    )
    ap.add_argument(
        "--overfit-lr", default="2e-3", help="comma list of learning rates to try"
    )
    ap.add_argument("--clip", type=float, default=0.0, help="grad norm clip, 0 = off")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cv2.setNumThreads(1)
    root, run, out = Path(a.data), Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    rng = np.random.default_rng(0)
    _, tr = T.load_index(root, ("train",))
    _, va = T.load_index(root, ("val",))
    rep = {"data": str(root), "run": str(run)}
    if a.overfit_only:
        items = pick(tr, a.n_overfit, np.random.default_rng(1))
        for v in a.overfit_only.split(","):
            assert v in T.HEAT_LOSSES, v
            for lr in a.overfit_lr.split(","):
                print("variant", v, "lr", lr, "clip", a.clip, flush=True)
                rep[f"D_overfit_{v}_lr{lr}_clip{a.clip:g}"] = overfit(
                    root, items, dev, a.overfit_steps, float(lr), v, a.clip
                )
                (out / "overfit_variants.json").write_text(json.dumps(rep, indent=1))
        print("done", flush=True)
        return
    rep["A_targets"] = check_targets(root, pick(tr, 2000, rng), out)
    print("A", json.dumps(rep["A_targets"]), flush=True)
    best = json.loads((run / "manifest.json").read_bytes())["best_epoch"]
    model = T.Small()
    model.load_state_dict(torch.load(run / f"epoch_{best}.pt", map_location="cpu"))
    model.float().eval()
    rep["B_onnx_vs_torch"] = check_onnx(
        model, run / "small.onnx", root, pick(va, 32, rng)
    )
    print("B", json.dumps(rep["B_onnx_vs_torch"]), flush=True)
    model.to(dev)
    rep["C_epoch"] = best
    rep["C_train_games"] = score(model, root, pick(tr, a.n_eval, rng), dev)
    rep["C_val_games"] = score(model, root, pick(va, a.n_eval, rng), dev)
    print(
        "C",
        json.dumps({k: rep[k] for k in ("C_train_games", "C_val_games")}),
        flush=True,
    )
    (out / "diagnosis.json").write_text(json.dumps(rep, indent=1))
    rep["D_overfit"] = overfit(
        root, pick(tr, a.n_overfit, rng), dev, a.overfit_steps, 2e-3
    )
    (out / "diagnosis.json").write_text(json.dumps(rep, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
