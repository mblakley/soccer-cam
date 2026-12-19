"""Train the tile gate or the small tile detector on a ``tile_gate_dataset/1`` dataset.

``--kind gate``: per-tile score at half scale (280 px), heatmap at stride 8 plus a tile term on the
map's maximum. ``--kind small``: B-format rows at 512 px (B's own resize), heatmap + log size +
offset at stride 4. Both read RGB(k), grey(k-2), grey(k+2); the network forms y(k)-grey(k-2) and
grey(k+2)-y(k) itself, inside the exported graph.

Targets imitate B: a Gaussian per B row with peak = B's score (soft focal BCE, gamma 2), so the
output is on B's score scale. ``train`` games train; ``val`` games (every tile stored) pick the
epoch and report the numbers. Gate/evaluation-only games are refused at load.

Every epoch writes ``epoch_<e>.pt`` and a line in ``metrics.jsonl``; the best epoch by the
validation criterion is exported to ``<kind>.onnx`` (fp32, opset 17, dynamic batch) with a
``manifest.json`` carrying code, dataset and model hashes.

Usage: python -m training.experiments.tile_gate.train --kind gate --data DIR --out DIR [--epochs 12]
"""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from training.experiments.tile_gate.common import (
    MODELS,
    decode_small,
    five_channels,
    heat_targets,
    native_per_cell,
    refuse_excluded,
    sha256_file,
    unjpeg,
)

GAMMA = 2.0
SIZE_OFFSET_MIN_SCORE = (
    0.2  # B rows that train size and offset (ball_select ranks rows from 0.20)
)
GATE_TAUS = (
    0.2,
    0.3,
    0.5,
)  # a tile is "B-positive at tau" when one of its own B rows scores >= tau
SMALL_MATCH = (
    4.0,
    0.5,
)  # a predicted row matches a B row within max(4 px, 0.5 x B size)


def _worker_init(_):
    cv2.setNumThreads(1)


def cbr(i, o, s=1, k=3, groups=1):
    return nn.Sequential(
        nn.Conv2d(i, o, k, s, k // 2, groups=groups, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
    )


def dw(i, o, s=1):
    return nn.Sequential(cbr(i, i, s, 3, groups=i), cbr(i, o, 1, 1))


class Motion(nn.Module):
    """[R,G,B,grey(k-2),grey(k+2)] in [0,1] -> [rgb centred, 4*(y-m2), 4*(p2-y)]."""

    def forward(self, x):
        rgb, m2, p2 = x[:, :3], x[:, 3:4], x[:, 4:5]
        y = 0.299 * rgb[:, :1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        return torch.cat([(rgb - 0.5) * 4, (y - m2) * 4, (p2 - y) * 4], 1)


class Gate(nn.Module):
    def __init__(self, w=(16, 32, 48, 64)):
        super().__init__()
        self.motion = Motion()
        self.body = nn.Sequential(
            cbr(5, w[0], 2),
            cbr(w[0], w[1], 2),
            dw(w[1], w[1]),
            dw(w[1], w[2], 2),
            dw(w[2], w[2]),
            dw(w[2], w[3]),
            dw(w[3], w[3]),
        )
        self.head = nn.Conv2d(w[3], 1, 1)
        nn.init.constant_(self.head.bias, -4.0)

    def forward(self, x):
        heat = self.head(self.body(self.motion(x)))
        return heat, heat.flatten(1).amax(1)


class Small(nn.Module):
    def __init__(self, w=(24, 32, 64, 96, 128)):
        super().__init__()
        self.motion = Motion()
        self.s2 = nn.Sequential(cbr(5, w[0], 2), cbr(w[0], w[0]))
        self.s4 = nn.Sequential(cbr(w[0], w[1], 2), dw(w[1], w[1]), dw(w[1], w[1]))
        self.s8 = nn.Sequential(dw(w[1], w[2], 2), dw(w[2], w[2]), dw(w[2], w[2]))
        self.s16 = nn.Sequential(dw(w[2], w[3], 2), dw(w[3], w[3]), dw(w[3], w[3]))
        self.s32 = nn.Sequential(dw(w[3], w[4], 2), dw(w[4], w[4]))
        self.l16, self.l8, self.l4 = (
            cbr(w[4], w[3], k=1),
            cbr(w[3], w[2], k=1),
            cbr(w[2], w[1], k=1),
        )
        self.f4 = nn.Sequential(dw(w[1], 64), dw(64, 64))
        self.heat, self.size, self.off = (
            nn.Conv2d(64, 1, 1),
            nn.Conv2d(64, 1, 1),
            nn.Conv2d(64, 2, 1),
        )
        nn.init.constant_(self.heat.bias, -4.0)
        nn.init.constant_(self.size.bias, math.log(10.0))

    def forward(self, x):
        a4 = self.s4(self.s2(self.motion(x)))
        a8 = self.s8(a4)
        a16 = self.s16(a8)
        a32 = self.s32(a16)
        u = F.interpolate(self.l16(a32), scale_factor=2.0, mode="nearest") + a16
        u = F.interpolate(self.l8(u), scale_factor=2.0, mode="nearest") + a8
        u = F.interpolate(self.l4(u), scale_factor=2.0, mode="nearest") + a4
        f = self.f4(u)
        return self.heat(f), self.size(f), self.off(f)


# ---------------------------------------------------------------- data


def load_index(root: Path, roles: tuple[str, ...]):
    man = json.loads((root / "manifest.json").read_bytes())
    items = []
    for gid, info in man["games"].items():
        refuse_excluded(gid)
        if info["role"] not in roles:
            continue
        for line in open(root / gid / "rows.jsonl"):
            s = json.loads(line)
            for t in s["tiles"]:
                if t["stored"]:
                    items.append(
                        (
                            gid,
                            s["i"],
                            t["t"],
                            t["weight"],
                            t["rows"],
                            t["origin"],
                            s["window"],
                            t["tw"],
                        )
                    )
    return man, items


def local_rows(rows, origin):
    return [(r[0] - origin[0], r[1] - origin[1], r[2], r[3]) for r in rows]


class Tiles(torch.utils.data.Dataset):
    def __init__(self, root: Path, items, kind: str, augment: bool):
        self.root, self.items, self.kind, self.augment = root, items, kind, augment
        self.size = MODELS[kind]["size"]

    def __len__(self):
        return len(self.items)

    def pixels(self, i):
        gid, si, ti, _, rows, origin, _, _ = self.items[i]
        with np.load(self.root / gid / "samples" / f"{si}.npz") as z:
            rgb = cv2.cvtColor(unjpeg(z[f"rgb_{ti}"], False), cv2.COLOR_BGR2RGB)
            m2, p2 = unjpeg(z[f"m2_{ti}"], True), unjpeg(z[f"p2_{ti}"], True)
        return rgb, m2, p2, local_rows(rows, origin)

    def __getitem__(self, i):
        rgb, m2, p2, rows = self.pixels(i)
        if self.augment:
            rng = np.random.default_rng()
            if self.items[i][7] == 560 and rng.random() < 0.5:  # mirror, unpadded only
                rgb, m2, p2 = rgb[:, ::-1], m2[:, ::-1], p2[:, ::-1]
                rows = [(560.0 - x, y, s, d) for x, y, s, d in rows]
            if rng.random() < 0.5:  # time reversal: k-2 <-> k+2
                m2, p2 = p2, m2
            g, b = (
                rng.uniform(0.75, 1.3),
                rng.uniform(-20, 20),
            )  # same gain/bias on all frames
            rgb, m2, p2 = (
                np.clip(a.astype(np.float32) * g + b, 0, 255).astype(np.uint8)
                for a in (rgb, m2, p2)
            )
        x = five_channels(
            np.ascontiguousarray(rgb),
            np.ascontiguousarray(m2),
            np.ascontiguousarray(p2),
            self.size,
        )
        heat = heat_targets(rows, self.kind)
        tile_t = max([r[2] for r in rows], default=0.0)
        n = heat.shape[0]
        npc = native_per_cell(self.kind)
        reg = np.zeros((4, n, n), np.float32)  # mask, log size, dx, dy
        for xx, yy, s, d in rows:
            if s < SIZE_OFFSET_MIN_SCORE:
                continue
            cx, cy = int(xx // npc), int(yy // npc)
            if 0 <= cx < n and 0 <= cy < n:
                reg[:, cy, cx] = (
                    1.0,
                    math.log(max(d, 1.0)),
                    xx / npc - cx - 0.5,
                    yy / npc - cy - 0.5,
                )
        return (
            torch.from_numpy(x),
            torch.from_numpy(heat)[None],
            torch.tensor(tile_t),
            torch.from_numpy(reg),
        )


def soft_focal(logit, target):
    p = torch.sigmoid(logit)
    return (
        F.binary_cross_entropy_with_logits(logit, target, reduction="none")
        * (target - p).abs().pow(GAMMA)
    ).sum()


HEAT_LOSSES = ("soft", "bce", "bce_w10", "centernet")


def heat_loss(logit, target, variant, norm):
    """Small-detector heat loss. 'soft' (v1): soft focal, |t-p|^2 x BCE. 'bce': plain BCE on the soft
    targets (per-cell minimiser p = t, gradients do not vanish for low-score rows). 'bce_w10': BCE with
    cells t > 0.05 weighted x10. 'centernet': penalty-reduced focal on the targets' 3x3 peaks (score
    semantics lost: peaks are trained to 1)."""
    if variant == "soft":
        return soft_focal(logit, target) / norm
    if variant in ("bce", "bce_w10"):
        w = 1.0 + 9.0 * (target > 0.05).float() if variant == "bce_w10" else 1.0
        return (
            F.binary_cross_entropy_with_logits(logit, target, reduction="none") * w
        ).sum() / norm
    assert variant == "centernet", variant
    peak = (target > 0) & (target >= F.max_pool2d(target, 3, 1, 1))
    p = torch.sigmoid(logit).clamp(1e-6, 1 - 1e-6)
    pos = -((1 - p) ** 2) * torch.log(p) * peak
    neg = -((1 - target) ** 4) * p**2 * torch.log(1 - p) * (~peak)
    return (pos.sum() + neg.sum()) / peak.sum().clamp(min=1)


def losses(kind, out, heat_t, tile_t, reg, heat_variant="soft"):
    norm = (heat_t > 0.3).sum().clamp(min=1).float()
    if kind == "gate":
        heat, tile_logit = out
        return soft_focal(heat, heat_t) / norm + F.binary_cross_entropy_with_logits(
            tile_logit, tile_t
        )
    heat, size, off = out
    m = reg[:, :1]
    nm = m.sum().clamp(min=1)
    l_size = (F.l1_loss(size, reg[:, 1:2], reduction="none") * m).sum() / nm
    l_off = (F.l1_loss(off, reg[:, 2:4], reduction="none") * m).sum() / nm
    return heat_loss(heat, heat_t, heat_variant, norm) + 0.5 * l_size + l_off


# ---------------------------------------------------------------- evaluation


@torch.no_grad()
def predict(model, kind, loader, dev):
    """fp32 (no autocast), so validation numbers come from the same arithmetic as the ONNX."""
    model.eval()
    res = []
    for x, *_ in loader:
        out = model(x.to(dev, non_blocking=True))
        if kind == "gate":
            res.append(torch.sigmoid(out[1]).cpu().numpy())
        else:
            # keep decoded rows only: full maps for ~50k tiles would not fit in RAM
            h, sz, o = (
                torch.sigmoid(out[0]).cpu().numpy(),
                out[1].cpu().numpy(),
                out[2].cpu().numpy(),
            )
            res += [decode_small(h[i, 0], sz[i, 0], o[i]) for i in range(len(h))]
    return np.concatenate(res) if kind == "gate" else res


def predict_onnx(path, kind, loader):
    """The exported file's own outputs on the validation tiles (thresholds come from these)."""
    import onnxruntime as ort  # noqa: PLC0415

    prov = [
        p
        for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
        if p in ort.get_available_providers()
    ]
    sess = ort.InferenceSession(str(path), providers=prov)
    res = []
    for x, *_ in loader:
        if kind == "gate":
            res.append(sess.run(["tile_score"], {"tiles": x.numpy()})[0])
        else:
            h, sz, o = sess.run(["heat", "size", "offset"], {"tiles": x.numpy()})
            res += [decode_small(h[i, 0], sz[i, 0], o[i]) for i in range(len(h))]
    return (np.concatenate(res) if kind == "gate" else res), sess.get_providers()[0]


def spot_rows(items, tau, radius=6.0, min_windows=3):
    """Per item, whether it holds a B row >= tau that is NOT a static spot: a spot is a position where
    rows >= 0.1 occur in >= min_windows distinct windows of the same game (still balls, cones,
    painted marks B keeps reporting)."""
    by_game = {}
    for it in items:
        for r in it[4]:
            if r[2] >= 0.1:
                by_game.setdefault(it[0], []).append((r[0], r[1], it[6]))
    arr = {g: np.asarray(v, float) for g, v in by_game.items()}
    out = []
    for it in items:
        ok = False
        for r in it[4]:
            if r[2] < tau:
                continue
            a = arr[it[0]]
            near = a[np.hypot(a[:, 0] - r[0], a[:, 1] - r[1]) <= radius]
            if len(set(near[:, 2].tolist())) < min_windows:
                ok = True
                break
        out.append(ok)
    return np.asarray(out)


def eval_gate(scores, items, boot=200):
    """Per tau: the threshold keeping >= 99.5 % / 99.9 % of B-positive tiles and the share of all
    tiles it skips (validation games store every tile, so shares are unweighted); the same with
    static-spot rows excluded; and a bootstrap over (game, window) of the 99.5 % threshold, since
    samples in a window are correlated."""
    best = np.asarray([max([r[2] for r in it[4]], default=0.0) for it in items])
    win = np.asarray([hash((it[0], it[6])) for it in items])
    uw = np.unique(win)
    rng = np.random.default_rng(0)
    out = {"tiles": len(items), "windows": len(uw)}
    for tau in GATE_TAUS:
        for name, mask in (("", best >= tau), ("_nospot", spot_rows(items, tau))):
            pos = scores[mask]
            if not len(pos):
                continue
            for rec in (0.995, 0.999):
                thr = float(np.quantile(pos, 1 - rec, method="lower"))
                out[f"tau{tau}{name}_R{rec}"] = {
                    "thr": thr,
                    "skip": float((scores < thr).mean()),
                    "positives": int(len(pos)),
                }
            if name == "" and boot:
                for rec in (0.995, 0.999):
                    th = []
                    for _ in range(boot):
                        pick = rng.choice(uw, len(uw))
                        sel = np.concatenate(
                            [np.flatnonzero((win == w) & mask) for w in pick]
                        )
                        if len(sel):
                            th.append(
                                float(np.quantile(scores[sel], 1 - rec, method="lower"))
                            )
                    q = np.quantile(th, [0.05, 0.5, 0.95])
                    out[f"tau{tau}_R{rec}_boot"] = {
                        "thr_p5_p50_p95": q.tolist(),
                        "skip_at_p5_thr": float((scores < q[0]).mean()),
                        "positives_at_or_below_thr": int(
                            (pos <= out[f"tau{tau}_R{rec}"]["thr"]).sum()
                        ),
                    }
    return out


def eval_small(preds, items):
    """Row recall of B rows >= 0.2 by B size bin, score error on matches, and extra rows >= 0.3."""
    bins = [(0, 9), (9, 12), (12, 16), (16, 1e9)]
    hit, tot, err, extra, npred = np.zeros(4), np.zeros(4), [], 0, 0
    hit05 = np.zeros(4)
    for p, it in zip(preds, items, strict=True):
        b = local_rows(it[4], it[5])
        for x, y, s, d in b:
            if s < 0.2:
                continue
            k = next(i for i, (lo, hi) in enumerate(bins) if lo <= d < hi)
            tot[k] += 1
            m = [
                q
                for q in p
                if math.hypot(q[0] - x, q[1] - y)
                <= max(SMALL_MATCH[0], SMALL_MATCH[1] * d)
            ]
            if m:
                q = max(m, key=lambda q: q[2])
                hit[k] += q[2] >= 0.2  # ball_select drops rows under 0.20
                hit05[k] += q[2] >= 0.05
                err.append(q[2] - s)
        for q in p:
            if q[2] >= 0.3:
                npred += 1
                extra += not any(
                    math.hypot(q[0] - r[0], q[1] - r[1])
                    <= max(SMALL_MATCH[0], SMALL_MATCH[1] * r[3])
                    and r[2] >= 0.1
                    for r in b
                )
    return {
        "recall_by_size": {
            f"{lo}-{hi}": [int(h), int(t), float(h / t) if t else None]
            for (lo, hi), h, t in zip(bins, hit, tot, strict=True)
        },
        "recall": float(hit.sum() / max(1, tot.sum())),
        "recall_any_row_ge_0.05": float(hit05.sum() / max(1, tot.sum())),
        "score_err_mean": float(np.mean(err)) if err else None,
        "score_err_mae": float(np.mean(np.abs(err))) if err else None,
        "extra_rows_ge_0.3": int(extra),
        "pred_rows_ge_0.3": int(npred),
    }


def criterion(kind, m):
    """Pre-registered: the gate ships the 99.9 %-on-validation threshold (margin for the 99.5 %
    target on new games) at tau 0.2 (ball_select ranks rows from 0.20); the epoch with the largest
    skip there wins. The small detector: recall of B rows >= 0.2 minus 0.1 x its share of extra rows."""
    if kind == "gate":
        return m.get("tau0.2_R0.999", {}).get("skip", 0.0)
    return m["recall"] - 0.1 * m["extra_rows_ge_0.3"] / max(1, m["pred_rows_ge_0.3"])


# ---------------------------------------------------------------- main


def export(model, kind, path):
    model = model.float().cpu().eval()
    s = MODELS[kind]["size"]

    class Wrapped(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            if kind == "gate":
                heat, tile = self.m(x)
                return torch.sigmoid(tile), torch.sigmoid(heat)
            h, sz, o = self.m(x)
            return torch.sigmoid(h), sz, o

    names = ["tile_score", "heat"] if kind == "gate" else ["heat", "size", "offset"]
    torch.onnx.export(
        Wrapped(model),
        torch.zeros(2, 5, s, s),
        str(path),
        input_names=["tiles"],
        output_names=names,
        dynamic_axes={"tiles": {0: "n"}, **{n: {0: "n"} for n in names}},
        opset_version=17,
        dynamo=False,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("gate", "small"), required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument(
        "--max-items", type=int, default=0, help="smoke test: cap items per split"
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--heat-loss",
        choices=HEAT_LOSSES,
        default="soft",
        help="small detector heat loss (the gate always uses soft focal)",
    )
    ap.add_argument(
        "--val-every",
        type=int,
        default=1,
        help="validate every N epochs and on the last; only those can be picked",
    )
    a = ap.parse_args()
    if a.val_every < 1:
        ap.error("--val-every must be at least 1")
    root, out = Path(a.data), Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refused: {out} is not empty (no resume; pick a new folder)")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    man, tr = load_index(root, ("train",))
    _, va = load_index(root, ("val",))
    if a.max_items:
        rng = np.random.default_rng(0)
        tr = [tr[i] for i in rng.permutation(len(tr))[: a.max_items]]
        va = [va[i] for i in rng.permutation(len(va))[: a.max_items]]
    if not tr or not va:
        raise SystemExit(f"refused: {len(tr)} train and {len(va)} val tiles")
    # each game weighs the same; inside a game, a sampled empty tile carries its 1/keep weight
    gsum = {}
    for it in tr:
        gsum[it[0]] = gsum.get(it[0], 0.0) + it[3]
    w = np.asarray([it[3] / gsum[it[0]] for it in tr])
    batch = a.batch or (64 if a.kind == "gate" else 16)
    sampler = torch.utils.data.WeightedRandomSampler(
        torch.as_tensor(w, dtype=torch.double),
        len(tr),
        replacement=True,
        generator=torch.Generator().manual_seed(1),
    )
    dl = torch.utils.data.DataLoader(
        Tiles(root, tr, a.kind, True),
        batch,
        sampler=sampler,
        num_workers=a.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=a.workers > 0,
        worker_init_fn=_worker_init,
    )
    vl = torch.utils.data.DataLoader(
        Tiles(root, va, a.kind, False),
        64 if a.kind == "gate" else 16,
        num_workers=min(4, a.workers),
        worker_init_fn=_worker_init,
    )
    model = (Gate() if a.kind == "gate" else Small()).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, total_steps=steps, pct_start=0.05
    )
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    log = open(out / "metrics.jsonl", "a")
    best = (-1e9, None)
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        tot, n = 0.0, 0
        for x, heat_t, tile_t, reg in dl:
            x, heat_t, tile_t, reg = (
                v.to(dev, non_blocking=True) for v in (x, heat_t, tile_t, reg)
            )
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                o = model(x)
            loss = losses(
                a.kind, [v.float() for v in o], heat_t, tile_t, reg, a.heat_loss
            )
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss)
            n += 1
            if n % 200 == 0:
                print(
                    f"ep {ep} step {n}/{len(dl)} loss {tot / n:.4f} {time.time() - t0:.0f}s",
                    flush=True,
                )
        m, crit = None, None
        if (ep + 1) % a.val_every == 0 or ep == a.epochs - 1:
            pv = predict(model, a.kind, vl, dev)
            m = eval_gate(pv, va) if a.kind == "gate" else eval_small(pv, va)
            del pv
            crit = criterion(a.kind, m)
        torch.save(model.state_dict(), out / f"epoch_{ep}.pt")
        rec = {
            "epoch": ep,
            "train_loss": tot / max(1, n),
            "val": m,
            "criterion": crit,
            "seconds": round(time.time() - t0),
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        if crit is not None and crit > best[0]:
            best = (crit, ep)
    model.load_state_dict(torch.load(out / f"epoch_{best[1]}.pt", map_location="cpu"))
    export(model, a.kind, out / f"{a.kind}.onnx")
    po, provider = predict_onnx(out / f"{a.kind}.onnx", a.kind, vl)
    onnx_val = eval_gate(po, va) if a.kind == "gate" else eval_small(po, va)
    (out / "onnx_val.json").write_text(
        json.dumps({"provider": provider, "val": onnx_val}, indent=1)
    )
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "kind": a.kind,
                "best_epoch": best[1],
                "criterion": best[0],
                "args": vars(a),
                "dataset_manifest_sha256": sha256_file(root / "manifest.json"),
                "dataset_git": man.get("git"),
                "code_sha256": {
                    p.name: sha256_file(p)
                    for p in sorted(Path(__file__).parent.glob("*.py"))
                },
                "onnx_sha256": sha256_file(out / f"{a.kind}.onnx"),
                "torch": torch.__version__,
                "train_tiles": len(tr),
                "val_tiles": len(va),
                "onnx_val_provider": provider,
                "onnx_val_criterion": criterion(a.kind, onnx_val),
            },
            indent=1,
        )
    )
    print("exported", out / f"{a.kind}.onnx", flush=True)


if __name__ == "__main__":
    main()
