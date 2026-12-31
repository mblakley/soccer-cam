"""Train the hare (stage one) on a ``hare_clips/1`` dataset: a small fully convolutional heatmap model.

Input: a crop of ``--crop`` source px (1x, no resize, no scale augmentation; with ``--ball-px`` a
wider crop shrunk to that size where the ball should look large) from each stored window, frames t-k*step .. t+k*step (``--each-side`` k, ``--step``); channels per
``common.build_input`` (RGB of t, grey or colour of the others, frame differences, panorama
position). Output at stride 4: ball heat (sigmoid), sub-cell offset, and ``ball_present`` (the
heat's maximum) for "no ball in this crop".

The ball sits at a random position in the crop (``common.crop_origin``); many crops hold no ball.
Augmentation: horizontal flip (mirrors the position channels) and colour/brightness, the same on
every frame of a sample. Where a sample names the area a person checked (``taught``) or spare balls
(``ignore``), the loss leaves the rest of the crop out. Training games only; held-out and gate games are refused at load. ``--holdout``
(``training/holdouts/hare.json``) is required: the dataset must have been built under the same
lists, no training sample may lie on or beside a held frame, and the manifest records what applied.

``--overfit``: no augmentation, each sample's crop at a fixed seeded offset, scored on those same
training crops at the end; exits 4 unless it fits them (``--overfit-pass``).

Writes ``metrics.jsonl``, ``last.pt``, ``hare.onnx`` (fp32, opset 17, dynamic batch and size, checked
against torch) and ``manifest.json`` (args, input spec, code and dataset hashes).

Usage: python -m training.experiments.hare.train --data DIR --out DIR
       --holdout training/holdouts/hare.json [--overfit] [--epochs 30]
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from training.experiments.hare import run_version
from training.experiments.hare.common import (
    AUGMENTS,
    EXTRA,
    HELD_CLEAR,
    PREPROCESS,
    SCALE,
    SHRINKS,
    STRIDE,
    add_extra_channels,
    augment_frames,
    build_input,
    channel_groups,
    code_hashes,
    crop_origin,
    crop_sides,
    decode_top,
    frame_offsets,
    heat_target,
    holdout_lists,
    n_channels,
    near_held,
    preprocess,
    refuse_role,
    score_predictions,
    sha256_bytes,
    shrink,
    taught_cells,
)
from training.experiments.tile_gate.common import sha256_json, unjpeg
from video_grouper.inference.world_geometry import build_field_geometry


def _worker_init(_):
    cv2.setNumThreads(1)


# ---------------------------------------------------------------- model


def cbr(i, o, s=1, k=3, groups=1):
    return nn.Sequential(
        nn.Conv2d(i, o, k, s, k // 2, groups=groups, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
    )


def dw(i, o, s=1):
    return nn.Sequential(cbr(i, i, s, 3, groups=i), cbr(i, o, 1, 1))


class Hare(nn.Module):
    """Stride-4 heatmap net, a small top-down path over strides 4..32. Crop sides must be
    multiples of 32."""

    def __init__(self, c_in: int, w=(32, 48, 96, 160, 256)):
        super().__init__()
        self.s4 = nn.Sequential(cbr(c_in, w[0], 2), cbr(w[0], w[1], 2), dw(w[1], w[1]))
        self.s8 = nn.Sequential(dw(w[1], w[2], 2), dw(w[2], w[2]))
        self.s16 = nn.Sequential(dw(w[2], w[3], 2), dw(w[3], w[3]), dw(w[3], w[3]))
        self.s32 = nn.Sequential(dw(w[3], w[4], 2), dw(w[4], w[4]))
        self.l16 = cbr(w[4], w[3], k=1)
        self.l8 = cbr(w[3], w[2], k=1)
        self.l4 = cbr(w[2], w[1], k=1)
        self.f4 = nn.Sequential(dw(w[1], 48), dw(48, 48))
        self.heat = nn.Conv2d(48, 1, 1)
        self.off = nn.Conv2d(48, 2, 1)
        nn.init.constant_(self.heat.bias, -4.0)

    def forward(self, x):
        a4 = self.s4(x)
        a8 = self.s8(a4)
        a16 = self.s16(a8)
        a32 = self.s32(a16)
        u = F.interpolate(self.l16(a32), scale_factor=2.0, mode="nearest") + a16
        u = F.interpolate(self.l8(u), scale_factor=2.0, mode="nearest") + a8
        u = F.interpolate(self.l4(u), scale_factor=2.0, mode="nearest") + a4
        f = self.f4(u)
        return self.heat(f), self.off(f)


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- data


def input_spec(a, man) -> dict:
    radius, store = int(man["spec"]["radius"]), int(man["spec"]["store"])
    offs = frame_offsets(a.each_side, a.step, radius)
    if a.crop % 32 or not 32 <= a.crop <= store:
        raise SystemExit(f"refused: crop {a.crop} (multiple of 32, at most {store})")
    aug, pre = ([x for x in v.split(",") if x] for v in (a.aug, a.pre))
    extra = [x for x in a.extra.split(",") if x]
    bad = sorted(set(aug) - set(AUGMENTS)) + sorted(set(pre) - set(PREPROCESS))
    bad += sorted(set(extra) - set(EXTRA))
    if bad:
        raise SystemExit(f"refused: unknown --aug / --pre / --extra names {bad}")
    return {
        "aug": aug,
        "pre": pre,
        "extra": extra,
        "drop": a.channel_drop,
        "offsets": offs,
        "crop": a.crop,
        "diff": a.diff,
        "colour_all": a.colour_all,
        "pos": a.pos,
        "radius": radius,
        "store": store,
        "channels": n_channels(a.each_side, a.diff, a.colour_all, a.pos) + len(extra),
    } | ({"ball_px": a.ball_px} if a.ball_px else {})


def size_crops(items: list, man: dict, spec: dict) -> list:
    """Each sample with the ``side`` its crop covers, from the ball size expected at the middle of
    its stored window. The field outline comes from the game's own ``game.json``, which must hold
    the outline the dataset was built with."""
    if spec["pos"]:
        raise SystemExit("refused: --ball-px does not support --pos")
    if spec["store"] < SHRINKS[-1] * spec["crop"] * 1.25:
        # the ball is at the middle of its window: a crop as wide would always show it there
        raise SystemExit("refused: --ball-px needs wider stored windows")
    fields = {}
    for game in sorted({it["game"] for it in items}):
        info = man["games"][game]
        polygon = json.loads((Path(info["game_dir"]) / "game.json").read_bytes())[
            "field_polygon"
        ]
        if sha256_json(polygon) != info["polygon_sha256"]:
            raise SystemExit(f"refused: the field outline of {game} has changed")
        fields[game] = build_field_geometry(
            np.asarray(polygon, np.float32), image_size=tuple(info["src_size"])
        )
        if not fields[game].valid:
            raise SystemExit(f"refused: no ball size for {game}")
    half = spec["store"] / 2
    return [
        it
        | {
            "side": int(
                crop_sides(
                    fields[it["game"]].expected_ball_diameter_px(
                        np.add(it["window"], half)
                    ),
                    spec["crop"],
                    spec["ball_px"],
                )[0]
            )
        }
        for it in items
    ]


def load_items(root: Path, role: str):
    man = json.loads((root / "manifest.json").read_bytes())
    items = []
    for gid, info in man["games"].items():
        if info["role"] != role:
            continue
        refuse_role(gid, role)
        with open(root / gid / "samples.jsonl") as fh:
            items += [json.loads(line) for line in fh]
    return man, items


def select_training_items(root, man, items, path):
    """Restrict an already holdout-checked dataset to an audited subset.

    The selection can only remove samples, or draw a kept one more often. Resolve indices in dataset order
    and keep the original NPZ indices so the source need not be decoded again.
    """
    data = Path(path).read_bytes()
    selection = json.loads(data)
    manifest = (root / "manifest.json").read_bytes()
    if (
        selection.get("schema") != "hare_training_selection/1"
        or selection.get("dataset_manifest_sha256") != sha256_bytes(manifest)
        or json.loads(manifest) != man
    ):
        raise SystemExit("refused: wrong training selection or dataset")
    train = {g: i for g, i in man["games"].items() if i["role"] == "train"}
    keep = selection.get("keep")
    if not isinstance(keep, dict) or keep.keys() != train.keys():
        raise SystemExit("refused: selection must cover exactly the training games")
    chosen = set()
    checked = []
    for game, info in train.items():
        refuse_role(game, "train", man["holdout"]["games"])
        raw = (root / game / "samples.jsonl").read_bytes()
        if sha256_bytes(raw) != info["samples_jsonl_sha256"]:
            raise SystemExit(f"refused: sample list changed for {game}")
        rows = [json.loads(line) for line in raw.splitlines()]
        ids = keep[game]
        if (
            not isinstance(ids, list)
            or any(type(i) is not int or i < 0 for i in ids)
            or ids != sorted(set(ids))
            or len(rows) != info["samples"]
            or any(
                r["game"] != game or r["role"] != "train" or type(r["i"]) is not int
                for r in rows
            )
            or len({r["i"] for r in rows}) != len(rows)
        ):
            raise SystemExit(f"refused: invalid or duplicate selection for {game}")
        checked.extend(rows)
        chosen.update((game, i) for i in ids)
    selected = [r for r in items if (r["game"], r["i"]) in chosen]
    if checked != items or len(selected) != len(chosen) or not selected:
        raise SystemExit("refused: missing or mismatched training samples")
    if selection.get("reviewed_crops"):
        selected = reviewed_crops(selected, selection["reviewed_crops"], man["spec"])
    if again := selection.get("again"):  # {game: {sample: times more in every epoch}}
        times = {(g, int(i)): n for g, m in again.items() for i, n in m.items()}
        if not times.keys() <= chosen or any(
            type(n) is not int or n < 1 for n in times.values()
        ):
            raise SystemExit("refused: only a kept sample can be drawn more often")
        selected = selected + [
            r for r in selected for _ in range(times.get((r["game"], r["i"]), 0))
        ]
    return selected, sha256_bytes(data)


def reviewed_crops(items, reviews, spec):
    """Revisit a mistake without duplicating rows or changing the answer.

    The negative must be a stored empty window with a visible human ball
    elsewhere at that instant. A distractor in a positive crop stays paired
    with the real ball. Never train on an inferred absence or a model label.
    """
    by_id = {(r["game"], r["i"]): r for r in items}
    used = set()
    for review in reviews:
        game = review["game"]
        key = game, review["sample"]
        source = by_id.get(key)
        truth = by_id.get((game, review["human_sample"]))
        if (
            source is None
            or truth is None
            or truth["label"] != "human"
            or truth["kind"] != "ball"
            or truth["role"] != "train"
            or source["role"] != "train"
            or any(
                source[k] != truth[k] or source[k] != review[k]
                for k in ("t", "seg", "f")
            )
            or (game, source["t"]) in used
        ):
            raise SystemExit("refused: missing, repeated or mismatched reviewed frame")
        used.add((game, source["t"]))
        size = review["size"]
        origin = review["origin"]
        if (
            type(size) is not int
            or size <= 0
            or len(origin) != 2
            or any(
                type(v) is not int or v < 0 or v + size > spec["store"] for v in origin
            )
        ):
            raise SystemExit("refused: reviewed crop out of bounds")
        corner = np.add(source["window"], origin)
        point = np.asarray(review["target_source_xy"], dtype=float) - corner
        ball = np.add(truth["window"], truth["ball_store"]) - corner
        if (
            point.shape != (2,)
            or not np.all((0 <= point) & (point < size))
            or not np.isfinite(ball).all()
            or np.linalg.norm(point - ball) < 40
        ):
            raise SystemExit("refused: distractor lacks clear separation")
        if review["kind"] == "empty":
            valid = (
                source["kind"] == "empty"
                and source["ball_store"] is None
                and np.any((ball < -32) | (ball >= size + 32))
            )
        elif review["kind"] == "rival":
            valid = source is truth and np.all((8 <= ball) & (ball < size - 8))
        else:
            valid = False
        if not valid:
            raise SystemExit("refused: reviewed crop conflicts with the real ball")
        by_id[key] = source | {"reviewed_view": (size, tuple(origin))}
    return [by_id[r["game"], r["i"]] for r in items]


def check_holdout(man: dict, items: list, path) -> dict:
    """The dataset's recorded hold-out, after checking it against the one asked for, and that no training sample shows a game
    held now or lies beside a held frame. Games may have been added to the list since the dataset was built: none of them may
    be in it. A game taken off the list, or other sets, whose frames the dataset does not record, is refused."""
    sets, games = holdout_lists(path)
    rec = man.get("holdout")
    if not rec:
        raise SystemExit(
            "refused: the dataset records no hold-out; build it again with --holdout"
        )
    if rec["sets"] != sets or not set(rec["games"]) <= set(games):
        raise SystemExit("refused: the dataset was built under another hold-out list")
    if late := sorted(man["games"].keys() & (set(games) - set(rec["games"]))):
        raise SystemExit(f"refused: the dataset has games held since: {late}")
    clear = rec.get("clear")
    if clear is None or clear < HELD_CLEAR:
        raise SystemExit(f"refused: the dataset kept {clear} frames off held ones")
    bare = sorted(g for g, i in man["games"].items() if "held_frames" not in i)
    if bare:
        raise SystemExit(f"refused: the dataset records no held frames for {bare}")
    held = {g: set(i["held_frames"]) for g, i in man["games"].items()}
    for it in items:
        if it["game"] in games or near_held(held[it["game"]], it["t"], clear):
            raise SystemExit(f"refused: held frame in training: {it['game']} {it['t']}")
    return rec


def gain_bias(crops: dict, gain: np.ndarray, bias: float) -> dict:
    """``{offset: BGR uint8}`` with ``clip(pixel * gain + bias)`` per colour channel, truncated to
    uint8. Every pixel value has one result, so it is worked out once per value and looked up:
    the same bytes as doing the arithmetic on each pixel, several times faster."""
    values = np.arange(256, dtype=np.float32)[:, None]
    lut = np.clip(values * gain + bias, 0, 255).astype(np.uint8).reshape(256, 1, 3)
    return {o: cv2.LUT(np.ascontiguousarray(f), lut) for o, f in crops.items()}


def unpacked_dir(folder, root: Path, items, spec: dict) -> Path:
    """Where this dataset's unpacked windows are kept. Refuses if they would not fit on the disk."""
    used = "_".join(str(o) for o in spec["offsets"])
    place = (
        Path(folder)
        / f"{sha256_bytes((root / 'manifest.json').read_bytes())[:12]}_{used}"
    )
    place.mkdir(parents=True, exist_ok=True)
    kept = len(list(place.glob("*/*.npy")))
    size = len(spec["offsets"]) * spec["store"] ** 2 * 3
    need = max(0, len(items) - kept) * size + 10 * 2**30
    if shutil.disk_usage(place).free < need:
        raise SystemExit(f"refused: {place} needs {need / 2**30:.0f} GB free")
    return place


class Crops(torch.utils.data.Dataset):
    """One sample = (input C x crop x crop, heat 1 x n x n, offset 2 x n x n, mask 1 x n x n,
    present, taught cells n x n, ball crop px (-1, -1 when empty)). With ``unpacked``, a window's
    pictures are written there as plain pixels the first time, and later only the crop is read."""

    def __init__(
        self,
        root: Path,
        items,
        spec: dict,
        augment: bool,
        seed: int = 0,
        off=(),
        unpacked: Path | None = None,
    ):
        self.root, self.items, self.spec, self.off = root, items, spec, off
        self.unpacked = unpacked
        self.augment, self.seed = augment, seed

    def __len__(self):
        return len(self.items)

    def frames(self, it) -> dict:
        sp = self.spec
        plain = self.unpacked and self.unpacked / it["game"] / f"{it['i']}.npy"
        if plain and plain.is_file():
            return dict(zip(sp["offsets"], np.load(plain, mmap_mode="r"), strict=True))
        with np.load(self.root / it["game"] / "samples" / f"{it['i']}.npz") as z:
            frames = {
                o: unjpeg(z[f"f{o + sp['radius']}"], False) for o in sp["offsets"]
            }
        if plain:
            plain.parent.mkdir(exist_ok=True)
            part = plain.with_suffix(".tmp")
            with open(part, "wb") as f:
                np.save(f, np.stack([frames[o] for o in sp["offsets"]]))
            part.replace(plain)
        return frames

    def __getitem__(self, i):
        it, sp = self.items[i], self.spec
        # augmented draws differ from epoch to epoch but repeat for a seed: torch's generator
        # is seeded by the run (in each loader worker, from the loader's own seeded generator)
        draw = [int(torch.randint(0, 2**31, (1,)))] if self.augment else []
        rng = np.random.default_rng([self.seed, i, *draw])
        c = sp["crop"]
        side = it.get("side", c)  # source px the crop covers; shrunk to c
        if self.augment and "scale" in sp.get("aug", []):
            side = int(round(side * rng.uniform(*SCALE)))
        k = c / side
        frames = self.frames(it)
        ball = it["ball_store"]
        # a find that is taught as "not the ball" can name its place, so that every crop shows it
        ox, oy = crop_origin(rng, ball or it.get("around"), sp["store"], side)
        # Keep the ordinary random view on half of the draws. A stored example
        # still contributes just once per epoch. Evaluation never uses this.
        if self.augment and (view := it.get("reviewed_view")) is not None:
            if view[0] != side:
                raise ValueError(
                    "Reviewed view requires its original training crop size"
                )
            if draw[0] % 2 == 0:
                ox, oy = view[1]
        crops = {
            o: shrink(f[oy : oy + side, ox : ox + side], c) for o, f in frames.items()
        }
        bc = None if ball is None else ((ball[0] - ox) * k, (ball[1] - oy) * k)
        box, spares = it.get("taught"), it.get("ignore") or ()
        taught = taught_cells(
            box and [v * k for v in box],
            [[v * k for v in spare] for spare in spares],
            (ox * k, oy * k),
            c,
        )
        fw, fh = it["frame_wh"]
        x0, y0 = it["window"][0] + ox, it["window"][1] + oy
        if self.augment:
            if rng.random() < 0.5:
                crops = {o: f[:, ::-1] for o, f in crops.items()}
                bc = None if bc is None else (c - bc[0], bc[1])
                x0 = fw - x0 - c
                taught = taught[:, ::-1].copy()
            gain = rng.uniform(0.75, 1.3) * rng.uniform(0.9, 1.1, 3)
            bias = rng.uniform(-20, 20)
            crops = gain_bias(crops, gain, bias)
            crops = augment_frames(crops, sp.get("aug", []), rng)
        crops = {
            o: preprocess(np.ascontiguousarray(f), sp.get("pre", []))
            for o, f in crops.items()
        }
        x = build_input(
            crops,
            sp["offsets"],
            sp["diff"],
            sp["colour_all"],
            (x0, y0, fw, fh) if sp["pos"] else None,
        )
        x = add_extra_channels(x, crops, sp.get("extra", []))
        if self.augment and sp.get("drop", 0):
            # blank whole groups at random, so the model can do without any one of them
            for chans in channel_groups(sp).values():
                if rng.random() < sp["drop"]:
                    x[chans] = 0.0
        for name in self.off:
            x[channel_groups(sp)[name]] = 0.0
        heat, off, mask = heat_target(bc, c)
        return (
            torch.from_numpy(x),
            torch.from_numpy(heat)[None],
            torch.from_numpy(off),
            torch.from_numpy(mask)[None],
            torch.tensor(0.0 if bc is None else 1.0),
            torch.from_numpy(taught)[None],
            torch.tensor([-1.0, -1.0] if bc is None else list(bc), dtype=torch.float32),
        )


# ---------------------------------------------------------------- loss and evaluation


def losses(heat_logit, off, heat_t, off_t, mask, present, taught):
    # the ball's own cell always counts
    use = torch.maximum(taught, mask)
    p = torch.sigmoid(heat_logit).clamp(1e-6, 1 - 1e-6)
    peak = mask > 0
    pos = -((1 - p) ** 2) * torch.log(p) * peak
    neg = -((1 - heat_t) ** 4) * p**2 * torch.log(1 - p) * (~peak) * use
    l_heat = (pos.sum() + neg.sum()) / peak.sum().clamp(min=1)
    l_present = F.binary_cross_entropy_with_logits(
        heat_logit.masked_fill(use == 0, -20.0).flatten(1).amax(1), present
    )
    l_off = (F.l1_loss(off, off_t, reduction="none") * mask).sum() / mask.sum().clamp(
        min=1
    )
    return l_heat + l_present + l_off


@torch.no_grad()
def predict(model, loader, dev):
    """fp32 (no autocast): per sample (x, y, score, present) in crop px, and the ball crop px."""
    model.eval()
    preds, balls = [], []
    for x, *_, bc in loader:
        h, o = model(x.to(dev, non_blocking=True))
        h, o = torch.sigmoid(h).cpu().numpy(), o.cpu().numpy()
        for k in range(len(h)):
            px, py, s = decode_top(h[k, 0], o[k])
            preds.append((px, py, s, float(h[k, 0].max())))
        balls += [None if b[0] < 0 else (float(b[0]), float(b[1])) for b in bc.numpy()]
    return preds, balls


def evaluate(preds, balls, items) -> dict:
    meta = [
        {"ball_crop": b, "band": it["band"]} for b, it in zip(balls, items, strict=True)
    ]
    return score_predictions(preds, meta)


class Wrapped(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        h, o = self.m(x)
        h = torch.sigmoid(h)
        return h, o, h.flatten(1).amax(1)


def export(model, spec, path: Path) -> float:
    """fp32 ONNX; returns the largest |onnx - torch| heat difference on a random batch."""
    import onnxruntime as ort  # noqa: PLC0415

    # the wrapper itself must be in eval mode: the exporter restores the top module's mode after
    # tracing, which would put a train-mode wrapper's BatchNorm layers back into training
    w = Wrapped(model.float().cpu()).eval()
    c, n = spec["crop"], spec["channels"]
    torch.onnx.export(
        w,
        torch.zeros(2, n, c, c),
        str(path),
        input_names=["crops"],
        output_names=["heat", "offset", "ball_present"],
        dynamic_axes={
            "crops": {0: "n", 2: "h", 3: "w"},
            "heat": {0: "n", 2: "hh", 3: "ww"},
            "offset": {0: "n", 2: "hh", 3: "ww"},
            "ball_present": {0: "n"},
        },
        opset_version=17,
        dynamo=False,
    )
    x = torch.randn(3, n, c, c)
    with torch.no_grad():
        ref = w.eval()(x)[0].numpy()
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(["heat"], {"crops": x.numpy()})[0]
    return float(np.abs(got - ref).max())


# ---------------------------------------------------------------- main


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--selection", help="Optional SHA-bound training subset JSON")
    ap.add_argument(
        "--require-clean",
        action="store_true",
        help="Require an unchanged clean Git revision for a recorded run",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--holdout", required=True, help="the committed training/holdouts/hare.json"
    )
    ap.add_argument("--each-side", type=int, default=1, help="frames each side of t")
    ap.add_argument(
        "--step", type=int, default=2, help="frames between the stacked frames"
    )
    ap.add_argument("--diff", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--colour-all", action="store_true", help="colour on every frame")
    ap.add_argument("--pos", action="store_true", help="panorama x, y channels")
    ap.add_argument("--aug", default="", help=f"comma list of {','.join(AUGMENTS)}")
    ap.add_argument(
        "--pre", default="", help=f"input filters, comma list of {','.join(PREPROCESS)}"
    )
    ap.add_argument(
        "--extra",
        default="",
        help=f"added channels, comma list of {','.join(EXTRA)}",
    )
    ap.add_argument(
        "--channel-drop",
        type=float,
        default=0.0,
        help="chance per sample of blanking each channel group in training",
    )
    ap.add_argument("--crop", type=int, default=384, help="crop side in source px")
    ap.add_argument(
        "--ball-px",
        type=float,
        default=0.0,
        help="shrink crops where the ball should be larger than this; 0 keeps every crop at 1x",
    )
    ap.add_argument(
        "--min-ball-px",
        type=float,
        default=0.0,
        help="drop positives whose human-drawn size is below this",
    )
    ap.add_argument(
        "--drop-label",
        default="",
        help="comma list of sample labels to leave out, e.g. mined (to train the same data without them)",
    )
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument(
        "--unpacked",
        help="folder for the windows as plain pixels, so that they are unpacked only once "
        "(same training, less waiting; about 5 MB a sample for three 768 px pictures)",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-items", type=int, default=0, help="cap training samples")
    ap.add_argument("--overfit", action="store_true")
    ap.add_argument(
        "--overfit-pass",
        type=float,
        default=0.9,
        help="overfit: share of training balls within 15 px (score >= 0.5) needed",
    )
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    root, out = Path(a.data), Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refused: {out} is not empty (no resume; pick a new folder)")
    version = run_version.capture(a)
    man, items = load_items(root, "train")
    held = check_holdout(man, items, a.holdout)
    selection_sha = None
    if a.selection:
        items, selection_sha = select_training_items(root, man, items, a.selection)
    spec = input_spec(a, man)
    if a.min_ball_px > 0:
        sized = [it for it in items if it.get("d_px")]
        if not sized:
            raise SystemExit(
                "refused: --min-ball-px set but no training sample has a human ball size"
            )
        items = [
            it for it in items if not (it.get("d_px") and it["d_px"] < a.min_ball_px)
        ]
    if a.drop_label:
        drop = set(a.drop_label.split(","))
        items = [it for it in items if it.get("label") not in drop]
    if a.max_items:
        rng = np.random.default_rng(a.seed)
        items = [items[i] for i in sorted(rng.permutation(len(items))[: a.max_items])]
    if not items:
        raise SystemExit("refused: no training samples")
    if a.ball_px:
        items = size_crops(items, man, spec)
    unpacked = a.unpacked and unpacked_dir(a.unpacked, root, items, spec)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    augment = not a.overfit
    dl = torch.utils.data.DataLoader(
        Crops(root, items, spec, augment, a.seed, unpacked=unpacked),
        a.batch,
        shuffle=True,
        num_workers=a.workers,
        pin_memory=dev.type == "cuda",
        drop_last=len(items) > a.batch,
        persistent_workers=a.workers > 0,
        worker_init_fn=_worker_init,
        generator=torch.Generator().manual_seed(a.seed),
    )
    model = Hare(spec["channels"]).to(dev)
    print(
        f"params {n_params(model)}, {len(items)} training samples, input {spec}",
        flush=True,
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=a.lr, weight_decay=0.0 if a.overfit else 1e-4
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, total_steps=a.epochs * len(dl), pct_start=0.1
    )
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    log = open(out / "metrics.jsonl", "a")
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        tot, n = 0.0, 0
        for batch in dl:
            x, *targets = (v.to(dev, non_blocking=True) for v in batch[:-1])
            with torch.autocast(dev.type, enabled=amp):
                h, o = model(x)
            loss = losses(h.float(), o.float(), *targets)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss)
            n += 1
        rec = {
            "epoch": ep,
            "train_loss": tot / max(1, n),
            "seconds": round(time.time() - t0),
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        # every epoch kept, numbered by epochs completed; neither line draws random numbers
        torch.save(model.state_dict(), out / f"epoch{ep + 1:02d}.pt")
        with open(out / "metrics.csv", "a") as table:
            if ep == 0:
                table.write(",".join(rec) + "\n")
            table.write(",".join(str(v) for v in rec.values()) + "\n")
    torch.save(model.state_dict(), out / "last.pt")
    # the training samples at fixed seeded offsets, no augmentation (the overfit check's numbers)
    del dl
    # a checked wrong find may have the ball elsewhere in its crop, so it is not an empty crop
    whole = [it for it in items if not it.get("taught")]
    fixed = torch.utils.data.DataLoader(
        Crops(root, whole, spec, False, a.seed), a.batch, num_workers=min(4, a.workers)
    )
    train_fit = evaluate(*predict(model, fixed, dev), whole)
    print("train (fixed offsets):", json.dumps(train_fit), flush=True)
    diff = export(model, spec, out / "hare.onnx")
    if diff > 1e-3:
        raise SystemExit(f"ONNX export differs from torch by {diff}")
    for done in (10, 15, 20, 25):
        if done <= a.epochs:
            earlier = Hare(spec["channels"])
            earlier.load_state_dict(
                torch.load(out / f"epoch{done:02d}.pt", map_location="cpu")
            )
            if export(earlier, spec, out / f"hare-epoch{done:02d}.onnx") > 1e-3:
                raise SystemExit(f"ONNX export of epoch {done} differs from torch")
    manifest = {
        "schema": "hare_run/1",
        "provenance": version,
        "args": vars(a),
        "input": spec,
        "params": n_params(model),
        "stride": STRIDE,
        "holdout": held,
        "train_samples": len(items),
        "selection_sha256": selection_sha,
        "train_fit_fixed_offsets": train_fit,
        "onnx_max_abs_diff": diff,
        "onnx_sha256": sha256_bytes((out / "hare.onnx").read_bytes()),
        "dataset_manifest_sha256": sha256_bytes((root / "manifest.json").read_bytes()),
        "dataset_git": man.get("git"),
        "dataset_smoke": man.get("smoke"),
        "code_sha256": code_hashes(),
        "torch": torch.__version__,
        "seconds": round(time.time() - t0),
    }
    if a.overfit:
        got = train_fit["positives"].get("within_15_at_0.5", 0.0)
        ff = train_fit["empty_crops"].get("false_find_at_0.5")
        manifest["overfit_pass"] = bool(
            got >= a.overfit_pass and (ff is None or ff <= 1 - a.overfit_pass)
        )
    if a.require_clean:
        run_version.check_unchanged(version)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("exported", out / "hare.onnx", flush=True)
    if a.overfit and not manifest["overfit_pass"]:
        raise SystemExit(4)


if __name__ == "__main__":
    main()
