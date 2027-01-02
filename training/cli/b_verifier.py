"""A small crop verifier that re-scores detector-B candidates, cross-fitted by half.

B scores some fixed things (spectators on a goal line, feet, a spare ball) above a real far ball.
The verifier is a small CNN on a 48x48 crop around each candidate; a candidate's new score is
``sqrt(B score x verifier probability)``. It never sees the half it re-scores through labels:

- training data for the model that re-scores half H:
  - ball crops from the detector's tile set (``--tiles``: COCO ``train``/``valid`` tiles of
    560 source px), games in ``--tile-games`` only, and two background crops per tile at least
    40 px from any ball;
  - the other half's human-set ball crops (positives), and that half's candidates near a label's
    frame but farther than the match radius from the ball (negatives);
  - label-free "fixed spot" negatives: candidates at a place where B keeps responding
    (``fixed_spots``; no label is read), from the other half and (arm ``self``) from half H
    itself;
- frames in ``--exclude`` (global, half-open) are never trained on.

Writes, per arm, both halves re-scored as dense acquisition dirs (same receipts, blocks with the
new scores) that ``clip_framer.load_dense_half`` reads, plus ``report.json`` (training counts,
losses, and the label-free summary of the score change).

    python -m training.cli.b_verifier --dense h1=<dir> --dense h2=<dir> --crops h1=<dir> \
        --crops h2=<dir> --game-json game.json --tiles <tiles dir> --tile-games a,b \
        --exclude 7416:13356 --output <dir>
"""

import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from training.cli.b_candidate_crops import CROP, crop_at, read_blocks
from training.data_prep import game_use
from training.data_prep.game_sidecars import held_global_frames
from training.data_prep.holdout_args import add_holdout_args, holdout_from_args
from video_grouper.inference.world_geometry import build_field_geometry

UPDATES_PER_S = 19.66 / 4  # Fairport 05.30: 19.66 fps, B every 4th frame
SPOT_PX = 40.0  # a fixed spot: candidates within this many px of each other
SPOT_WINDOW_S = (
    30.0  # ... present in at least SPOT_SHARE of the updates within +/- this window
)
SPOT_SHARE = 0.4
SPOT_MAX = 6000  # fixed-spot negatives sampled per half
MATCH_PX = (
    40.0  # floor of the match radius, as the dev scorer: max(40, 3 x expected diameter)
)
EPOCHS = 12
BATCH = 256
SEED = 0
TILE_FRAME = re.compile(r"_(?P<frame>\d+)_\d+_\d+\.jpg$")  # <game>_<frame>_<x>_<y>.jpg


class Verifier(nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1),
                nn.BatchNorm2d(o),
                nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1),
                nn.BatchNorm2d(o),
                nn.ReLU(inplace=True),
            )

        self.net = nn.Sequential(
            block(3, 32),
            nn.MaxPool2d(2),
            block(32, 64),
            nn.MaxPool2d(2),
            block(64, 128),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def to_tensor(crops, device):
    return torch.as_tensor(crops, device=device).permute(0, 3, 1, 2).float() / 255.0


def augment(x, gen):
    """Random horizontal flip, +/-4 px shift and brightness/contrast jitter, on a batch."""
    n = len(x)
    flip = torch.rand(n, generator=gen, device="cpu") < 0.5
    x = torch.where(flip.to(x.device)[:, None, None, None], x.flip(3), x)
    dx, dy = (int(v) for v in torch.randint(-4, 5, (2,), generator=gen))
    x = torch.roll(x, shifts=(dy, dx), dims=(2, 3))
    gain = (0.8 + 0.4 * torch.rand(n, 1, 1, 1, generator=gen)).to(x.device)
    bias = (0.1 * torch.rand(n, 1, 1, 1, generator=gen) - 0.05).to(x.device)
    return (x * gain + bias).clamp(0, 1)


def fixed_spots(balls, width, height, floor=0.1):
    """Boolean ``(updates, 12)``: a candidate at a spot where B keeps responding."""
    n = len(balls)
    cell = SPOT_PX
    gx = np.floor(balls[:, :, 0] * width / cell).astype(int)
    gy = np.floor(balls[:, :, 1] * height / cell).astype(int)
    live = balls[:, :, 2] >= floor
    cols, rows = int(width // cell) + 2, int(height // cell) + 2
    occupied = np.zeros((n, rows, cols), bool)
    u, k = np.nonzero(live)
    occupied[u, gy[u, k], gx[u, k]] = True
    near = occupied.copy()  # a 3x3 neighbourhood counts as the same spot
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                near |= np.roll(np.roll(occupied, dy, 1), dx, 2)
    half = int(SPOT_WINDOW_S * UPDATES_PER_S)
    csum = np.concatenate(
        [np.zeros((1, rows, cols), np.int32), np.cumsum(near, 0, dtype=np.int32)]
    )
    lo = np.clip(np.arange(n) - half, 0, n)
    hi = np.clip(np.arange(n) + half + 1, 0, n)
    share = (csum[hi] - csum[lo]) / (hi - lo)[:, None, None]
    out = np.zeros(live.shape, bool)
    out[u, k] = share[u, gy[u, k], gx[u, k]] >= SPOT_SHARE
    return out


class Half:
    """One dense half with its candidate and label crops."""

    def __init__(self, name, dense, crops, geometry, exclude, held=frozenset()):
        self.name, self.dense = name, Path(dense)
        src = json.loads((self.dense / "source.json").read_bytes())
        self.width, self.height = src["dimensions"]
        self.offset, self.stride = src["global_offset"], src["stride"]
        self.balls = read_blocks(self.dense)
        self.frames = self.offset + self.stride * np.arange(len(self.balls))
        crops = Path(crops)
        receipt = json.loads((crops / "crops.json").read_bytes())
        if receipt["dense_source_sha"] != src["source_sha_expected"]:
            raise SystemExit(f"{name}: crops were not cut from this dense half")
        self.rows = np.load(crops / "rows.npy", mmap_mode="r")
        self.index = np.load(crops / "rows-index.npy")
        self.label_crops = np.load(crops / "labels.npy")
        self.labels = json.loads((crops / "labels.json").read_bytes())
        self.slot = {(int(u), int(k)): i for i, (u, k) in enumerate(self.index)}
        self.held = np.isin(self.frames, sorted(held))  # held-out frames, per update
        self.keep = ~((self.frames >= exclude[0]) & (self.frames < exclude[1]))
        self.keep &= ~self.held
        self.label_keep = np.asarray(
            [
                not exclude[0] <= r["frame"] < exclude[1] and r["frame"] not in held
                for r in self.labels
            ],
            bool,
        )
        pts = np.asarray([[r["x"], r["y"]] for r in self.labels], float).reshape(-1, 2)
        self.radius = (
            np.maximum(MATCH_PX, 3 * geometry.expected_ball_diameter_px(pts))
            if len(pts)
            else np.zeros(0)
        )
        self.spots = fixed_spots(self.balls, self.width, self.height)

    def px(self, u, k):
        return self.balls[u, k, 0] * self.width, self.balls[u, k, 1] * self.height

    def labelled_negatives(self):
        """Candidates on the update nearest each kept label (within 2 frames) outside its radius."""
        out = []
        for j, r in enumerate(self.labels):
            if not self.label_keep[j]:
                continue
            u = int(np.argmin(np.abs(self.frames - r["frame"])))
            if abs(self.frames[u] - r["frame"]) > 2 or self.held[u]:
                continue
            for k in range(12):
                if self.balls[u, k, 2] <= 0:
                    continue
                x, y = self.px(u, k)
                if np.hypot(x - r["x"], y - r["y"]) > self.radius[j]:
                    out.append(self.slot[(u, k)])
        return out

    def labelled_positives(self):
        """Candidates on the update nearest a kept label (within 2 frames) within 12 px of it."""
        out = []
        for j, r in enumerate(self.labels):
            if not self.label_keep[j]:
                continue
            u = int(np.argmin(np.abs(self.frames - r["frame"])))
            if abs(self.frames[u] - r["frame"]) > 2 or self.held[u]:
                continue
            for k in range(12):
                if self.balls[u, k, 2] > 0:
                    x, y = self.px(u, k)
                    if np.hypot(x - r["x"], y - r["y"]) <= 12:
                        out.append(self.slot[(u, k)])
        return out

    def spot_negatives(self, rng):
        """Label-free fixed-spot candidates outside excluded frames, sampled to ``SPOT_MAX``."""
        u, k = np.nonzero(self.spots & self.keep[:, None])
        pick = rng.permutation(len(u))[:SPOT_MAX]
        return [
            self.slot[(int(a), int(b))] for a, b in zip(u[pick], k[pick], strict=True)
        ]


def tile_crops(tiles_dir, games, rng, held=None):
    """Ball crops (positives) and background crops (negatives) from COCO tiles of ``games``.
    ``held`` is ``{game_id: {global frame}}``: no tile of those frames is used."""
    pos, neg = [], []
    for split in ("train", "valid"):
        coco = json.loads(
            (Path(tiles_dir) / split / "_annotations.coco.json").read_bytes()
        )
        anns: dict[int, list] = {}
        for a in coco["annotations"]:
            anns.setdefault(a["image_id"], []).append(a["bbox"])
        for im in coco["images"]:
            game = im["game_id"]  # the tile writer records it; never parse the name
            if game not in games:
                continue
            if held and held.get(game):
                frame = TILE_FRAME.search(im["file_name"])
                if frame is None:
                    raise SystemExit(
                        f"tile {im['file_name']}: no frame number to check against the hold-out"
                    )
                if int(frame["frame"]) in held[game]:
                    continue
            img = cv2.imread(str(Path(tiles_dir) / split / im["file_name"]))
            if img is None:
                raise SystemExit(f"unreadable tile {im['file_name']}")
            centres = [(x + w / 2, y + h / 2) for x, y, w, h in anns.get(im["id"], [])]
            for cx, cy in centres:
                pos.append(crop_at(img, cx, cy))
            for _ in range(2):
                cx, cy = (
                    rng.uniform(24, img.shape[1] - 24),
                    rng.uniform(24, img.shape[0] - 24),
                )
                if all(np.hypot(cx - a, cy - b) >= 40 for a, b in centres):
                    neg.append(crop_at(img, cx, cy))
    return np.asarray(pos, np.uint8).reshape(-1, CROP, CROP, 3), np.asarray(
        neg, np.uint8
    ).reshape(-1, CROP, CROP, 3)


def train(pos, neg, device, log):
    """Fit a Verifier on uint8 crops; positives drawn as a quarter of every batch."""
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    model = Verifier().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = EPOCHS * max(1, len(neg) // (BATCH * 3 // 4))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    np_rng = np.random.default_rng(SEED)
    n_pos, n_neg = BATCH // 4, BATCH - BATCH // 4
    model.train()
    for step in range(steps):
        bp = pos[np_rng.integers(0, len(pos), n_pos)]
        bn = neg[np_rng.integers(0, len(neg), n_neg)]
        x = augment(to_tensor(np.concatenate([bp, bn]), device), gen)
        y = torch.cat([torch.ones(n_pos), torch.zeros(n_neg)]).to(device)
        loss = nn.functional.binary_cross_entropy_with_logits(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite verifier loss")
        if step % 200 == 0 or step == steps - 1:
            log.append({"step": step, "of": steps, "loss": float(loss)})
            print(json.dumps(log[-1]), flush=True)
    return model.eval()


@torch.inference_mode()
def predict(model, crops, device, batch=2048):
    out = np.zeros(len(crops), np.float32)
    for i in range(0, len(crops), batch):
        out[i : i + batch] = (
            torch.sigmoid(model(to_tensor(np.asarray(crops[i : i + batch]), device)))
            .cpu()
            .numpy()
        )
    return out


def write_half(half, probs, out_dir):
    """A copy of the dense half with each candidate's score set to sqrt(B score x probability)."""
    out_dir.mkdir(parents=True)
    for name in ("source.json", "result.json"):
        shutil.copy2(half.dense / name, out_dir / name)
    balls = half.balls.copy()
    u, k = half.index[:, 0], half.index[:, 1]
    balls[u, k, 2] = np.sqrt(balls[u, k, 2] * probs)
    (out_dir / "blocks").mkdir()
    for block in sorted((half.dense / "blocks").glob("frames-*.npz")):
        start = int(block.stem.split("-")[1]) // half.stride
        with np.load(block) as data:
            arrays = {key: data[key] for key in data.files}
        arrays["ball"] = balls[start : start + len(arrays["ball"])]
        np.savez(out_dir / "blocks" / block.name, **arrays)
    return balls


def _sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_holdout(holdout, game_id, tile_games, crops):
    """Refuse a held-out game, and label crops cut under another hold-out list."""
    for game in sorted({str(game_id)} | tile_games):
        game_use.require(game, "train")
    held = sorted(holdout.games & ({game_id} | tile_games))
    if held:
        raise SystemExit(f"held-out games in the training data: {held}")
    for half, path in crops.items():
        applied = json.loads((Path(path) / "crops.json").read_bytes()).get("holdout")
        if applied is None or applied["sha256"] != holdout.sha256:
            raise SystemExit(
                f"{half}: its label crops were not cut with this hold-out list; cut them again"
            )


def held_frames_by_game(holdout, game, tile_games, registry_path):
    """``{game_id: {global frame}}`` held out of the dense game and the tile games."""
    out = {}
    dense = game.get("game_id")
    if holdout.frames.get(dense):
        out[dense] = held_global_frames(holdout, dense, game["segments"])
    others = sorted((set(holdout.frames) & tile_games) - set(out))
    if others:
        registry = json.loads(Path(registry_path).read_text(encoding="utf-8-sig"))
        folders = {g["game_id"]: g.get("path") for g in registry}
        for gid in others:
            text = (Path(folders[gid]) / "game.json").read_text(
                encoding="utf-8", errors="ignore"
            )
            out[gid] = held_global_frames(holdout, gid, json.loads(text)["segments"])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dense", action="append", required=True, help="h1=<dir> (twice)")
    p.add_argument("--crops", action="append", required=True, help="h1=<dir> (twice)")
    p.add_argument("--game-json", type=Path, required=True)
    p.add_argument("--tiles", type=Path, required=True)
    p.add_argument("--tile-games", required=True)
    p.add_argument("--exclude", required=True, help="global start:end never trained on")
    p.add_argument("--output", type=Path, required=True)
    add_holdout_args(p)
    args = p.parse_args()
    holdout = holdout_from_args(args)

    started = time.monotonic()
    device = "cuda"
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    dense = dict(a.split("=", 1) for a in args.dense)
    crops = dict(a.split("=", 1) for a in args.crops)
    if sorted(dense) != ["h1", "h2"] or sorted(crops) != ["h1", "h2"]:
        raise SystemExit("give h1 and h2 for both --dense and --crops")
    exclude = tuple(int(v) for v in args.exclude.split(":"))
    game_use.require(args.game_json, "train")
    game = json.loads(args.game_json.read_bytes())
    tile_games = set(args.tile_games.split(","))
    check_holdout(holdout, game.get("game_id"), tile_games, crops)
    geometry = build_field_geometry(
        np.asarray(game["field_polygon"], float).reshape(-1, 2)
    )
    held = held_frames_by_game(holdout, game, tile_games, args.registry)
    dense_held = held.get(game.get("game_id"), frozenset())
    halves = {
        h: Half(h, dense[h], crops[h], geometry, exclude, dense_held)
        for h in ("h1", "h2")
    }
    rng = np.random.default_rng(SEED)
    tile_pos, tile_neg = tile_crops(args.tiles, tile_games, rng, held)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "tile_positives": len(tile_pos),
        "tile_negatives": len(tile_neg),
        "arms": {},
    }

    parts = {}
    for h, half in halves.items():
        lab = half.label_crops[half.label_keep]
        parts[h] = {
            "pos": np.concatenate([lab, half.rows[sorted(half.labelled_positives())]]),
            "neg": np.asarray(half.rows[sorted(half.labelled_negatives())]),
            "spot": np.asarray(half.rows[sorted(half.spot_negatives(rng))]),
        }
    for arm in ("cross", "self"):
        report["arms"][arm] = {}
        for h, half in halves.items():
            other = parts["h2" if h == "h1" else "h1"]
            pos = np.concatenate([tile_pos, other["pos"]])
            negs = [tile_neg, other["neg"], other["spot"]]
            if arm == "self":
                negs.append(parts[h]["spot"])
            neg = np.concatenate(negs)
            log: list = []
            model = train(pos, neg, device, log)
            probs = predict(model, half.rows, device)
            balls = write_half(half, probs, args.output / arm / h)
            torch.save(
                model.state_dict(), args.output / arm / f"verifier-scores-{h}.pt"
            )
            before, after = half.balls[:, :, 2], balls[:, :, 2]
            report["arms"][arm][h] = {
                "positives": len(pos),
                "negatives": len(neg),
                "counts": {
                    "other_half_labels": int(len(other["pos"])),
                    "other_half_label_negatives": int(len(other["neg"])),
                    "other_half_spots": int(len(other["spot"])),
                    "own_half_spots": int(len(parts[h]["spot"]))
                    if arm == "self"
                    else 0,
                },
                "final_loss": log[-1]["loss"],
                "rows_at_0.3": [int((before >= 0.3).sum()), int((after >= 0.3).sum())],
                "spot_rows_at_0.3": [
                    int((before[half.spots] >= 0.3).sum()),
                    int((after[half.spots] >= 0.3).sum()),
                ],
                "weights_sha256": _sha256(
                    args.output / arm / f"verifier-scores-{h}.pt"
                ),
            }
            print(arm, h, json.dumps(report["arms"][arm][h]), flush=True)
    report["seconds"] = round(time.monotonic() - started, 1)
    report["exclude"] = list(exclude)
    report["tile_games"] = sorted(tile_games)
    report["holdout"] = holdout.record()
    (args.output / "report.json").write_text(json.dumps(report, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
