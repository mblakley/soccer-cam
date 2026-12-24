"""Tune the shirt-number reader on a game's own confidently numbered tracks.

The examples are crops of tracks that the published reader's reads already vote a
number for: the crops that read as that number, and their neighbours in time, which
show the same shirt at angles the published reader misses. Read with the result by
``numbers --weights`` and name tracks by ``numbers.sure_number``::

    uv run --with torch --with torchvision --with timm --with pytorch-lightning \
        --with nltk python -m training.player_tracks.finetune_numbers \
        --folders NEWEST OLDER --whole game-tracks.json --camera camera.json \
        --game-json game.json --roster roster.csv --output reader.pt
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from training.player_tracks.numbers import clean, load_reader, vote

NEIGHBOURS = 3  # crops either side of one that read as the track's number
PER_TRACK = 150
PER_NUMBER = 1500


def examples(raw, rng, allowed=None):
    """``(number, positions)`` to train on from one track's reads, or ``None``.

    ``raw`` holds one ``(text, confidence)`` or ``None`` per crop, in time order;
    ``allowed`` is the team's roster, where known.
    """
    number = vote([clean(*r) for r in raw if r])
    if not number or number == "1" or (allowed and number not in allowed):
        return None
    hit = [j for j, r in enumerate(raw) if r and r[0] == number and r[1] >= 0.5]
    near = sorted(
        {
            j + d
            for j in hit
            for d in range(-NEIGHBOURS, NEIGHBOURS + 1)
            if 0 <= j + d < len(raw)
        }
    )
    if len(near) > PER_TRACK:
        near = sorted(rng.choice(near, PER_TRACK, replace=False).tolist())
    return (number, near) if near else None


def augment(crop, rng):
    """One training view of a player crop: the shirt cut, moved, blurred and relit."""
    import cv2

    turn = cv2.getRotationMatrix2D(
        (48, 70), rng.uniform(-10, 10), rng.uniform(0.9, 1.1)
    )
    crop = cv2.warpAffine(crop, turn, (96, 192), borderMode=cv2.BORDER_REPLICATE)
    top, bottom = rng.uniform(0.12, 0.20), rng.uniform(0.44, 0.58)
    left, right = rng.uniform(0.02, 0.22), rng.uniform(0.78, 0.98)
    part = crop[int(top * 192) : int(bottom * 192), int(left * 96) : int(right * 96)]
    if rng.random() < 0.5:
        size = rng.uniform(0.45, 0.9)
        part = cv2.resize(part, None, fx=size, fy=size, interpolation=cv2.INTER_AREA)
    part = cv2.resize(part, (128, 32), interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.3:
        part = cv2.GaussianBlur(part, (3, 3), rng.uniform(0.4, 1.2))
    part = np.clip(part * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20), 0, 255)
    return part[:, :, ::-1]


def finetune(reader, crops, labels, device, epochs=4, batch=96, seed=1):
    """Train ``reader`` in place on ``crops`` and their numbers."""
    import torch

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    labels = np.asarray(labels)
    keep = []  # no number gets more than PER_NUMBER crops
    for number in np.unique(labels):
        keep += rng.permutation(np.flatnonzero(labels == number))[:PER_NUMBER].tolist()
    batch = min(batch, len(keep))
    batches = len(keep) // batch
    optimiser = torch.optim.AdamW(reader.parameters(), lr=2e-5, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, 4e-5, total_steps=epochs * batches
    )
    reader.to(device).train()
    for epoch in range(epochs):
        order, total = rng.permutation(keep), 0.0
        for k in range(batches):
            ids = order[k * batch : (k + 1) * batch]
            x = np.stack([augment(np.asarray(crops[i]), rng) for i in ids])
            x = torch.tensor(
                x.transpose(0, 3, 1, 2) / 127.5 - 1, dtype=torch.float32, device=device
            )
            loss = reader.training_step((x, [str(labels[i]) for i in ids]), k)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reader.parameters(), 5)
            optimiser.step()
            plan.step()
            total += loss.item()
        print(f"epoch {epoch} loss {total / batches:.3f}", flush=True)
    return reader.eval()


def game_examples(args):
    """``([(clip, crop row)], numbers)`` over every track of the game."""
    from training.player_tracks.camera import FieldCamera
    from training.player_tracks.game_chains import load_whole

    game = json.loads(args.game_json.read_text(encoding="utf-8-sig"))
    camera = FieldCamera.load(args.camera)
    tracks, clips, sources = load_whole(args.whole, args.folders, camera, game)
    with open(args.roster, encoding="utf-8-sig") as file:
        roster = {r["number"] for r in csv.DictReader(file) if r["number"].isdigit()}
    reads = {}
    for seg in clips:
        path = Path(sources[f"seg{seg:02d}"]["folder"]) / f"seg{seg:02d}-numbers.json"
        reads[seg] = json.loads(path.read_text(encoding="utf-8"))
    order = sorted(clips)
    starts = [clips[s][0] for s in order]
    rng = np.random.default_rng(2)
    wanted, numbers = [], []
    for t in tracks:
        keep = t.crops >= 0
        segs = [order[i - 1] for i in np.searchsorted(starts, t.frames[keep], "right")]
        rows = t.crops[keep].astype(int).tolist()
        raw = [reads[s].get(str(i)) for s, i in zip(segs, rows, strict=True)]
        allowed = roster if t.team == args.roster_team else None
        found = examples(raw, rng, allowed)
        if found:
            wanted += [(segs[j], rows[j]) for j in found[1]]
            numbers += [found[0]] * len(found[1])
    return wanted, numbers, sources


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folders", type=Path, nargs="+", required=True)
    parser.add_argument("--whole", type=Path, required=True, help="whole-game tracks")
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--game-json", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--roster-team", default="white")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dry-run", action="store_true", help="count the examples and stop"
    )
    args = parser.parse_args(argv)
    wanted, numbers, sources = game_examples(args)
    print(f"{len(wanted)} crops: {Counter(numbers).most_common()}", flush=True)
    if args.dry_run:
        return
    import torch

    from training.player_tracks.appearance import load_crops

    crops = np.zeros((len(wanted), 192, 96, 3), np.uint8)
    for seg in sorted({s for s, _ in wanted}):
        folder = Path(sources[f"seg{seg:02d}"]["folder"])
        clip = load_crops(folder / f"seg{seg:02d}-crops.npz")
        for row, j in sorted((r, j) for j, (s, r) in enumerate(wanted) if s == seg):
            crops[j] = clip[row]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reader = finetune(load_reader(), crops, numbers, device)
    torch.save(reader.state_dict(), args.output)


if __name__ == "__main__":
    main()
