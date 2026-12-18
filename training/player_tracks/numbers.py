"""Read shirt numbers on player crops with an open text reader (PARSeq, Apache-2.0).

The reader is fetched by ``torch.hub`` and is not part of the normal install:

    uv run --with torch --with torchvision --with timm --with pytorch-lightning \
        --with nltk python -m training.player_tracks.numbers --crops clip.npz ...

One crop proves little. Numbers are only trusted after several agreeing reads; see
:func:`vote`.
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

MIN_CONFIDENCE = 0.5
# Folds, arms and stripes are often read as these, so they count for less.
COMMON_MISREADS = {"1": 0.35, "2": 0.5, "4": 0.5, "7": 0.7, "11": 0.5}


def clean(text, confidence, scale=True, raw=False):
    """A usable ``(number, weight)`` or None.

    ``scale``: misread-prone digits weigh less. ``raw``: append the reader's own
    confidence, ``(number, weight, confidence)``.
    """
    if not text.isdigit() or len(text) > 2 or confidence < MIN_CONFIDENCE:
        return None
    if text.startswith("0"):
        return None
    weight = confidence * (COMMON_MISREADS.get(text, 1.0) if scale else 1.0)
    return (text, weight, confidence) if raw else (text, weight)


def vote(reads, support=2.4, lead=2.0):
    """The number most reads agree on, or None when support is thin or split."""
    total = defaultdict(float)
    for read in reads:
        if read is not None:
            total[read[0]] += read[1]
    ranked = sorted(total.items(), key=lambda item: -item[1])
    if not ranked or ranked[0][1] < support:
        return None
    # "2" or "4" read from a half hidden "24" supports it rather than disputes it.
    rivals = [s for n, s in ranked[1:] if n not in ranked[0][0]]
    return ranked[0][0] if ranked[0][1] >= lead * max(rivals, default=0) else None


def main():
    import cv2
    import torch

    from training.player_tracks.appearance import load_crops
    from training.player_tracks.run import load_samples

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, _, index = load_samples(args.crops, args.fps)
    wanted = np.concatenate(list(index.values())[:: args.every])
    crops = load_crops(args.crops)
    reader = torch.hub.load("baudm/parseq", "parseq", pretrained=True, trust_repo=True)
    reader = reader.eval()
    h, w = crops.shape[1:3]
    top, bottom, left, right = (
        int(0.16 * h),
        int(0.52 * h),
        int(0.12 * w),
        int(0.88 * w),
    )
    reads, began = {}, time.time()
    for k in range(0, len(wanted), 64):
        batch = wanted[k : k + 64]
        shirts = np.stack(
            [
                cv2.resize(
                    crops[i][top:bottom, left:right],
                    (128, 32),
                    interpolation=cv2.INTER_CUBIC,
                )[:, :, ::-1]
                for i in batch
            ]
        )
        x = torch.tensor(shirts.transpose(0, 3, 1, 2) / 127.5 - 1, dtype=torch.float32)
        with torch.no_grad():
            texts, scores = reader.tokenizer.decode(reader(x).softmax(-1))
        for i, text, score in zip(batch, texts, scores, strict=True):
            if text.isdigit():
                reads[int(i)] = [text, round(float(score.prod()), 3)]
        if (k // 64) % 10 == 0:
            rate = (time.time() - began) / (k + len(batch))
            left_min = rate * (len(wanted) - k) / 60
            print(
                f"{k + len(batch)}/{len(wanted)} crops, {left_min:.0f} min left",
                flush=True,
            )
    args.output.write_text(json.dumps(reads), encoding="utf-8")
    print(f"{len(reads)} numeric reads", flush=True)


if __name__ == "__main__":
    main()
