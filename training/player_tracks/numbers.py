"""Read shirt numbers on player crops with an open text reader (PARSeq, Apache-2.0).

The reader is fetched by ``torch.hub`` and is not part of the normal install:

    uv run --with torch --with torchvision --with timm --with pytorch-lightning \
        --with nltk python -m training.player_tracks.numbers --crops clip.npz ...

``--weights`` loads weights tuned on our own crops (see ``finetune_numbers``) in place
of the published ones.

``--reader CONFIG.json`` (here and in ``run``) reads with those weights and names tracks
by the rule made for them; see :class:`Reader`.

One crop proves little. Numbers are only trusted after several agreeing reads; see
:func:`vote`, and :func:`sure_number` for the tuned weights.
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MIN_CONFIDENCE = 0.5
# What one very confident read weighs under the two-read rule: one is short of the
# vote's support (2.4) and two pass it, so tracking's vote applies the rule unchanged.
SURE_WEIGHT = 1.5
ROSTER_KITS = ("white", "black", "colour")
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


def sure_number(reads, confidence=0.95, count=2):
    """The number at least ``count`` very confident reads agree on, else ``None``.

    ``reads`` are ``(text, confidence)`` pairs. The rule for the tuned weights: they
    name one-off shirts that are not there, mostly from a single crop, and
    :func:`vote` lets enough weak reads of that kind add up to a name. A lone "1" is
    left out, as stripes and creases read as it.
    """
    total, seen = defaultdict(float), defaultdict(int)
    for text, score in reads:
        if score >= confidence and clean(text, score) and text != "1":
            total[text] += score
            seen[text] += 1
    if not total:
        return None
    best = max(total, key=total.get)
    rival = max((s for n, s in total.items() if n not in best), default=0)
    return best if seen[best] >= count and total[best] >= 2 * rival else None


@dataclass(frozen=True)
class Reader:
    """How a game is read and named: weights, the naming rule and a team's roster.

    ``sure``: 0 names by :func:`vote` over every read; else only reads at least this
    confident count and a track needs two that agree (the rule of :func:`sure_number`).
    ``roster``: the only numbers read on boxes of one team, the side ``roster_kit``
    picks: ``white`` (lighter shirt), ``black`` or ``colour`` (more saturated).
    """

    weights: Path | None = None
    sure: float = 0.0
    roster: frozenset = frozenset()
    roster_kit: str = ""

    def __post_init__(self):
        if bool(self.roster) != bool(self.roster_kit):
            raise ValueError("give roster and roster_kit together")
        if self.roster_kit and self.roster_kit not in ROSTER_KITS:
            raise ValueError(f"roster_kit is one of {', '.join(ROSTER_KITS)}")

    @classmethod
    def load(cls, path):
        """From a JSON file of the fields; ``roster`` names a CSV with a ``number``
        column. Relative paths are taken from the file's folder."""
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if data.get("weights"):
            data["weights"] = path.parent / data["weights"]
        if data.get("roster"):
            with open(path.parent / data["roster"], encoding="utf-8-sig") as file:
                numbers = (row["number"].strip() for row in csv.DictReader(file))
                data["roster"] = frozenset(n for n in numbers if n.isdigit())
        return cls(**data)

    def read(self, text, confidence, on_roster_team=False, scale=True):
        """One stored read as tracking takes it, ``(number, weight, confidence)``,
        or ``None`` where it does not count."""
        if on_roster_team and text not in self.roster:
            return None
        if not self.sure:
            return clean(text, confidence, scale=scale, raw=True)
        # A lone "1" is left out: stripes and creases read as it.
        if confidence < self.sure or text == "1" or not clean(text, confidence):
            return None
        return (text, SURE_WEIGHT, confidence)


def load_reader(weights=None):
    """The published reader, with ``weights`` (a saved state dict) over it if given."""
    import torch

    reader = torch.hub.load("baudm/parseq", "parseq", pretrained=True, trust_repo=True)
    if weights:
        reader.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True)
        )
    return reader.eval()


def shirt(crop):
    """The number area of an upright player crop, at the reader's input size."""
    import cv2

    h, w = crop.shape[:2]
    part = crop[int(0.16 * h) : int(0.52 * h), int(0.12 * w) : int(0.88 * w)]
    return cv2.resize(part, (128, 32), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]


def leaning_shirt(crop, size, degrees):
    """The number area of a player leaning ``degrees`` (positive: head to the right).

    ``crop`` is a person box squeezed to a fixed shape and ``size`` the box's real
    ``(width, height)``. A runner or a falling player carries the number at an angle,
    and the upright cut then misses it or shows it slanted.
    """
    import cv2

    tall, wide = crop.shape[:2]
    width, height = size
    angle = np.radians(degrees)
    up = np.array([np.sin(angle), -np.cos(angle)])
    across = np.array([np.cos(angle), np.sin(angle)])
    # The body runs corner to corner of its box, as far as the box allows.
    length = min(
        height / max(abs(up[1]), 1e-6), 1.15 * width / max(abs(up[0]), 1e-6), 2 * height
    )
    centre = np.array([width, height]) / 2 + up * 0.16 * length
    half = 0.18 * length
    corners = [
        centre - across * half + up * half,
        centre + across * half + up * half,
        centre - across * half - up * half,
    ]
    scale = np.array([wide / width, tall / height])
    move = cv2.getAffineTransform(
        np.float32([c * scale for c in corners]),
        np.float32([[0, 0], [128, 0], [0, 32]]),
    )
    return cv2.warpAffine(
        crop, move, (128, 32), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def saved_reads(path, job):
    """``(crops done, reads)`` from an interrupted run of the same job, else ``(0, {})``.

    The file is cut back to its last complete line, so that new lines can be added.
    """
    done, reads, good = 0, {}, 0
    if path.exists():
        with open(path, "rb") as stream:
            for number, line in enumerate(stream):
                try:
                    row = json.loads(line)
                except ValueError:
                    break
                if not line.endswith(b"\n") or (number == 0 and row != job):
                    break
                if number:
                    done = row["done"]
                    reads.update({int(i): read for i, read in row["reads"].items()})
                good += len(line)
    if good:
        with open(path, "r+b") as stream:
            stream.truncate(good)
    else:
        path.write_bytes(json.dumps(job).encode() + b"\n")
    return done, reads


def main():
    import torch

    from training.player_tracks.appearance import load_crops
    from training.player_tracks.run import load_samples

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="tuned reader weights")
    parser.add_argument("--reader", type=Path, help="reader config JSON (weights)")
    args = parser.parse_args()
    if args.reader:
        if args.weights:
            parser.error("give --weights or --reader, not both")
        args.weights = Reader.load(args.reader).weights
    _, _, index = load_samples(args.crops, args.fps)
    wanted = np.concatenate(list(index.values())[:: args.every])
    crops = load_crops(args.crops)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reader = load_reader(args.weights).to(device)
    print(f"number reader on {device}", flush=True)
    partial = args.output.with_suffix(".partial.jsonl")
    made = args.crops.stat()
    job = {"crops": made.st_size, "made": made.st_mtime_ns, "wanted": len(wanted)}
    if args.weights:
        job["weights"] = args.weights.stat().st_mtime_ns
    first, reads = saved_reads(partial, job | {"every": args.every})
    if first:
        print(f"carrying on after {first} crops", flush=True)
    began = time.time()
    for k in range(first, len(wanted), 64):
        batch = wanted[k : k + 64]
        shirts = np.stack([shirt(crops[i]) for i in batch])
        x = torch.tensor(
            shirts.transpose(0, 3, 1, 2) / 127.5 - 1, dtype=torch.float32, device=device
        )
        with torch.no_grad():
            texts, scores = reader.tokenizer.decode(reader(x).softmax(-1).cpu())
        new = {
            int(i): [text, round(float(score.prod()), 3)]
            for i, text, score in zip(batch, texts, scores, strict=True)
            if text.isdigit()
        }
        reads.update(new)
        with open(partial, "a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps({"done": k + len(batch), "reads": new}) + "\n")
        if (k // 64) % 10 == 0:
            rate = (time.time() - began) / (k + len(batch) - first)
            left_min = rate * (len(wanted) - k) / 60
            print(
                f"{k + len(batch)}/{len(wanted)} crops, {left_min:.0f} min left",
                flush=True,
            )
    args.output.write_text(json.dumps(reads), encoding="utf-8")
    partial.unlink()
    print(f"{len(reads)} numeric reads", flush=True)


if __name__ == "__main__":
    main()
