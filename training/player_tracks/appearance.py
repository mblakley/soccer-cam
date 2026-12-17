"""Player crops and kit colours for the boxes of one clip.

Kits are found from the clip itself: shirt colours are grouped into two teams, and
people far from both groups (keepers, officials) are left without a team.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from training.player_tracks.detect import load_boxes
from training.player_tracks.tracking import field_distance

CROP = (96, 192)
HUES = 12


def shirt_colour(image, box):
    """Share of shirt pixels per hue, then white, grey and black."""
    x1, y1, x2, y2 = box[:4]
    w, h = x2 - x1, y2 - y1
    shirt = image[
        max(0, int(y1 + 0.20 * h)) : max(0, int(y1 + 0.48 * h)),
        max(0, int(x1 + 0.28 * w)) : max(0, int(x1 + 0.72 * w)),
    ]
    if shirt.size < 60:
        return None
    hsv = cv2.cvtColor(shirt, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    hue, sat, val = hsv[:, 0] * 2, hsv[:, 1] / 255, hsv[:, 2] / 255
    dark = val < 0.22
    plain = ~dark & (sat < 0.28)
    colour = ~dark & ~plain
    share = np.zeros(HUES + 3)
    np.add.at(share, (hue[colour] // (360 / HUES)).astype(int) % HUES, 1)
    share[HUES] = (plain & (val >= 0.55)).sum()
    share[HUES + 1] = (plain & (val < 0.55)).sum()
    share[HUES + 2] = dark.sum()
    return share / len(hsv)


def kit_features(crop, dark_hues=False):
    """Brightness and colour of the shirt area of a player crop.

    With ``dark_hues``, the hue of dark but clearly coloured pixels is kept too, so
    a dark green keeper or black kit is not just "dark" like navy.
    """
    h, w = crop.shape[:2]
    hsv = cv2.cvtColor(
        crop[int(0.18 * h) : int(0.48 * h), int(0.25 * w) : int(0.75 * w)],
        cv2.COLOR_BGR2HSV,
    )
    hsv = hsv.reshape(-1, 3).astype(float)
    hue, sat, val = hsv[:, 0] * 2, hsv[:, 1] / 255, hsv[:, 2] / 255
    coloured = (sat >= 0.3) & (val >= 0.35)
    hues = np.zeros(6)
    np.add.at(hues, (hue[coloured] // 60).astype(int) % 6, 1)
    plain = [
        np.mean((val > 0.6) & (sat < 0.3)),
        np.mean(val < 0.35),
        np.median(val),
        np.median(sat),
    ]
    if not dark_hues:
        return np.r_[plain, hues / len(hsv)]
    shaded = (sat >= 0.3) & (val >= 0.12) & (val < 0.35)
    dark = np.zeros(6)
    np.add.at(dark, (hue[shaded] // 60).astype(int) % 6, 1)
    return np.r_[plain, hues / len(hsv), dark / len(hsv)]


class Kits:
    """Two kits found from the clip's own confident boxes.

    A box gets a kit only when it is clearly nearer one kit than the other and not far
    from both; keepers and officials are usually left without one.
    """

    def __init__(self, features, margin=1.0, limit=3.2, lean=0.75, rounds=50, seed=0):
        features = np.asarray(features, dtype=float)
        self.scale = features.std(axis=0) + 1e-6
        x = features / self.scale
        rng = np.random.default_rng(seed)
        best = None
        for _ in range(5):
            centres = x[rng.choice(len(x), 2, replace=False)]
            for _ in range(rounds):
                owner = np.linalg.norm(x[:, None] - centres, axis=2).argmin(axis=1)
                if (owner == 0).all() or (owner == 1).all():
                    break
                centres = np.stack([np.median(x[owner == k], axis=0) for k in (0, 1)])
            spread = np.linalg.norm(x[:, None] - centres, axis=2).min(axis=1).sum()
            if best is None or spread < best[0]:
                best = (spread, centres)
        self.centres = best[1]
        self.margin, self.limit, self.lean = margin, limit, lean

    def assign(self, features):
        """``A`` or ``B`` when clear; ``~A`` or ``~B`` when the box only leans that way."""
        x = np.asarray(features, dtype=float) / self.scale
        distance = np.linalg.norm(x[:, None] - self.centres, axis=2)
        nearest = distance.argmin(axis=1)
        gap = np.abs(distance[:, 0] - distance[:, 1])
        near = distance.min(axis=1) < self.limit
        out = []
        for k, g, ok in zip(nearest, gap, near, strict=True):
            out.append(
                "AB"[k]
                if ok and g > self.margin
                else "~" + "AB"[k]
                if g > self.lean
                else None
            )
        return out


def main():
    from training.data_prep.segment_decode import iter_frames_from_clip

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--boxes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help=".npz")
    args = parser.parse_args()
    header, frames = load_boxes(args.boxes)
    polygon = header["polygon"]
    if args.clip.name != header["clip"]:
        raise SystemExit("boxes belong to a different clip")
    offset = header["offset"]
    # Crops go straight to a file on disk as they are cut: a five-minute clip
    # holds well over 100,000 of them, too many to keep in memory twice.
    spill = args.output.with_name(args.output.stem + ".crops.tmp.npy")
    total = sum(len(boxes) for boxes in frames.values())
    crops = np.lib.format.open_memmap(
        spill, mode="w+", dtype=np.uint8, shape=(max(total, 1), CROP[1], CROP[0], 3)
    )
    rows, colours, count = [], [], 0
    wanted = {g - offset: g for g in frames}
    try:
        for g, image in iter_frames_from_clip(args.clip, wanted, header["rotation"]):
            header["size"] = [image.shape[1], image.shape[0]]
            for box in frames[g]:
                if field_distance(polygon, box) < -0.5:
                    continue
                x1, y1, x2, y2 = (max(0, int(v)) for v in box[:4])
                crop = image[y1:y2, x1:x2]
                if not crop.size:
                    continue
                colour = shirt_colour(image, box)
                rows.append([g, *box])
                colours.append(np.full(HUES + 3, np.nan) if colour is None else colour)
                crops[count] = cv2.resize(crop, CROP, interpolation=cv2.INTER_AREA)
                count += 1
        crops.flush()
        # savez writes a memory-mapped array in chunks, never all at once.
        np.savez_compressed(
            args.output,
            rows=np.array(rows),
            colours=np.array(colours),
            crops=crops[:count],
            header=json.dumps(header),
        )
    finally:
        del crops
        spill.unlink(missing_ok=True)
    print(f"{len(rows)} boxes in {len(frames)} frames", flush=True)


if __name__ == "__main__":
    main()
