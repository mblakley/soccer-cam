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

    def __init__(
        self,
        features,
        margin=1.0,
        limit=3.2,
        lean=0.75,
        rounds=50,
        seed=0,
        lean_cap=0.0,
    ):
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
        # A box farther than lean_cap * limit from both kits gets no lean at all
        # (0: any box clearly nearer one kit leans that way, however far it is).
        self.lean_cap = lean_cap

    def distances(self, features):
        """``[n, 2]`` distance of each box to each kit, in the kits' own units."""
        x = np.asarray(features, dtype=float) / self.scale
        return np.linalg.norm(x[:, None] - self.centres, axis=2)

    def assign(self, features):
        """``A`` or ``B`` when clear; ``~A`` or ``~B`` when the box only leans that way."""
        distance = self.distances(features)
        nearest = distance.argmin(axis=1)
        gap = np.abs(distance[:, 0] - distance[:, 1])
        near = distance.min(axis=1) < self.limit
        reach = (
            distance.min(axis=1) < self.lean_cap * self.limit
            if self.lean_cap
            else np.ones(len(distance), dtype=bool)
        )
        out = []
        for k, g, ok, lean_ok in zip(nearest, gap, near, reach, strict=True):
            out.append(
                "AB"[k]
                if ok and g > self.margin
                else "~" + "AB"[k]
                if g > self.lean and lean_ok
                else None
            )
        return out

    def spread(self, features, share=0.95):
        """Per kit, the distance within which ``share`` of the boxes clearly given
        that kit lie: how far the clip's own players stray from their kit."""
        distance = self.distances(features)
        calls = self.assign(features)
        out = []
        for k, name in enumerate("AB"):
            mine = distance[[c == name for c in calls], k]
            out.append(float(np.quantile(mine, share)) if len(mine) else self.limit)
        return out


def crops_path(path):
    """Where a crops file keeps its crop images: ``clip-crops.npz`` -> ``clip-crops.crops.npy``."""
    path = Path(path)
    return path.with_name(path.stem + ".crops.npy")


def load_crops(path):
    """A crops file's crop images, read from disk as they are used.

    Crops live uncompressed beside the ``.npz`` so any step can reach any crop
    without holding them all in memory; older files kept them inside the ``.npz``
    and are loaded whole (``--split`` converts them).
    """
    beside = crops_path(path)
    if beside.exists():
        count = len(np.load(path)["rows"])
        return np.load(beside, mmap_mode="r")[:count]
    return np.load(path)["crops"]


def split_crops(path, chunk=4096):
    """Move an older file's crops out of the ``.npz``, in chunks, into the file beside it."""
    import zipfile

    path = Path(path)
    beside = crops_path(path)
    with zipfile.ZipFile(path) as z, z.open("crops.npy") as f:
        version = np.lib.format.read_magic(f)
        read = (
            np.lib.format.read_array_header_1_0
            if version == (1, 0)
            else np.lib.format.read_array_header_2_0
        )
        shape, fortran, dtype = read(f)
        if fortran:
            raise SystemExit("unexpected Fortran-ordered crops")
        temp = beside.with_suffix(".tmp.npy")
        out = np.lib.format.open_memmap(temp, mode="w+", dtype=dtype, shape=shape)
        per = int(np.prod(shape[1:])) * dtype.itemsize
        for start in range(0, shape[0], chunk):
            n = min(chunk, shape[0] - start)
            out[start : start + n] = np.frombuffer(f.read(n * per), dtype).reshape(
                (n, *shape[1:])
            )
        out.flush()
        del out
    temp.replace(beside)
    return shape


def main():
    from training.data_prep.segment_decode import iter_frames_from_clip

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--boxes", type=Path)
    parser.add_argument("--output", type=Path, help=".npz")
    parser.add_argument(
        "--split",
        type=Path,
        help="convert an older crops file: move its crops beside it, then rewrite it without them",
    )
    args = parser.parse_args()
    if args.split:
        shape = split_crops(args.split)
        with np.load(args.split) as data:
            kept = {k: data[k] for k in data.files if k != "crops"}
        temp = args.split.with_name(args.split.stem + ".tmp.npz")
        np.savez_compressed(temp, **kept)
        temp.replace(args.split)
        print(f"{shape[0]} crops moved to {crops_path(args.split)}", flush=True)
        return
    if not (args.clip and args.boxes and args.output):
        parser.error("--clip, --boxes and --output are required")
    header, frames = load_boxes(args.boxes)
    polygon = header["polygon"]
    if args.clip.name != header["clip"]:
        raise SystemExit("boxes belong to a different clip")
    offset = header["offset"]
    # Crops go straight to a file on disk as they are cut: a five-minute clip
    # holds well over 100,000 of them, too many to keep in memory twice.
    spill = crops_path(args.output).with_suffix(".tmp.npy")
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
        del crops
        np.savez_compressed(
            args.output,
            rows=np.array(rows),
            colours=np.array(colours),
            header=json.dumps(header),
        )
        spill.replace(crops_path(args.output))
    finally:
        spill.unlink(missing_ok=True)
    print(f"{len(rows)} boxes in {len(frames)} frames", flush=True)


if __name__ == "__main__":
    main()
