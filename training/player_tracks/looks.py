"""How a player looks, from a general image model, to tell teammates apart when joining.

Shirt colour cannot separate teammates; hair, skin, socks and build can. On the Flash
development minute, embeddings of 1 s windows under 3 s apart separated same-team
players with AUC 0.85, against 0.66 for shirt colour. The model is slow on a CPU
(about 0.2 s a crop), so only the few boxes at the ends of each piece are embedded.

The model (DINOv2 small, Apache-2.0) is fetched by ``torch.hub`` and is not part of
the normal install; run with ``uv run --with torch --with torchvision``.
"""

from pathlib import Path

import numpy as np

SIZE = (112, 224)  # width, height; multiples of the model's 14 px patches
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


class Looks:
    """``looks(piece, at_end)``: a unit vector for one end of a piece, or None."""

    def __init__(self, rows, crops, per_end=4, skip=2, batch=64):
        self.rows, self.crops = rows, crops
        self.key = {
            (int(r[0]), round(float(r[1]), 1), round(float(r[2]), 1)): i
            for i, r in enumerate(rows)
        }
        self.per_end, self.skip, self.batch = per_end, skip, batch
        self.cache = {}
        self.model = None

    def load(self, path, offset=0):
        """Read cached looks; ``offset`` is added to their crop rows."""
        if Path(path).exists():
            data = np.load(path)
            rows = (data["rows"] + offset).tolist()
            self.cache.update(zip(rows, data["looks"], strict=True))

    def save(self, path):
        rows = sorted(self.cache)
        np.savez(
            path, rows=np.array(rows), looks=np.array([self.cache[i] for i in rows])
        )

    def end_crops(self, piece, at_end):
        """Crop rows near one end, skipping the very end where a crossing begins."""
        boxes = list(zip(piece.frames, corners(piece), strict=True))
        if not at_end:
            boxes = boxes[::-1]
        skip = self.skip if len(boxes) >= self.per_end + 2 * self.skip else 0
        near = boxes[len(boxes) - skip - self.per_end : len(boxes) - skip]
        found = [self.key.get((int(f), *k)) for f, k in near if k is not None]
        return [i for i in found if i is not None]

    def prepare(self, pieces):
        """Embed both ends of every piece in large batches."""
        wanted = {
            i for p in pieces for end in (True, False) for i in self.end_crops(p, end)
        }
        self.embed(sorted(wanted - set(self.cache)))

    def embed(self, rows):
        if not rows:
            return
        import cv2
        import torch

        if self.model is None:
            hub = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = hub.eval().to(self.device)
        with torch.no_grad():
            for start in range(0, len(rows), self.batch):
                pick = rows[start : start + self.batch]
                x = np.stack([cv2.resize(self.crops[i][..., ::-1], SIZE) for i in pick])
                x = ((x / 255.0 - MEAN) / STD).transpose(0, 3, 1, 2)
                out = self.model.forward_features(
                    torch.tensor(x, dtype=torch.float32, device=self.device)
                )
                both = torch.cat(
                    [out["x_norm_clstoken"], out["x_norm_patchtokens"].mean(1)], 1
                )
                for i, v in zip(pick, both.cpu().numpy(), strict=True):
                    self.cache[i] = v / np.linalg.norm(v)

    def whole(self, piece, count=8):
        """A look from ``count`` crops spread evenly along the piece."""
        pick = np.unique(
            np.linspace(0, len(piece.frames) - 1, count).round().astype(int)
        )
        keys = corners(piece)
        found = [
            self.key.get((int(piece.frames[i]), *keys[i]))
            for i in pick
            if keys[i] is not None
        ]
        rows = [i for i in found if i is not None]
        self.embed([i for i in rows if i not in self.cache])
        if not rows:
            return None
        mean = np.mean([self.cache[i] for i in rows], axis=0)
        return mean / np.linalg.norm(mean)

    def __call__(self, piece, at_end):
        rows = self.end_crops(piece, at_end)
        self.embed([i for i in rows if i not in self.cache])
        if not rows:
            return None
        mean = np.mean([self.cache[i] for i in rows], axis=0)
        return mean / np.linalg.norm(mean)


def corners(piece):
    """The detector box ``(x1, y1)`` behind each entry of a piece; None if made up."""
    keys = getattr(piece, "keys", None)
    if keys and len(keys) == len(piece.boxes):
        return list(keys)
    return [(round(float(b[0]), 1), round(float(b[1]), 1)) for b in piece.boxes]


def look_gap(one, other):
    """Cosine distance between two looks, or None when either is missing."""
    if one is None or other is None:
        return None
    return float(1 - one @ other)
