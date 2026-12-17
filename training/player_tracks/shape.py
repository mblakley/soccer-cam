"""Drop boxes that hold half a player or two players.

The camera does not move, so how tall a standing player looks depends only on where
their feet are. That size is learned from the clip's own confident boxes.
"""

import numpy as np


def _terms(x, y, size):
    x, y = np.asarray(x) / size[0] * 2 - 1, np.asarray(y) / size[1]
    return np.column_stack(
        [np.ones_like(x), x, y, x * x, x * y, y * y, x * x * y, x**4]
    )


class ExpectedHeight:
    def __init__(self, boxes, size, rounds=8):
        boxes = np.asarray(boxes, dtype=float)
        self.size = size
        a = _terms((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3], size)
        target = np.log(boxes[:, 3] - boxes[:, 1])
        weight = np.ones(len(boxes))
        for _ in range(rounds):
            self.fit = np.linalg.lstsq(
                a * weight[:, None], target * weight, rcond=None
            )[0]
            miss = np.abs(target - a @ self.fit)
            weight = 1 / np.maximum(miss, 0.03) ** 0.5

    def ratio(self, boxes):
        """Box height over the expected height of a standing player there."""
        boxes = np.asarray(boxes, dtype=float).reshape(-1, boxes.shape[-1])
        a = _terms((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3], self.size)
        return (boxes[:, 3] - boxes[:, 1]) / np.exp(a @ self.fit)


def inside_share(box, other):
    """Share of ``box`` that lies inside ``other``."""
    w = min(box[2], other[2]) - max(box[0], other[0])
    h = min(box[3], other[3]) - max(box[1], other[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / max((box[2] - box[0]) * (box[3] - box[1]), 1e-6)


def whole_players(boxes, ratio, low=0.68, high=1.35, contained=0.75):
    """Indices of boxes that look like one whole player each."""
    fine = [i for i in range(len(boxes)) if low <= ratio[i] <= high]
    # Best single-player shape first, then confidence.
    fine.sort(key=lambda i: abs(np.log(ratio[i])) * 1.5 - boxes[i][4])
    kept = []
    for i in fine:
        if all(
            max(inside_share(boxes[i], boxes[k]), inside_share(boxes[k], boxes[i]))
            < contained
            for k in kept
        ):
            kept.append(i)
    return sorted(kept)
