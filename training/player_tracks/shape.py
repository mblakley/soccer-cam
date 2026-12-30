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


def box_iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return w * h / max(area - w * h, 1e-6)


def trim_wide(boxes, kept, aspect, contained=0.75, room=1.4):
    """Cut each kept box that holds another kept, full-height box down to the other
    player: the side away from the inner box, ``aspect`` times its height wide (never
    narrower than what the inner box leaves). Returns the trimmed boxes (a copy) and
    the indices changed. Columns past the fifth are left alone."""
    out = np.array(boxes, dtype=float, copy=True)
    changed = []
    for k in kept:
        wide = boxes[k]
        width = wide[2] - wide[0]
        inner = [
            j
            for j in kept
            if j != k
            and inside_share(boxes[j], wide) >= contained
            and width >= room * (boxes[j][2] - boxes[j][0])
        ]
        if len(inner) != 1:
            continue
        j = inner[0]
        left = (boxes[j][0] + boxes[j][2]) / 2 < (wide[0] + wide[2]) / 2
        rest = wide[2] - boxes[j][2] if left else boxes[j][0] - wide[0]
        part = min(width, max(aspect * (wide[3] - wide[1]), rest))
        if left:
            out[k, 0] = wide[2] - part
        else:
            out[k, 2] = wide[0] + part
        changed.append(k)
    return out, changed


def whole_players(
    boxes, ratio, low=0.68, high=1.35, contained=0.75, aspect=None, same=0.65, room=1.4
):
    """Indices of boxes that look like one whole player each.

    By default a box mostly inside a better one is dropped. With ``aspect`` (the clip's
    usual width over height for one player), boxes wider than that rank lower, and a
    second full-height box is dropped only as a near copy (IoU at least ``same``) or
    when the two together are too narrow to hold two players (union width under
    ``room`` times the narrower box): one player partly hidden behind another keeps
    their own box even though it lies inside the wide box drawn over both.
    """

    def rank(i):
        b = boxes[i]
        score = abs(np.log(ratio[i])) * 1.5 - b[4]
        if aspect:
            wide = np.log((b[2] - b[0]) / max(b[3] - b[1], 1e-6) / aspect)
            score += 1.5 * max(wide, 0.0)
        return score

    def copies(i, k):
        a, b = boxes[i], boxes[k]
        if not aspect:
            return max(inside_share(a, b), inside_share(b, a)) >= contained
        if box_iou(a, b) >= same:
            return True
        if max(inside_share(a, b), inside_share(b, a)) < contained:
            return False
        union = max(a[2], b[2]) - min(a[0], b[0])
        return union < room * min(a[2] - a[0], b[2] - b[0])

    fine = [i for i in range(len(boxes)) if low <= ratio[i] <= high]
    # Best single-player shape first, then confidence.
    fine.sort(key=rank)
    kept = []
    for i in fine:
        if not any(copies(i, k) for k in kept):
            kept.append(i)
    return sorted(kept)
