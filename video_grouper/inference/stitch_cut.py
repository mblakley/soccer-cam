"""The offset at a sharp stitch join, read from people who walk across it.

A camera that cuts from one lens to the other doubles nothing, so there is no
echo to fit. Instead, follow a small patch of a person (head or torso) while it
is wholly on one side, and again once it is wholly on the other. Over two equal
spells, one on each side, the patch's own motion predicts where it should
reappear; the difference is the offset at the cut. No patch that touches the
cut is ever read, because a patch half on each side reports a blend of the two
positions and under-reads the offset.

People's gait makes one reading noisy, so readings are pooled over the
recording. The same reading at columns without a join, in the same recording,
is the zero reference: the join's offset is the difference between the two.

All positions here are in source pixels.
"""

import cv2
import numpy as np

# Half the width of a crop round each column, and the furthest a pass reaches.
PASS_RADIUS = 110
# Reference columns sit this share of the frame width either side of the join.
REFERENCE_SPACING = 0.1
MAX_PASSES = 120
MIN_HEIGHT = 28
# A patch is read only this far from the cut.
GAP = 2
# (width as a share of person height, (top, bottom) as shares of height).
PATCHES = ((0.2, (-0.02, 0.17)), (0.16, (0.12, 0.32)), (0.16, (0.25, 0.45)))
MIN_MATCH = 0.55


def _link(people, stride):
    """Join each frame's boxes into tracks of one person."""
    tracks, live = [], []
    for frame in sorted(people):
        boxes = people[frame]
        used, kept = set(), []
        for track in live:
            last_frame, last = track[-1]
            if frame - last_frame > 2 * stride:
                tracks.append(track)
                continue
            height = last[3] - last[1]
            best = None
            for i, box in enumerate(boxes):
                if i in used:
                    continue
                distance = (
                    np.hypot(
                        (box[0] + box[2] - last[0] - last[2]) / 2, box[3] - last[3]
                    )
                    / height
                )
                if (
                    distance < 0.45
                    and 0.7 < (box[3] - box[1]) / height < 1.43
                    and (best is None or distance < best[0])
                ):
                    best = (distance, i)
            if best is not None:
                used.add(best[1])
                track.append((frame, boxes[best[1]]))
            kept.append(track)
        live = kept + [[(frame, box)] for i, box in enumerate(boxes) if i not in used]
    return tracks + live


def _overlaps(box, others):
    return any(
        not np.array_equal(other, box)
        and min(other[2], box[2]) > max(other[0], box[0])
        and min(other[3], box[3]) > max(other[1], box[1])
        for other in others
    )


def passes(people, column, stride):
    """Each lone walk of a person across ``column``, wholly on one side to the other."""
    found = []
    for track in _link(people, stride):
        frames = np.array([frame for frame, _ in track])
        boxes = np.array([box for _, box in track])
        x = (boxes[:, 0] + boxes[:, 2]) / 2 - column
        done = -1
        for s in np.flatnonzero(np.diff(np.sign(x)) != 0):
            if s < done:
                continue
            around = boxes[max(0, s - 3) : s + 4]
            height = float(np.median(around[:, 3] - around[:, 1]))
            reach = min(PASS_RADIUS - 10, max(26, 0.75 * height))
            sign = np.sign(x[s + 1] - x[s])
            a, b = s, s + 1
            while a > 0 and sign * x[a] > -reach:
                a -= 1
            while b < len(x) - 1 and sign * x[b] < reach:
                b += 1
            done = b
            if (
                sign * x[a] > -0.6 * reach
                or sign * x[b] < 0.6 * reach
                or frames[b] - frames[a] > 120
                or height < MIN_HEIGHT
            ):
                continue
            crowded = sum(
                _overlaps(boxes[k], people[frames[k]]) for k in range(a, b + 1)
            )
            if crowded > 0.25 * (b - a + 1):
                continue
            found.append(
                {
                    "column": column,
                    "frames": frames[a : b + 1],
                    "boxes": boxes[a : b + 1],
                    "height": height,
                }
            )
    if len(found) > MAX_PASSES:
        # Spread over the whole recording rather than its first minutes.
        keep = np.linspace(0, len(found) - 1, MAX_PASSES).round().astype(int)
        found = [found[i] for i in keep]
    return found


def crop_bounds(walk, size):
    """Source pixels to decode for one pass: (x0, y0, x1, y1)."""
    width, height = size
    x0 = int(walk["column"] + 0.5) - PASS_RADIUS
    y0 = int(max(0, walk["boxes"][:, 1].min() - 12))
    y1 = int(min(height, walk["boxes"][:, 3].max() + 12))
    if x0 < 0 or x0 + 2 * PASS_RADIUS > width:
        return None
    return x0, y0, x0 + 2 * PASS_RADIUS, y1


def _prepare(walk, crops, bounds):
    frames = sorted(crops)
    stack = np.array([crops[f] for f in frames], np.float32)
    # Subtract the still background so only the person is matched.
    stack -= np.median(stack[:: max(1, len(stack) // 25)], 0)
    source = np.asarray(walk["frames"])
    boxes = np.array(
        [np.interp(frames, source, walk["boxes"][:, k]) for k in range(4)]
    ).T
    boxes[:, [0, 2]] -= bounds[0]
    boxes[:, [1, 3]] -= bounds[1]
    return stack, (boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 1]


def _match(stack, i, x, y, w, h, j, px, py, lo, hi, search):
    """Where the patch at (x, y) in frame ``i`` lies in frame ``j``, near (px, py)."""
    template = stack[i][y : y + h, x : x + w]
    if template.shape != (h, w) or np.abs(template).mean() < 6:
        return None
    xa, xb = max(lo, round(px) - search), min(hi - w, round(px) + search)
    ya, yb = max(0, round(py) - search), min(stack.shape[1] - h, round(py) + search)
    if xb - xa < 3 or yb - ya < 3:
        return None
    score = cv2.matchTemplate(
        stack[j][ya : yb + h, xa : xb + w], template, cv2.TM_CCOEFF_NORMED
    )
    _, best, _, (a, b) = cv2.minMaxLoc(score)
    if best < MIN_MATCH or not (
        0 < a < score.shape[1] - 1 and 0 < b < score.shape[0] - 1
    ):
        return None

    def vertex(u, v, z):
        return 0.5 * (u - z) / (u - 2 * v + z - 1e-9)

    return (
        xa + a + vertex(score[b, a - 1], score[b, a], score[b, a + 1]) - x,
        ya + b + vertex(score[b - 1, a], score[b, a], score[b + 1, a]) - y,
    )


def read_pass(walk, crops, bounds):
    """The offset one pass shows at the middle of its crop, right minus left, or None."""
    stack, x, top = _prepare(walk, crops, bounds)
    n, cut = len(stack), stack.shape[2] // 2
    height = walk["height"]
    sign = 1 if x[-1] > x[0] else -1
    readings = []
    for share, (upper, lower) in PATCHES:
        w = int(np.clip(share * height, 8, 42))
        h = max(8, int((lower - upper) * height))
        across = sign * (x - (cut - 0.5))
        near = np.flatnonzero(across < -(w / 2 + GAP))
        far = np.flatnonzero(across > w / 2 + GAP)
        if not len(near) or not np.any(far > near[-1]):
            continue
        first, last = near[-1], far[far > near[-1]][0]
        start = (0, cut - 1) if sign > 0 else (cut + 1, 2 * cut)
        end = (cut + 1, 2 * cut) if sign > 0 else (0, cut - 1)
        search = int(max(7, 0.12 * height))

        def at(f, w=w, upper=upper):
            return round(x[f] - w / 2), round(top[f] + upper * height)

        for k in (0, 1, 2, 4):
            i, j = first - k, last + k
            span = j - i
            if span > 40 or i - span < 0 or j + span >= n:
                continue
            before = _match(
                stack, i, *at(i), w, h, i - span, *at(i - span), *start, search
            )
            after = _match(
                stack, j, *at(j), w, h, j + span, *at(j + span), *end, search
            )
            across_cut = _match(stack, i, *at(i), w, h, j, *at(j), *end, search + 12)
            if before is None or after is None or across_cut is None:
                continue
            # Motion over equal spells either side predicts the crossing.
            readings.append(
                [sign * (across_cut[q] - (after[q] - before[q]) / 2) for q in (0, 1)]
            )
    if not readings:
        return None
    return np.median(readings, axis=0)


def pooled(readings):
    """A robust centre of the readings and its standard error, per axis."""
    readings = np.asarray(readings, dtype=float)
    centre = np.median(readings, 0)
    for _ in range(20):
        scale = 1.4826 * np.median(np.abs(readings - centre), 0) + 0.2
        weight = np.clip(1 - ((readings - centre) / (4.7 * scale)) ** 2, 0, None) ** 2
        centre = (weight * readings).sum(0) / weight.sum(0)
    spread = 1.4826 * np.median(np.abs(readings - centre), 0)
    return centre, 1.2533 * spread / np.sqrt(len(readings))
