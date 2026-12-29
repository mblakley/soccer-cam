"""The clip framer's choice over the Hare's looks, with a doubtful find refused unless it is confirmed.

A find of the chosen track is in doubt when the track comes to it afresh with a weak score, or when it stands outside
the field's outline without a strong one. It is kept only if the track goes on from it and the small model's own finds
stand at the looks that follow; one outside the outline must also have moved. A refused find is taken off its look's
list and the track is chosen again, so the last place is kept until something is confirmed.
"""

import logging
from collections.abc import Callable

import cv2
import numpy as np

from video_grouper.inference.world_geometry import build_field_geometry

logger = logging.getLogger(__name__)

WEAK = 0.3  # a find the track comes to afresh with less than this is in doubt
CLEAR = 0.5  # outside the outline, a find under this is in doubt wherever it stands
BREAK_S = 1.0  # a track that had no find for longer comes to the next one afresh
LOOKS_ON = 3  # the looks after a doubtful find that can confirm it
SEEN_AGAIN = 2  # how many of them the track must go on to
SAME_PX = 60.0  # how near the small model's find is for one of them
ROUNDS = 100
LEAST_PX = 6.0  # the least width of a ball


def widths_outside(places, polygon, size: tuple[int, int]) -> np.ndarray:
    """How wide the ball should be at each place outside the outline, px; 0 for a place inside it or on it. Where the
    outline does not say how wide, it is the width at its nearest point."""
    places = np.asarray(places, float).reshape(-1, 2)
    ring = np.asarray(polygon, np.float32).reshape(-1, 1, 2)
    out = np.zeros(len(places))
    far = np.array(
        [
            cv2.pointPolygonTest(ring, (float(x), float(y)), False) < 0
            for x, y in places
        ],
        bool,
    )
    field = build_field_geometry(np.asarray(polygon, float), image_size=size)
    if not far.any():
        return out
    if not field.valid:
        raise ValueError("clip framer: no ball size for this field outline")

    def wide_at(points) -> np.ndarray:
        with np.errstate(all="ignore"):
            wide = field.expected_ball_diameter_px(np.asarray(points, float))
        return np.where(np.isfinite(wide), np.maximum(wide, LEAST_PX), np.nan)

    out[far] = wide_at(places[far])
    if (unknown := np.flatnonzero(np.isnan(out))).size:
        a = np.asarray(polygon, float)
        along = np.roll(a, -1, 0) - a
        at = []
        for p in places[unknown]:
            share = ((p - a) * along).sum(1) / np.maximum((along**2).sum(1), 1e-9)
            near = a + np.clip(share, 0, 1)[:, None] * along
            at.append(near[np.hypot(*(near - p).T).argmin()])
        out[unknown] = np.nan_to_num(wide_at(at), nan=LEAST_PX)
    return out


def unconfirmed(times, rows, choice, links, hare, outside) -> list[tuple[int, int]]:
    """The finds of the track, as (look, find), that are in doubt and not confirmed.

    ``hare``: the small model's finds at every look. Finds linked behind a refused one are looked at as if the track
    came to each afresh. ``outside``: ``widths_outside`` of every look's finds.
    """
    on, out, gone = np.flatnonzero(np.asarray(choice) >= 0), [], False
    with_it: set[int] = set()
    reach = (LOOKS_ON + 0.5) * min(np.diff(times), default=0)

    def met(k) -> bool:
        if not len(hare[k]):
            return False
        gap = np.asarray(hare[k], float)[:, :2] - rows[k][choice[k], :2]
        return bool(np.hypot(*gap.T).min() <= SAME_PX)

    for n, k in enumerate(on):
        fresh = n == 0 or not links[k] or times[k] - times[on[n - 1]] > BREAK_S or gone
        gone = False
        score, wide = rows[k][choice[k], 2], outside[k][choice[k]]
        if (fresh and score < WEAK) or (wide and score < CLEAR):
            after = []
            for m in on[n + 1 :]:
                if times[m] - times[k] > reach or not links[m]:
                    break
                after.append(m)
            gone = not (len(after) >= SEEN_AGAIN and any(met(m) for m in after))
            if wide and not gone:
                m = after[-1]
                step = rows[m][choice[m], :2] - rows[k][choice[k], :2]
                gone = bool(np.hypot(*step) <= wide)
                with_it |= set() if gone else set(after)
            gone = gone and k not in with_it
        if gone:
            out.append((int(k), int(choice[k])))
    return out


def confirmed(
    choose: Callable[[list], tuple], times, rows, hare, polygon, size: tuple[int, int]
):
    """``choose(rows)``, the clip framer's choice, again and again without the finds ``unconfirmed`` names. A track
    that still has some after ``ROUNDS`` is given without them: a game never fails for it."""
    choice, links = choose(rows)
    if not any(map(len, rows)):
        return choice, links
    every = np.concatenate([np.asarray(r, float)[:, :2] for r in rows if len(r)])
    ends = np.cumsum([len(r) for r in rows])[:-1]
    outside = np.split(widths_outside(every, polygon, size), ends)
    rest = [np.arange(len(r)) for r in rows]
    for _ in range(ROUNDS):
        bad = unconfirmed(times, rows, choice, links, hare, outside)
        if not bad:
            return choice, links
        for k, i in bad:
            rest[k] = rest[k][rest[k] != i]
        short, links = choose([r[i] for r, i in zip(rows, rest, strict=True)])
        choice = np.array(
            [i[c] if c >= 0 else -1 for c, i in zip(short, rest, strict=True)]
        )
    choice, links = np.array(choice), np.array(links)
    left = 0
    while bad := unconfirmed(times, rows, choice, links, hare, outside):
        looks = [k for k, _ in bad]
        choice[looks], links[looks] = -1, False
        # the track comes to what follows afresh, not from before the refused find
        for k in looks:
            links[k + 1 + np.flatnonzero(choice[k + 1 :] >= 0)[:1]] = False
        left += len(looks)
    if left:
        logger.warning(
            "clip framer: %d unconfirmed finds left out after %d rounds", left, ROUNDS
        )
    return choice, links
