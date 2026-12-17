"""Find the column where a camera cuts sharply from one half to the other.

A sharp cut raises the contrast between two neighbouring columns at nearly every
row, in every frame. Goal posts, pitch lines and people only do so at some rows,
and the codec's block edges do so only weakly. A blended join leaves no such
column, so finding nothing does not show that the picture has no join.
"""

import cv2
import numpy as np

JOIN_FRAMES = 12
ROW_BLOCK = 40
# Contrast at the column relative to the columns beside it.
MIN_CONTRAST = 1.45
# How many times the contrast of the next best column it needs.
MIN_LEAD = 1.1
# Two like halves meet near the middle. Further out it is a post or a border.
MAX_OFF_CENTRE = 0.1
MIN_ROWS = 0.7
# Rows with less contrast than this, such as a clear sky, say nothing.
_FLAT = 0.6


def column_contrast(gray):
    """Each row block's contrast across every column, relative to its surroundings."""
    step = np.abs(np.diff(gray.astype(np.float32), axis=1))
    blocks = len(step) // ROW_BLOCK
    step = step[: blocks * ROW_BLOCK].reshape(blocks, ROW_BLOCK, -1).mean(axis=1)
    around = (cv2.blur(step, (21, 1)) * 21 - cv2.blur(step, (3, 1)) * 3) / 18
    return np.where(around > _FLAT, step / np.maximum(around, _FLAT), np.nan)


def find_join(contrasts):
    """Return the join in source pixels, or ``None``, with the measurements."""
    if not contrasts:
        return None, {"usable_columns": 0}
    stack = np.array(contrasts)
    # A block that is flat in most frames is left out, not counted against a join.
    seen = np.isfinite(stack).sum(axis=0) * 2 >= len(stack)
    over_time = np.full(seen.shape, np.nan)
    over_time[seen] = np.nanmedian(stack[:, seen], axis=0)
    usable = seen.sum(axis=0) * 2 >= len(seen)
    usable[:21] = usable[-21:] = False
    if not usable.any():
        return None, {"usable_columns": 0}
    score = np.zeros(len(usable))
    score[usable] = np.nanmedian(over_time[:, usable], axis=0)
    best = int(np.argmax(score))
    others = score.copy()
    others[max(0, best - 3) : best + 4] = 0
    rows = over_time[:, best]
    share = float(np.mean(rows[np.isfinite(rows)] > 1.25))
    evidence = {
        "column": best + 0.5,
        "contrast": round(float(score[best]), 3),
        "next_contrast": round(float(others.max()), 3),
        "rows": round(share, 3),
    }
    found = (
        score[best] >= MIN_CONTRAST
        and score[best] >= MIN_LEAD * others.max()
        and abs((best + 1) / (len(score) + 1) - 0.5) <= MAX_OFF_CENTRE
        and share >= MIN_ROWS
    )
    return (best + 0.5 if found else None), evidence
