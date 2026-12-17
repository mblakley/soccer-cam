"""Look for a misaligned seam away from the expected column.

People are sampled over the whole picture. At a misaligned seam, separate
people are doubled by one and the same displacement. Anywhere else a repeat
is a detail of one person's clothes and does not recur at that column. The
scan only names a column worth testing. The caller still has to put it through
the same held-out and off-seam checks as any other seam.
"""

import math
from collections import defaultdict

import numpy as np

from video_grouper.inference.stitch_match import (
    MAX_DX,
    MAX_DY,
    MAX_ECHO_MIDPOINT_DISTANCE,
    MIN_DX,
    _candidates,
    _within,
)
from video_grouper.inference.stitch_scout import background_control, isolated

SCAN_FRAMES = 160
PEOPLE_PER_FRAME = 8
COLUMN_STEP = 16
MIN_PEOPLE = 5
# After correcting for the columns and displacements tried. It is strict because
# team-mates share a kit, so their repeats are not fully independent.
MAX_CHANCE = 1e-4


def scan_samples(rows, start, end, size, stride):
    """Isolated people from frames spread over the recording, with empty views."""
    frames = [g for g in rows if start + 12 <= g < end - 12 - stride]
    if not frames:
        return []
    picks = np.linspace(0, len(frames) - 1, min(SCAN_FRAMES, len(frames)), dtype=int)
    samples = []
    for g in (frames[i] for i in sorted(set(picks.tolist()))):
        taken = 0
        # A different part of a crowded frame each time, and a cap on memory.
        order = np.random.default_rng(g).permutation(len(rows[g]))
        for ordinal in order.tolist():
            if taken == PEOPLE_PER_FRAME:
                break
            box = rows[g][ordinal]
            width, height = box[2:] - box[:2]
            x = float((box[0] + box[2]) / 2)
            if not (21 <= width <= 280 and 42 <= height <= 540) or not isolated(
                box, rows[g]
            ):
                continue
            quiet = background_control(g, x, box, rows, start, end, stride)
            if quiet is None:
                continue
            taken += 1
            x0, x1 = max(0, int(box[0]) - 40), min(size[0], int(box[2]) + 41)
            y0, y1 = max(0, int(box[1]) - 24), min(size[1], int(box[3]) + 24)
            for kind, frame in (("person", g), ("background", quiet[0])):
                samples.append(
                    {
                        "id": f"scan-{g}-{ordinal}-{kind}",
                        "window_id": f"scan-{g}-{ordinal}",
                        "frame": int(frame),
                        "kind": kind,
                        "seam_x": x,
                        "origin_xy": [x0, y0],
                        "bounds": [x0, y0, x1, y1],
                        "foreground_box": box.tolist(),
                        "width": x1 - x0,
                        "height": y1 - y0,
                    }
                )
    return samples


def _tail(hits, trials, rate):
    """Chance of at least ``hits`` in ``trials`` at a background ``rate``."""
    return sum(
        math.comb(trials, k) * rate**k * (1 - rate) ** (trials - k)
        for k in range(hits, trials + 1)
    )


def propose_column(samples, frames):
    """Return ``(column, evidence)``, with ``None`` when no column stands out."""
    people = [row for row in samples if row["kind"] == "person"]
    background = []
    for row in samples:
        if row["kind"] == "background":
            # Chosen because nobody is there, so it is a valid comparison however
            # soon after the person it was taken.
            apart = {
                "window_id": f"{row['window_id']}-background",
                "time_s": row["time_s"] + 60,
            }
            background.append((row | apart, frames[row["id"]]))
    spans = {
        row["window_id"]: (row["foreground_box"][0], row["foreground_box"][2])
        for row in people
    }
    by_window = defaultdict(list)
    # Each person brings their own empty view, so match them one at a time.
    for row, quiet in zip(people, background, strict=True):
        for match in _candidates([row], [frames[row["id"]]], row["seam_x"], [quiet]):
            if match.changing:
                by_window[match.window_id].append(
                    (match.xy[0] + match.delta[0] / 2, match.delta)
                )
    evidence = {"people": len(spans), "people_with_repeats": len(by_window)}
    if len(by_window) < MIN_PEOPLE:
        return None, evidence
    lows = np.array([low for low, _ in spans.values()])
    highs = np.array([high for _, high in spans.values()])
    trials = []
    for dx in range(MIN_DX, MAX_DX + 1):
        for dy in range(-MAX_DY, MAX_DY + 1):
            hits = {
                window: columns
                for window, matches in by_window.items()
                if (columns := [x for x, delta in matches if _within(delta, (dx, dy))])
            }
            if len(hits) < MIN_PEOPLE:
                continue
            for column in range(0, int(highs.max()) + 1, COLUMN_STEP):
                near = [
                    x
                    for columns in hits.values()
                    for x in columns
                    if abs(x - column) <= MAX_ECHO_MIDPOINT_DISTANCE
                ]
                here = sum(
                    any(abs(x - column) <= MAX_ECHO_MIDPOINT_DISTANCE for x in columns)
                    for columns in hits.values()
                )
                if here < MIN_PEOPLE:
                    continue
                crossing = int(np.count_nonzero((lows < column) & (highs > column)))
                crossing = max(crossing, here)
                elsewhere = len(spans) - crossing
                rate = (len(hits) - here + 1) / (elsewhere + 2)
                trials.append(
                    (
                        _tail(here, crossing, min(rate, 1.0)),
                        -here,
                        float(np.median(near)),
                        (dx, dy),
                        crossing,
                    )
                )
    if not trials:
        return None, evidence
    chance, here, column, delta, crossing = min(trials)
    tests = (highs.max() / COLUMN_STEP) * (MAX_DX - MIN_DX + 1) * (2 * MAX_DY + 1)
    evidence |= {
        "column": round(column, 1),
        "displacement": list(delta),
        "people_at_column": crossing,
        "people_repeating_it": -here,
        "chance": chance * tests,
    }
    return (column if chance * tests < MAX_CHANCE else None), evidence
