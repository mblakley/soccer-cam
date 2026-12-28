"""Find detector responses that stay at one source position longer than a ball rests."""

from collections import defaultdict

import numpy as np


def fixed_response_rows(
    times,
    frames,
    height,
    *,
    radius=0.013,
    min_run_s=60.0,
    max_gap_s=10.0,
    min_share=0.10,
    floor=0.05,
):
    """Mark the rows of each detected frame that belong to a fixed response.

    ``times`` has one presentation time per detected frame. ``frames`` has one array of
    source-pixel ``x, y, score`` rows per frame. A response is fixed when rows inside one
    spot's own scatter recur, with no gap longer than ``max_gap_s``, through a run longer
    than ``min_run_s`` and in at least ``min_share`` of that run's frames. A ball resting
    for a set piece makes a shorter run, so a kick-off or goal-kick spot that is used many
    times is kept. Only rows inside a qualifying run are marked.
    """
    times = np.asarray(times, dtype=float)
    frames = [np.asarray(rows, dtype=float).reshape(-1, 3) for rows in frames]
    if len(times) != len(frames) or np.any(np.diff(times) <= 0):
        raise ValueError("One increasing time per detected frame is required")
    marks = [np.zeros(len(rows), dtype=bool) for rows in frames]
    counts = [len(rows) for rows in frames]
    if len(times) < 2 or not sum(counts):
        return marks
    points = np.concatenate(frames)
    owner = np.repeat(np.arange(len(frames)), counts)
    row = np.concatenate([np.arange(n) for n in counts])
    keep = points[:, 2] >= floor
    points, owner, row = points[keep, :2], owner[keep], row[keep]
    reach = radius * height
    need = max(3, int(np.ceil(min_share * min_run_s / np.median(np.diff(times)))))
    cells = np.floor(points / reach).astype(np.int64)
    keys = cells[:, 0] * 1_000_003 + cells[:, 1]
    # One count per frame and cell, so several rows in one frame count once.
    pairs = np.unique(np.stack([keys, owner], axis=1), axis=0)
    cell_keys, cell_frames = np.unique(pairs[:, 0], return_counts=True)
    by_cell = np.argsort(keys, kind="stable")
    sorted_keys = keys[by_cell]
    by_x = np.argsort(points[:, 0], kind="stable")
    sorted_x = points[by_x, 0]
    spots = defaultdict(list)

    def x_band(x, half_width):
        # Round outward for the index lookup. Exact tests below decide membership.
        width = np.nextafter(half_width, np.inf)
        first = np.searchsorted(sorted_x, np.nextafter(x - width, -np.inf))
        stop = np.searchsorted(sorted_x, np.nextafter(x + width, np.inf), side="right")
        return by_x[first:stop]

    def within_reach(center):
        band = x_band(center[0], reach)
        return band[np.linalg.norm(points[band] - center, axis=1) < reach]

    # stable: equal cells are taken in their own order on every machine
    for key in cell_keys[np.argsort(-cell_frames, kind="stable")]:
        first = np.searchsorted(sorted_keys, key)
        stop = np.searchsorted(sorted_keys, key, side="right")
        seed = points[by_cell[first:stop]]
        center = np.median(seed, axis=0)
        for _ in range(2):
            near = points[within_reach(center)]
            center = np.median(near, axis=0)
        if not len(near):
            continue
        cell_x, cell_y = np.floor(center / reach).astype(int)
        adjacent_spots = (
            other
            for x in range(cell_x - 2, cell_x + 3)
            for y in range(cell_y - 2, cell_y + 3)
            for other in spots.get((x, y), ())
        )
        if any(np.linalg.norm(center - other) < reach for other in adjacent_spots):
            continue
        if len(np.unique(owner[within_reach(center)])) < need:
            # A spot split over neighbouring cells is counted here, around its centre.
            continue
        spots[cell_x, cell_y].append(center)
        scatter = 1.4826 * np.median(np.abs(near - center), axis=0)
        tolerance = np.clip(3 * scatter + 2, 4, reach)
        band = x_band(center[0], tolerance[0])
        members = band[np.all(np.abs(points[band] - center) <= tolerance, axis=1)]
        occupied = np.unique(owner[members])
        if len(occupied) < need:
            continue
        breaks = np.flatnonzero(np.diff(times[occupied]) > max_gap_s) + 1
        for run in np.split(occupied, breaks):
            first, last = run[0], run[-1]
            if times[last] - times[first] >= min_run_s and len(run) >= min_share * (
                last - first + 1
            ):
                member_frames = owner[members]
                inside = members[(member_frames >= first) & (member_frames <= last)]
                for frame, index in zip(owner[inside], row[inside], strict=True):
                    marks[frame][index] = True
    return marks
