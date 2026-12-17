"""Score tracks against reviewed identities at sampled frames."""

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


def match_frame(reference, boxes, limit=0.35):
    """Pair reviewed feet ``(x, y)`` with boxes, one to one, within ``limit`` heights."""
    if not len(reference) or not len(boxes):
        return []
    boxes = np.asarray(boxes, dtype=float)
    height = boxes[:, 3] - boxes[:, 1]
    centre = (boxes[:, 0] + boxes[:, 2]) / 2
    points = np.asarray(reference, dtype=float)
    miss = (
        np.hypot(points[:, None, 0] - centre, points[:, None, 1] - boxes[:, 3]) / height
    )
    rows, cols = linear_sum_assignment(np.where(miss <= limit, miss, 1e3))
    return [
        (int(r), int(c)) for r, c in zip(rows, cols, strict=True) if miss[r, c] <= limit
    ]


def score_tracks(reference, tracks, limit=0.35):
    """``reference[frame] = [(player, x, y, certain)]``; ``tracks[frame] = [(track, box)]``.

    A wrong join is counted each time one track moves from one player to another. People
    marked uncertain are matched, so they do not become false positives, but not scored.
    """
    together, seen, predicted = defaultdict(int), defaultdict(int), defaultdict(int)
    history, owners = defaultdict(list), defaultdict(list)
    hits = total = extra = 0
    missed = []
    for frame in sorted(reference):
        people = reference[frame]
        rows = tracks.get(frame, [])
        pairs = dict(match_frame([p[1:3] for p in people], [b for _, b in rows], limit))
        used = set(pairs.values())
        ignored = {pairs[i] for i, p in enumerate(people) if not p[3] and i in pairs}
        for i, (player, x, y, certain) in enumerate(people):
            if not certain:
                continue
            total += 1
            seen[player] += 1
            if i not in pairs:
                missed.append((frame, player, x, y))
                continue
            track = rows[pairs[i]][0]
            hits += 1
            together[player, track] += 1
            history[track].append((frame, player))
            owners[player].append((frame, track))
        for j, (track, _) in enumerate(rows):
            if j not in ignored:
                predicted[track] += 1
            extra += j not in used
    players, ids = sorted(seen), sorted(predicted)
    shared = np.array([[together[p, t] for t in ids] for p in players]).reshape(
        len(players), len(ids)
    )
    rows, cols = linear_sum_assignment(-shared)
    agreed = int(shared[rows, cols].sum())
    wrong = [
        {"track": track, "frame": b[0], "from": a[1], "to": b[1]}
        for track, path in history.items()
        for a, b in zip(path, path[1:], strict=False)
        if a[1] != b[1]
    ]
    breaks = [
        {"player": player, "frame": b[0], "from": a[1], "to": b[1]}
        for player, path in owners.items()
        for a, b in zip(path, path[1:], strict=False)
        if a[1] != b[1]
    ]
    return {
        "detected": hits / max(total, 1),
        "extra_per_frame": extra / max(len(reference), 1),
        "idf1": 2 * agreed / max(total + sum(predicted.values()), 1),
        "tracks_per_player": sum(len({t for _, t in owners[p]}) for p in players)
        / max(len(players), 1),
        "wrong_joins": wrong,
        "breaks": breaks,
        "missed": missed,
    }
