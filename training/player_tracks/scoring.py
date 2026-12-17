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


def box_labels(tracks, labels):
    """Labels per box, ``{(frame, x1, y1): person}``, from per-track segments.

    Boxes are keyed by position, so labels made on one run score any later run that
    uses the same boxes.
    """
    out = {}
    for track in tracks:
        for start, end, person, confidence in labels.get(str(track["id"]), []):
            for frame, box in zip(track["frames"], track["boxes"], strict=True):
                if start <= frame <= end:
                    out[frame, round(box[0], 1), round(box[1], 1)] = (
                        person,
                        confidence,
                    )
    return out


def specific(person):
    """True for a label that names one person (a number, keeper or referee)."""
    words = person.split()
    return words[0] in {"referee", "keeper"} or words[-1].isdigit()


def different_people(one, other):
    """Two labels surely belong to different people: different teams, or two names."""
    if one == other:
        return False
    return one.split()[0] != other.split()[0] or (specific(one) and specific(other))


def runs(path, steady):
    """``(first_frame, person)`` for each stretch of at least ``steady`` boxes.

    Labels come from crops 0.5 s apart, so a brief flip while two players overlap
    says more about the label than the track.
    """
    out = []
    for i, (frame, person) in enumerate(path):
        if i and person == path[i - 1][1]:
            continue
        length = 0
        while i + length < len(path) and path[i + length][1] == person:
            length += 1
        if length >= steady and (not out or out[-1][1] != person):
            out.append((frame, person))
    return out


def tracks_to_cover(counts, share):
    """Fewest tracks that together hold ``share`` of one person's named boxes."""
    counts = np.sort(np.asarray(counts))[::-1]
    return int(np.searchsorted(np.cumsum(counts), share * counts.sum()) + 1)


def score_labelled(
    tracks,
    reference,
    ignore=("bench",),
    certain=("sure", "likely"),
    steady=10,
    cover=0.9,
):
    """Identity scores over labelled boxes.

    Identity agreement and tracks per person use confident labels that name one person.
    A wrong join is a track that moves to another team at any confidence (shirt colour
    is never in doubt), or between two confidently named people, each held for
    ``steady`` boxes.
    """
    together, by_track = defaultdict(int), defaultdict(list)
    for track in tracks:
        for frame, box in zip(track["frames"], track["boxes"], strict=True):
            label = reference.get((frame, round(box[0], 1), round(box[1], 1)))
            if label is None or label[0].split()[0] in ignore:
                continue
            person, confidence = label
            sure = confidence in certain
            # Unsure labels still say which team.
            by_track[track["id"]].append((frame, person if sure else person.split()[0]))
            if sure and specific(person):
                together[person, track["id"]] += 1
    people = sorted({p for p, _ in together})
    ids = sorted({t for _, t in together})
    shared = np.array([[together[p, t] for t in ids] for p in people]).reshape(
        len(people), len(ids)
    )
    rows, cols = linear_sum_assignment(-shared)
    total = int(shared.sum())
    # A track belongs to the person most of its named boxes show.
    owners = defaultdict(set)
    for c, track in enumerate(ids):
        owners[people[int(shared[:, c].argmax())]].add(track)
    switches = []
    for track, path in by_track.items():
        named = None  # last confidently named person, even across team-only stretches
        stretches = runs(path, steady)
        for before, after in zip(stretches, stretches[1:], strict=False):
            if specific(before[1]):
                named = before[1]
            changed = different_people(before[1], after[1]) or (
                named is not None
                and specific(after[1])
                and different_people(named, after[1])
            )
            if changed:
                switches.append(
                    {
                        "track": track,
                        "frame": after[0],
                        "from": named if specific(after[1]) and named else before[1],
                        "to": after[1],
                    }
                )
    return {
        "named_boxes": total,
        "idf1_tracked": float(shared[rows, cols].sum() / max(total, 1)),
        "people": len(people),
        "tracks_per_person": float(
            np.mean([tracks_to_cover(row, cover) for row in shared]) if people else 0.0
        ),
        "tracks_per_person_any": float(
            sum(len(v) for v in owners.values()) / max(len(people), 1)
        ),
        "wrong_joins": switches,
    }
