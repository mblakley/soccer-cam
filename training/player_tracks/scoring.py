"""Score tracks against reviewed identities at sampled frames."""

from collections import Counter, defaultdict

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


def keyed_boxes(track):
    """``(frame, x1, y1)`` of the detector box behind each entry of a track; entries
    made by splitting a box (key None) are left out."""
    keys = track.get("keys") or [b[:2] for b in track["boxes"]]
    return [
        (int(f), round(float(k[0]), 1), round(float(k[1]), 1))
        for f, k in zip(track["frames"], keys, strict=True)
        if k is not None
    ]


def track_at(tracks, key, frames=2, pixels=30.0):
    """The id of the track holding the box nearest ``(frame, x1, y1)``, else None.

    Answers can come from another detector run, at another stride: the box may be
    a frame or two away and a little moved.
    """
    frame, x, y = key
    best = None
    for track in tracks:
        for f, bx, by in keyed_boxes(track):
            miss = (abs(f - frame), float(np.hypot(bx - x, by - y)))
            if miss[0] <= frames and miss[1] <= pixels:
                if best is None or miss < best[0]:
                    best = (miss, track["id"])
    return None if best is None else best[1]


def score_pairs(tracks, items, answers):
    """Right, broken and wrong joins against ``answers[item] = "same" | "different"``.

    Other answers (two players in one box, not a player) are left out. A pair with
    an end no track holds is counted as ``not_found``.
    """
    out = dict.fromkeys(
        ("same_joined", "same_broken", "different_apart", "wrong_joins", "not_found"), 0
    )
    for item in items:
        answer = answers.get(item["id"])
        if item.get("kind") != "pair" or answer not in ("same", "different"):
            continue
        a, b = track_at(tracks, item["a"]), track_at(tracks, item["b"])
        if a is None or b is None:
            out["not_found"] += 1
        elif answer == "same":
            out["same_joined" if a == b else "same_broken"] += 1
        else:
            out["wrong_joins" if a == b else "different_apart"] += 1
    return out


def box_labels(tracks, labels):
    """Labels per box, ``{(frame, x1, y1): person}``, from per-track segments.

    Boxes are keyed by position, so labels made on one run score any later run that
    uses the same boxes.
    """
    out = {}
    for track in tracks:
        for start, end, person, confidence in labels.get(str(track["id"]), []):
            for key in keyed_boxes(track):
                if start <= key[0] <= end:
                    out[key] = (person, confidence)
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
        for key in keyed_boxes(track):
            frame = key[0]
            label = reference.get(key)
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


def track_of_boxes(tracks):
    """``{(frame, x1, y1): track id}`` for a player_tracks/1 run."""
    return {key: t["id"] for t in tracks for key in keyed_boxes(t)}


def score_human(tracks, manifest, labels):
    """Score one run against a person's answers to a player-label set.

    Pairs: a "same" pair split across tracks is a break, a "different" pair in one
    track is a wrong join. Pairs whose boxes the run does not keep are not scored.
    "a_mixed"/"b_mixed" say that side's piece, as the set showed it, already holds
    more than one person; they are listed under "mixed" and not scored as a pair.
    "not_player" (A or B is not playing) is listed under "not_player".
    Ball: each "player" answer is credited to the run's track holding that box.
    """
    owner = track_of_boxes(tracks)
    items = {i["id"]: i for i in manifest["items"]}
    pairs = Counter()
    wrong, broken, mixed, outsiders = [], [], [], []
    on_ball, ball = Counter(), Counter()
    for row in labels.values() if isinstance(labels, dict) else labels:
        item = items.get(row["item"])
        if item is None:
            continue
        if item["kind"] == "pair":
            if row["answer"] == "unsure":
                pairs["unsure"] += 1
                continue
            if row["answer"] == "not_player":
                pairs["not a player"] += 1
                outsiders.append(item["id"])
                continue
            if row["answer"] in ("a_mixed", "b_mixed"):
                pairs["piece mixed"] += 1
                mixed.append(f"{item['id']} {row['answer'][0].upper()}")
                continue
            one, other = owner.get(tuple(item["a"])), owner.get(tuple(item["b"]))
            if one is None or other is None:
                pairs["not kept"] += 1
                continue
            together = one == other
            if row["answer"] == "same":
                pairs["same, joined" if together else "same, broken"] += 1
                if not together:
                    broken.append(item["id"])
            else:
                pairs["different, joined" if together else "different, apart"] += 1
                if together:
                    wrong.append(item["id"])
        else:
            ball[row["answer"]] += 1
            if row["answer"] == "player":
                track = owner.get(tuple(row["box"]))
                on_ball[track if track is not None else "untracked"] += 1
    return {
        "pairs": dict(pairs),
        "wrong_joins": wrong,
        "breaks": broken,
        "mixed": mixed,
        "not_player": outsiders,
        "ball_answers": dict(ball),
        "on_ball": dict(on_ball),
    }


def top_agreement(on_ball, ranked, teams, top=3):
    """Per team: how many of the person's top ``top`` on-ball tracks the ranking also
    puts in its top ``top``. ``ranked`` rows carry track, team and involvements."""
    out = {}
    for team in teams:
        ours = [
            int(r["track"])
            for r in sorted(
                (r for r in ranked if r["team"] == team),
                key=lambda r: -int(r["involvements"]),
            )
        ][:top]
        team_tracks = {int(r["track"]) for r in ranked if r["team"] == team}
        theirs = [
            t
            for t, _ in sorted(on_ball.items(), key=lambda kv: -kv[1])
            if t in team_tracks
        ][:top]
        out[team] = {
            "person": theirs,
            "ranking": ours,
            "agree": len(set(ours) & set(theirs)),
        }
    return out


def main():
    import argparse
    import csv
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Score a run against human answers")
    parser.add_argument("--run", type=Path, required=True, help="player_tracks/1 JSON")
    parser.add_argument(
        "--set", type=Path, required=True, help="player-label set folder"
    )
    parser.add_argument("--involvement", type=Path, help="involvement.csv of the run")
    args = parser.parse_args()
    tracks = json.loads(args.run.read_text(encoding="utf-8"))["tracks"]
    manifest = json.loads((args.set / "manifest.json").read_text(encoding="utf-8"))
    labels_path = args.set / "labels.json"
    labels = (
        json.loads(labels_path.read_text(encoding="utf-8"))
        if labels_path.exists()
        else []
    )
    result = score_human(tracks, manifest, labels)
    if args.involvement:
        ranked = list(csv.DictReader(args.involvement.open(encoding="utf-8")))
        teams = sorted({r["team"] for r in ranked})
        result["top3"] = top_agreement(
            {k: v for k, v in result["on_ball"].items() if k != "untracked"},
            ranked,
            teams,
        )
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
