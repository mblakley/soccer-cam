"""Give unnamed pieces to named players by how they look, over the whole game.

Each team's players are the numbers the clips' reads already named. A player's look is
the mean image embedding of the crops of every piece carrying their number; an unnamed
piece goes to the player it looks most like, only where that player could have been and
only when it clearly beats the next best. Embeddings are the ones tracking cached in
``segNN-crops.looks.npz``; no model is run here.

Also reports why the rest is unnamed, and writes blind picture pairs for a reviewer::

    python -m training.player_tracks.game_gallery --folders NEWEST OLDER \
        --camera camera.json --game-json game.json --roster roster.csv \
        --output out.json --verify verify/ --key verify-key.jsonl
"""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from training.player_tracks.camera import FieldCamera
from training.player_tracks.game_chains import (
    BLANK,
    LEAD,
    SUPPORT,
    Limits,
    chains_of,
    cut_joins,
    load_game,
    name_chains,
    share,
    weights,
)

QUESTION = "Are A and B the same player?"
DURATIONS = ((5, "under 5 s"), (30, "5-30 s"), (120, "30 s-2 min"), (1e9, "longer"))


@dataclass(frozen=True)
class Rules:
    min_seconds: float = 5.0  # shortest unnamed piece worth assigning
    far: float = 0.3  # largest look distance accepted, as tracking's gallery_limit
    margin: float = 0.06  # win over the second best, as tracking's gallery_margin
    overlap: float = 0.25  # seconds a player may be seen twice at a cut
    speed: float = 9.0  # m/s
    noise_metres: float = 1.0
    player_seconds: float = 30.0  # named time before a number counts as a player
    on_field: int = 11


def why_unnamed(reads):
    """Which way a piece's reads failed to name it."""
    total = list(weights(reads).items())
    if not total:
        return "no_reads"
    if total[0][1] < SUPPORT:
        return "below_threshold"
    rivals = [w for n, w in total[1:] if n not in total[0][0]]
    if total[0][1] < LEAD * max(rivals, default=0):
        return "conflicting"
    # The vote passes, so the number was refused: a stripe "1" or a disputed chain.
    return "refused"


def unnamed_report(tracks, numbers, clips):
    """Unnamed track seconds by cause, and the unnamed pieces by length."""
    cause = defaultdict(float)
    length = {name: [0, 0.0] for _, name in DURATIONS}
    total = 0.0
    for t, number in zip(tracks, numbers, strict=True):
        seconds = len(t.frames) * 4 / clips[t.seg][2]
        total += seconds
        if number:
            continue
        cause[why_unnamed(t.reads)] += seconds
        name = next(n for limit, n in DURATIONS if seconds < limit)
        length[name][0] += 1
        length[name][1] += seconds
    unnamed = sum(cause.values())
    return {
        "track_seconds": round(total),
        "unnamed_share": round(unnamed / max(total, 1), 3),
        "cause_share_of_unnamed": {
            k: round(v / max(unnamed, 1), 3) for k, v in cause.items()
        },
        "pieces_by_length": {
            k: {"pieces": n, "share_of_unnamed_time": round(s / max(unnamed, 1), 3)}
            for k, (n, s) in length.items()
        },
    }


def unit(vectors):
    mean = np.mean(vectors, axis=0)
    return mean / np.linalg.norm(mean)


class Player:
    """Where one numbered player has been seen, and their looks."""

    def __init__(self):
        self.pieces = {}  # track index -> (frames, feet)
        self.vectors = {}  # track index -> (sum of embeddings, count)

    def add(self, i, track, vectors):
        self.pieces[i] = (track.frames, track.feet)
        if vectors:
            self.vectors[i] = (np.sum(vectors, axis=0), len(vectors))

    def look(self, without=None):
        kept = [v for i, v in self.vectors.items() if i != without]
        if not kept:
            return None
        total = np.sum([s for s, _ in kept], axis=0)
        return total / np.linalg.norm(total)

    def fits(self, track, fps, rules, without=None):
        """Never on the field with ``track``, and able to get there and away."""
        mine = [p for i, p in self.pieces.items() if i != without]
        if not mine:
            return True
        frames = np.concatenate([f for f, _ in mine])
        feet = np.concatenate([x for _, x in mine])
        if np.isin(track.frames, frames).sum() * 4 / fps > rules.overlap:
            return False
        order = np.argsort(frames, kind="stable")
        frames, feet = frames[order], feet[order]
        ends = []
        before = np.searchsorted(frames, track.frames[0]) - 1
        if before >= 0:
            ends.append((feet[before], track.feet[0], track.frames[0] - frames[before]))
        after = np.searchsorted(frames, track.frames[-1], side="right")
        if after < len(frames):
            ends.append((track.feet[-1], feet[after], frames[after] - track.frames[-1]))
        return all(
            np.linalg.norm(a - b) <= rules.speed * gap / fps + rules.noise_metres
            for a, b, gap in ends
        )


def ranked(players, track, look, fps, rules, without=None):
    """``[(distance, number)]`` of the players ``track`` could be, nearest first."""
    out = []
    for (team, number), player in players.items():
        if team != track.team or not player.fits(track, fps, rules, without):
            continue
        theirs = player.look(without)
        if theirs is not None:
            out.append((float(1 - look @ theirs), number))
    return sorted(out)


def winner(found, rules):
    """``(number, distance, margin)`` of a clear best, else ``None``."""
    if not found:
        return None
    best, number = found[0]
    margin = (found[1][0] if len(found) > 1 else 1.0) - best
    if best > rules.far or margin < rules.margin:
        return None
    return number, best, margin


def assign(players, tracks, open_pieces, looks, fps, rules=Rules()):
    """``{track index: (number, distance, margin)}``, clearest first.

    Looks stay those of the number-named pieces, so a wrong assignment cannot pull the
    player's look towards itself; only where the player has been is updated.
    """
    # Ranked once; an assignment can only take that one player away from others.
    found = {
        i: ranked(players, tracks[i], looks[i], fps, rules) for i in sorted(open_pieces)
    }
    done = {}
    while True:
        best = None
        for i, options in found.items():
            got = winner(options, rules)
            if got and (best is None or got[2] > best[1][2]):
                best = (i, got)
        if best is None:
            return done
        i, got = best
        done[i] = got
        del found[i]
        key = (tracks[i].team, got[0])
        player = players[key]
        player.pieces[i] = (tracks[i].frames, tracks[i].feet)
        for j, options in found.items():
            if tracks[j].team != key[0]:
                continue
            if not player.fits(tracks[j], fps, rules):
                found[j] = [o for o in options if o[1] != key[1]]


def held_out(players, tracks, looks, fps, rules=Rules()):
    """Accuracy on named pieces hidden one at a time: the check on the margin."""
    out = []
    for (team, number), player in players.items():
        for i in player.vectors:
            t = tracks[i]
            if len(t.frames) * 4 / fps < rules.min_seconds:
                continue
            found = ranked(players, t, looks[i], fps, rules, without=i)
            if found:
                margin = (found[1][0] if len(found) > 1 else 1.0) - found[0][0]
                out.append((margin, found[0][0], found[0][1] == number))
    table = {}
    for margin in (0.0, 0.02, rules.margin, 0.1, 0.15):
        kept = [ok for m, d, ok in out if m >= margin and d <= rules.far]
        table[f"margin>={margin}"] = {
            "accepted": len(kept),
            "of": len(out),
            "right": round(float(np.mean(kept)), 3) if kept else None,
        }
    return table


def over_eleven(tracks, numbers, fps, rules=Rules()):
    """Seconds with more than a team's players named on the field."""
    seen = defaultdict(set)
    for t, number in zip(tracks, numbers, strict=True):
        if number:
            for f in t.frames:
                seen[t.team, int(f)].add(number)
    out = defaultdict(float)
    for (team, _), names in seen.items():
        if len(names) > rules.on_field:
            out[team] += 4 / fps
    return {k: round(v, 1) for k, v in out.items()}


def strip(crops, sizes, tall=384):
    """Crops side by side at their real shape, upscaled."""
    import cv2

    shown = [
        cv2.resize(
            np.asarray(c),
            (max(int(round(tall * w / h)), 1), tall),
            interpolation=cv2.INTER_CUBIC,
        )
        for c, (w, h) in zip(crops, sizes, strict=True)
    ]
    gap = np.full((tall, 8, 3), 255, np.uint8)
    return np.hstack([x for s in shown for x in (s, gap)][:-1])


def write_items(tracks, players, chosen, sources, folder, key_path, seed):
    """Picture pairs for a reviewer; what each should show goes in ``key_path``."""
    import cv2

    from training.player_tracks.appearance import load_crops

    opened = {}

    def clip(seg):
        if seg not in opened:
            tag = f"seg{seg:02d}"
            path = Path(sources[tag]["folder"]) / f"{tag}-crops.npz"
            with np.load(path) as file:
                opened[seg] = (load_crops(path), file["rows"])
        return opened[seg]

    def largest(seg, ids, count=4):
        _, rows = clip(seg)
        ids = [int(i) for i in ids if i >= 0]
        area = (rows[ids, 3] - rows[ids, 1]) * (rows[ids, 4] - rows[ids, 2])
        return sorted(np.array(ids)[np.argsort(-area)[:count]].tolist())

    def picture(seg, ids, label):
        crops, rows = clip(seg)
        body = strip(
            [crops[i] for i in ids],
            [(rows[i, 3] - rows[i, 1], rows[i, 4] - rows[i, 2]) for i in ids],
        )
        band = np.full((body.shape[0], 70, 3), 255, np.uint8)
        cv2.putText(band, label, (12, 210), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
        return np.hstack([band, body])

    rng = np.random.default_rng(seed)
    order = sorted(chosen)
    rng.shuffle(order)
    folder.mkdir(parents=True, exist_ok=True)
    items, keys = [], []
    for i in order[:40]:
        t, (number, distance, margin) = tracks[i], chosen[i]

        def clear(j, team=t.team, number=number):
            """Reads of the number on piece ``j``, from boxes nobody overlapped."""
            other = tracks[j]
            return [
                (row, r[1])
                for r, row in zip(other.reads, other.read_rows, strict=True)
                if r[0] == number and not r[2] and other.team == team
            ]

        named = players[t.team, number].vectors
        ref = max(named, key=lambda j: sum(w for _, w in clear(j)))
        seen = [row for row, _ in clear(ref)]
        ref_ids = largest(tracks[ref].seg, seen)
        if len(ref_ids) < 4:  # too few clear reads: fill from the same piece
            spare = [c for c in tracks[ref].crops if c not in ref_ids]
            ref_ids += largest(tracks[ref].seg, spare, 4 - len(ref_ids))
        a = picture(t.seg, largest(t.seg, t.crops), "A")
        b = picture(tracks[ref].seg, ref_ids, "B")
        wide = max(a.shape[1], b.shape[1])
        a, b = (
            np.pad(x, ((0, 0), (0, wide - x.shape[1]), (0, 0)), constant_values=255)
            for x in (a, b)
        )
        name = f"item{len(items) + 1:02d}"
        line = np.full((12, wide, 3), 0, np.uint8)
        cv2.imwrite(str(folder / f"{name}.jpg"), np.vstack([a, line, b]))
        items.append({"id": name, "image": f"{name}.jpg", "question": QUESTION})
        keys.append(
            {
                "id": name,
                "piece": t.key,
                "reference_piece": tracks[ref].key,
                "team": t.team,
                "number": number,
                "distance": round(distance, 3),
                "margin": round(margin, 3),
                "reference_clear_reads": len(seen),
            }
        )
    for path, rows in ((folder / "items.jsonl", items), (key_path, keys)):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return len(items)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folders", type=Path, nargs="+", required=True)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--game-json", type=Path, required=True)
    parser.add_argument("--roster", type=Path, help="CSV with a number column")
    parser.add_argument("--roster-team", default="white")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", type=Path, help="write reviewer picture pairs here")
    parser.add_argument("--key", type=Path, help="answers, kept out of --verify")
    parser.add_argument("--seed", type=int, default=20260531)
    args = parser.parse_args(argv)
    if args.verify and not args.key:
        parser.error("--verify needs --key")
    rules = Rules()
    camera = FieldCamera.load(args.camera)
    game = json.loads(args.game_json.read_text(encoding="utf-8-sig"))
    roster = set()
    if args.roster:
        with open(args.roster, encoding="utf-8-sig") as file:
            roster = {
                r["number"] for r in csv.DictReader(file) if r["number"].isdigit()
            }
    tracks, clips, sources = load_game(args.folders, camera, game)
    print("loaded", len(clips), "clips", len(tracks), "tracks", flush=True)
    fps = float(np.median([c[2] for c in clips.values()]))

    # Start from the cut joins: a track keeps its own number, the chain fills gaps.
    chains = chains_of(len(tracks), cut_joins(tracks, clips, Limits()))
    number = [None] * len(tracks)
    for chain, name in zip(chains, name_chains(tracks, chains), strict=True):
        for i in chain:
            own = tracks[i].number
            number[i] = own if own and own not in BLANK else name

    vectors = {}
    for seg in clips:
        tag = f"seg{seg:02d}"
        with np.load(Path(sources[tag]["folder"]) / f"{tag}-crops.looks.npz") as file:
            vectors[seg] = dict(zip(file["rows"].tolist(), file["looks"], strict=True))
    mine = [
        [vectors[t.seg][c] for c in t.crops.tolist() if c in vectors[t.seg]]
        for t in tracks
    ]
    looks = {i: unit(v) for i, v in enumerate(mine) if v}

    seconds = defaultdict(float)
    for t, n in zip(tracks, number, strict=True):
        if n:
            seconds[t.team, n] += len(t.frames) * 4 / clips[t.seg][2]
    players = {
        key: Player()
        for key, s in seconds.items()
        if s >= rules.player_seconds
        and (not roster or key[0] != args.roster_team or key[1] in roster)
    }
    for i, (t, n) in enumerate(zip(tracks, number, strict=True)):
        if (t.team, n) in players:
            players[t.team, n].add(i, t, mine[i])

    wanted = [
        i
        for i, t in enumerate(tracks)
        if not number[i] and len(t.frames) * 4 / clips[t.seg][2] >= rules.min_seconds
    ]
    open_pieces = [i for i in wanted if i in looks]
    check = held_out(players, tracks, looks, fps, rules)
    before_eleven = over_eleven(tracks, number, fps, rules)
    # Margins of every candidate piece, before any assignment narrows the field.
    margins = []
    for i in open_pieces:
        found = ranked(players, tracks[i], looks[i], fps, rules)
        if found:
            margins.append((found[1][0] if len(found) > 1 else 1.0) - found[0][0])
    print("assigning", len(open_pieces), "pieces", flush=True)
    chosen = assign(players, tracks, open_pieces, looks, fps, rules)
    print("assigned", len(chosen), flush=True)
    after = [chosen[i][0] if i in chosen else n for i, n in enumerate(number)]

    def spread(values):
        if not values:
            return None
        return dict(
            zip(
                ("p10", "p25", "p50", "p75", "p90"),
                np.percentile(values, [10, 25, 50, 75, 90]).round(3).tolist(),
                strict=True,
            )
        )

    result = {
        "schema": "game_gallery/1",
        "clips": sources,
        "why_unnamed": unnamed_report(tracks, number, clips),
        "players": {
            team: sum(k[0] == team for k in players)
            for team in sorted({k[0] for k in players})
        },
        "unnamed_pieces_long_enough": len(wanted),
        "with_a_cached_look": len(open_pieces),
        "assigned": len(chosen),
        "assigned_seconds": round(
            sum(len(tracks[i].frames) * 4 / clips[tracks[i].seg][2] for i in chosen)
        ),
        "named_share": {
            "before": round(share(tracks, number), 3),
            "after": round(share(tracks, after), 3),
        },
        "margin_of_candidates": spread(margins),
        "margin_of_assigned": spread([m for _, _, m in chosen.values()]),
        "held_out_named_pieces": check,
        "seconds_over_eleven": {
            "before": before_eleven,
            "after": over_eleven(tracks, after, fps, rules),
        },
    }
    if args.verify:
        result["verify_items"] = write_items(
            tracks, players, chosen, sources, args.verify, args.key, args.seed
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "clips"}))


if __name__ == "__main__":
    main()
