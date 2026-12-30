"""Chain tracks across clips and vote one shirt number over each whole chain.

Each clip is tracked and named on its own, so a number read in one clip never reaches the
same player in the next. The camera cuts its recording without a gap: a track that ends
with one clip and one that starts with the next, same kit, a few metres apart, are one
player. Raw per-crop reads are pooled along the chain and voted as one track's would be.

A clip's folder holds ``segNN-tracks.json``, ``segNN-numbers.json``, ``segNN-crops.npz``
and ``stats/segNN/done.json`` (which kit letter is which colour). Folders are tried in
order, so put the newest copy first::

    python -m training.player_tracks.game_chains --folders NEWEST OLDER \
        --camera camera.json --game-json game.json --roster roster.csv --output out.json
"""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from training.player_tracks.bystanders import bystanding
from training.player_tracks.camera import FieldCamera
from training.player_tracks.numbers import clean, vote
from training.player_tracks.shape import ExpectedHeight, box_iou, whole_players

SUPPORT = 2.4  # weight a number needs, as in tracking.Piece.number
LEAD = 2.0
BLANK = {"1"}  # stripes and creases read as "1"; dropped as the game stats drop it


@dataclass
class Track:
    seg: int
    id: int
    team: str
    number: str | None  # as the clip's own tracking named it
    frames: np.ndarray  # global frames
    feet: np.ndarray  # metres on the field
    reads: list = field(default_factory=list)  # (number, weight, crowded, confidence)
    crops: np.ndarray | None = None  # crop row behind each frame, -1 where none
    read_rows: list = field(default_factory=list)  # crop row of each read
    raw: list = field(default_factory=list)  # every numeric read: (text, confidence)

    @property
    def key(self):
        return f"seg{self.seg:02d}:{self.id}"


@dataclass(frozen=True)
class Limits:
    edge_seconds: float = 1.0  # how close to the cut a track must end or start
    cut_metres: float = 3.0
    gap_seconds: float = 6.0  # in-clip joins
    speed: float = 9.0  # m/s
    noise_metres: float = 1.0


def one_to_one(cost):
    """Cheapest pairing of rows with columns; infinite cost means never."""
    if not cost.size:
        return []
    big = 1e9
    rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, big))
    return [(i, j) for i, j in zip(rows, cols, strict=True) if np.isfinite(cost[i, j])]


def cut_joins(tracks, clips, limits=Limits()):
    """``[(before, after)]`` track indexes joined across clip cuts.

    ``clips[seg]`` is ``(first frame, end frame, fps)``.
    """
    joins = []
    for seg in sorted(clips):
        if seg + 1 not in clips:
            continue
        _, end, fps = clips[seg]
        start = clips[seg + 1][0]
        edge = limits.edge_seconds * fps
        if start - end > edge:  # recording stopped between these two clips
            continue
        last = [
            i
            for i, t in enumerate(tracks)
            if t.seg == seg and t.frames[-1] >= end - edge
        ]
        first = [
            i
            for i, t in enumerate(tracks)
            if t.seg == seg + 1 and t.frames[0] <= start + edge
        ]
        cost = np.full((len(last), len(first)), np.inf)
        for a, i in enumerate(last):
            for b, j in enumerate(first):
                gap = float(np.linalg.norm(tracks[i].feet[-1] - tracks[j].feet[0]))
                if tracks[i].team == tracks[j].team and gap <= limits.cut_metres:
                    cost[a, b] = gap
        joins += [(last[a], first[b]) for a, b in one_to_one(cost)]
    return joins


def gap_joins(tracks, clips, limits=Limits(), sole=False):
    """``[(before, after)]`` joins over short gaps inside one clip.

    With ``sole``, only where neither end has any other player it could be.
    """
    joins = []
    for seg, (_, _, fps) in sorted(clips.items()):
        here = [i for i, t in enumerate(tracks) if t.seg == seg]
        cost = np.full((len(here), len(here)), np.inf)
        for a, i in enumerate(here):
            for b, j in enumerate(here):
                one, two = tracks[i], tracks[j]
                gap = (two.frames[0] - one.frames[-1]) / fps
                if one.team != two.team or not 0 < gap <= limits.gap_seconds:
                    continue
                away = float(np.linalg.norm(one.feet[-1] - two.feet[0]))
                reach = limits.speed * gap + limits.noise_metres
                if away <= reach:
                    cost[a, b] = away / reach + gap / limits.gap_seconds
        can = np.isfinite(cost)
        if sole:
            only = (can.sum(1, keepdims=True) == 1) & (can.sum(0, keepdims=True) == 1)
            cost = np.where(can & only, cost, np.inf)
        joins += [(here[a], here[b]) for a, b in one_to_one(cost)]
    return joins


def chains_of(count, joins):
    """Groups of track indexes linked by ``joins``."""
    root = list(range(count))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for a, b in joins:
        root[find(a)] = find(b)
    groups = defaultdict(list)
    for i in range(count):
        groups[find(i)].append(i)
    return list(groups.values())


def weights(reads):
    total = defaultdict(float)
    for read in reads:
        total[read[0]] += read[1]
    return dict(sorted(total.items(), key=lambda item: -item[1]))


def name_chains(tracks, chains, sure=0.85, overlap=0.25, fps=19.48):
    """Each chain's number by the tracker's own rules, ``None`` where unnamed.

    A vote over the pooled reads; failing that, one sure read from an uncrowded box of a
    number the team is voted to wear and whose wearers are not on the field with it.
    """
    pooled = [[r for i in c for r in tracks[i].reads] for c in chains]
    names = [vote(reads, SUPPORT, LEAD) for reads in pooled]
    worn = defaultdict(list)  # (team, number) -> frames of the chains voted to wear it
    for chain, number in zip(chains, names, strict=True):
        if number:
            frames = np.concatenate([tracks[i].frames for i in chain])
            worn[tracks[chain[0]].team, number].append(frames)
    for k, chain in enumerate(chains):
        if names[k]:
            continue
        team = tracks[chain[0]].team
        seen = {r[0] for r in pooled[k] if r[1] >= sure and not r[2]}
        seen = {n for n in seen if (team, n) in worn}
        if len(seen) != 1:
            continue
        number = seen.pop()
        mine = np.concatenate([tracks[i].frames for i in chain])
        together = max(
            np.isin(mine, other).sum() * 4 / fps for other in worn[team, number]
        )
        if together <= overlap:
            names[k] = number
    return [None if n in BLANK else n for n in names]


def fill_numbers(tracks, clips):
    """Each track's own number, the cut-joined chain's vote where it has none."""
    chains = chains_of(len(tracks), cut_joins(tracks, clips))
    numbers = [None] * len(tracks)
    for chain, name in zip(chains, name_chains(tracks, chains), strict=True):
        for i in chain:
            own = tracks[i].number
            numbers[i] = own if own and own not in BLANK else name
    return numbers


def share(tracks, numbers):
    """Share of track time with a number, a number counted once per moment."""
    total = sum(len(t.frames) for t in tracks)
    seen = set()
    for t, number in zip(tracks, numbers, strict=True):
        if number:
            seen.update((t.team, number, int(f)) for f in t.frames)
    return len(seen) / max(total, 1)


def two_places(tracks, numbers, fps=19.48):
    """``{(team, number): seconds}`` one number is on two tracks at once."""
    count = defaultdict(int)
    for t, number in zip(tracks, numbers, strict=True):
        if number:
            for f in t.frames:
                count[t.team, number, int(f)] += 1
    out = defaultdict(float)
    for (team, number, _), n in count.items():
        if n > 1:
            out[team, number] += 4 / fps
    return dict(out)


def measure(tracks, joins, clips, roster, roster_team):
    """Everything the experiment reports for one set of joins."""
    chains = chains_of(len(tracks), joins)
    names = name_chains(tracks, chains)
    number = [None] * len(tracks)
    for chain, name in zip(chains, names, strict=True):
        for i in chain:
            number[i] = name
    own = [None if t.number in BLANK else t.number for t in tracks]
    fill = [a or b for a, b in zip(own, number, strict=True)]
    # Do the two ends of a join, each voted on its own reads, agree?
    alone = [vote(t.reads, SUPPORT, LEAD) for t in tracks]
    both = [(alone[a], alone[b]) for a, b in joins if alone[a] and alone[b]]
    conflicts = []
    for chain, name in zip(chains, names, strict=True):
        total = weights([r for i in chain for r in tracks[i].reads])
        top = list(total.items())
        rivals = [(n, w) for n, w in top[1:] if n not in top[0][0]] if top else []
        members = sorted({alone[i] for i in chain if alone[i]})
        split = bool(rivals) and rivals[0][1] >= SUPPORT
        if len(chain) > 1 and (split or len(members) > 1):
            conflicts.append(
                {
                    "team": tracks[chain[0]].team,
                    "named": name,
                    "weights": {n: round(w, 1) for n, w in top[:4]},
                    "members_voted": members,
                    "rival_weight": round(rivals[0][1], 1) if rivals else 0.0,
                    "tracks": [tracks[i].key for i in chain],
                }
            )
    conflicts.sort(key=lambda c: -c["rival_weight"])
    seconds = defaultdict(float)
    for t, n in zip(tracks, number, strict=True):
        if n:
            seconds[t.team, n] += len(t.frames) * 4 / clips[t.seg][2]
    teams = {}
    for team in sorted({t.team for t in tracks}):
        mine = {n: round(s) for (side, n), s in seconds.items() if side == team}
        teams[team] = {
            "distinct_numbers": len(mine),
            "with_60s": sum(s >= 60 for s in mine.values()),
            "seconds": dict(sorted(mine.items(), key=lambda item: -item[1])),
        }
    off = {
        n: s
        for n, s in teams.get(roster_team, {}).get("seconds", {}).items()
        if roster and n not in roster
    }
    per_clip = {}
    for seg in sorted(clips):
        here = [i for i, t in enumerate(tracks) if t.seg == seg]
        part = [tracks[i] for i in here]
        per_clip[f"seg{seg:02d}"] = {
            "before": round(share(part, [own[i] for i in here]), 3),
            "after": round(share(part, [number[i] for i in here]), 3),
            "fill": round(share(part, [fill[i] for i in here]), 3),
        }
    twice = two_places(tracks, number)
    before_twice = two_places(tracks, own)
    return {
        "joins": len(joins),
        "chains_of_2_or_more": sum(len(c) > 1 for c in chains),
        "longest_chain_clips": max(
            (len({tracks[i].seg for i in c}) for c in chains), default=0
        ),
        "named_share": {
            "before": round(share(tracks, own), 3),
            "after": round(share(tracks, number), 3),
            "fill": round(share(tracks, fill), 3),  # own number kept, chain fills gaps
        },
        "join_ends_both_voted": len(both),
        "join_ends_disagree": sum(
            a != b and a not in b and b not in a for a, b in both
        ),
        "same_number_at_once": {
            "before_numbers": len(before_twice),
            "before_seconds": round(sum(before_twice.values()), 1),
            "after_numbers": len(twice),
            "after_seconds": round(sum(twice.values()), 1),
            "chains": sum(
                1
                for chain, n in zip(chains, names, strict=True)
                if len(chain) > 1 and n and (tracks[chain[0]].team, n) in twice
            ),
        },
        "conflicting_chains": len(conflicts),
        "top_conflicts": conflicts[:10],
        "off_roster": off,
        "teams": teams,
        "per_clip": per_clip,
    }


def load_clip(folder, seg, camera, segment, found=None):
    """``(tracks, stats)`` of one clip: kit teams only, people off the field cut out.

    ``found`` is ``(tracks, kit)`` to read instead of the clip's own tracks file.
    """
    tag = f"seg{seg:02d}"
    raw = json.loads((folder / f"{tag}-numbers.json").read_text(encoding="utf-8"))
    if found is None:
        data = json.loads((folder / f"{tag}-tracks.json").read_text(encoding="utf-8"))
        done = json.loads(
            (folder / "stats" / tag / "done.json").read_text(encoding="utf-8")
        )
        found = data["tracks"], done["kit"]
    entries, kit = found
    with np.load(folder / f"{tag}-crops.npz") as file:
        rows = file["rows"]
        size = tuple(json.loads(str(file["header"]))["size"])
    ratio = ExpectedHeight(rows[rows[:, 5] >= 0.5, 1:], size).ratio(rows[:, 1:])
    at = defaultdict(list)
    for i, frame in enumerate(rows[:, 0]):
        at[int(frame)].append(i)
    whole = {
        f: np.array(ids)[whole_players(rows[ids, 1:], ratio[ids])]
        for f, ids in at.items()
    }
    tracks, wanted, matched = [], 0, 0
    for t in entries:
        if not t["team"]:
            continue
        boxes = np.asarray(t["boxes"], float)
        feet = camera.image_to_world(
            np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
        )
        frames = np.asarray(t["frames"], int)
        keep = ~bystanding(
            t["frames"], feet, segment["fps"], camera.length_m, camera.width_m
        )
        if not keep.any():
            continue
        reads, read_rows, digits = [], [], []
        crops = np.full(len(frames), -1)
        for k, (frame, box, ok) in enumerate(zip(frames, boxes, keep, strict=True)):
            ids = at.get(int(frame))
            if not ok or not ids:
                continue
            wanted += 1
            away = np.abs(rows[ids, 1:5] - box).sum(1)
            i = ids[int(away.argmin())]
            if away.min() > 1.0:
                continue
            matched += 1
            crops[k] = i
            if str(i) in raw:
                digits.append(tuple(raw[str(i)]))
            read = clean(*raw[str(i)], raw=True) if str(i) in raw else None
            if read:
                crowded = any(
                    j != i and box_iou(rows[i, 1:5], rows[j, 1:5]) > 0
                    for j in whole[int(frame)]
                )
                reads.append((read[0], read[1], crowded, read[2]))
                read_rows.append(int(i))
        tracks.append(
            Track(
                seg,
                t["id"],
                kit[t["team"]],
                t["number"],
                frames[keep],
                feet[keep],
                reads,
                crops[keep],
                read_rows,
                digits,
            )
        )
    stats = {"folder": str(folder), "boxes_matched": round(matched / max(wanted, 1), 3)}
    return tracks, stats


def load_game(folders, camera, game):
    """``(tracks, clips, sources)`` of every clip that some folder has complete."""
    tracks, clips, sources = [], {}, {}
    for seg, segment in enumerate(game["segments"]):
        tag = f"seg{seg:02d}"
        names = (
            f"{tag}-tracks.json",
            f"{tag}-numbers.json",
            f"{tag}-crops.npz",
            f"stats/{tag}/done.json",
        )
        folder = next(
            (f for f in folders if all((f / n).exists() for n in names)), None
        )
        if folder is None:
            continue
        part, sources[tag] = load_clip(folder, seg, camera, segment)
        tracks += part
        first = segment["global_offset"]
        clips[seg] = (first, first + segment["frames"], segment["fps"])
    return tracks, clips, sources


def load_whole(path, folders, camera, game):
    """``(tracks, clips, sources)`` of tracks made over the game as one timeline.

    ``path`` is a whole-game tracks file; each clip's reads come from the first folder
    holding its crops and numbers. A track's ``seg`` is the clip it starts in.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    merged, clips, sources = {}, {}, {}
    for seg, segment in enumerate(game["segments"]):
        tag = f"seg{seg:02d}"
        first, end = segment["global_offset"], segment["global_offset"]
        end += segment["frames"]
        names = (f"{tag}-numbers.json", f"{tag}-crops.npz")
        folder = next(
            (f for f in folders if all((f / n).exists() for n in names)), None
        )
        entries = []
        for t in data["tracks"]:
            lo, hi = np.searchsorted(t["frames"], [first, end])
            if hi > lo:
                entries.append(
                    t | {"frames": t["frames"][lo:hi], "boxes": t["boxes"][lo:hi]}
                )
        if not entries:
            continue
        if folder is None:
            raise ValueError(f"no crops and numbers for {tag}")
        part, sources[tag] = load_clip(
            folder, seg, camera, segment, (entries, data["kit"])
        )
        clips[seg] = (first, end, segment["fps"])
        # Standing about is judged within a clip, as for tracks made clip by clip.
        for track in part:
            merged.setdefault(track.id, []).append(track)
    tracks = []
    for parts in merged.values():
        one = parts[0]
        one.frames = np.concatenate([p.frames for p in parts])
        one.feet = np.concatenate([p.feet for p in parts])
        one.crops = np.concatenate([p.crops for p in parts])
        for p in parts[1:]:
            one.reads += p.reads
            one.read_rows += p.read_rows
            one.raw += p.raw
        tracks.append(one)
    return tracks, clips, sources


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folders", type=Path, nargs="+", required=True)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--game-json", type=Path, required=True)
    parser.add_argument("--roster", type=Path, help="CSV with a number column")
    parser.add_argument("--roster-team", default="white")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    camera = FieldCamera.load(args.camera)
    game = json.loads(args.game_json.read_text(encoding="utf-8-sig"))
    roster = set()
    if args.roster:
        with open(args.roster, encoding="utf-8-sig") as file:
            roster = {
                r["number"] for r in csv.DictReader(file) if r["number"].isdigit()
            }
    tracks, clips, sources = load_game(args.folders, camera, game)
    cuts = cut_joins(tracks, clips)
    variants = {
        "no_joins": [],
        "cut_joins": cuts,
        "cut_and_sole_gap_joins": cuts + gap_joins(tracks, clips, sole=True),
        "cut_and_all_gap_joins": cuts + gap_joins(tracks, clips),
    }
    result = {
        "schema": "game_chains/1",
        "clips": sources,
        "missing": [
            f"seg{s:02d}" for s in range(len(game["segments"])) if s not in clips
        ],
        "cuts_without_a_break": sum(
            s + 1 in clips
            and clips[s + 1][0] - clips[s][1] <= Limits().edge_seconds * clips[s][2]
            for s in clips
        ),
        "tracks": len(tracks),
        "variants": {
            name: measure(tracks, joins, clips, roster, args.roster_team)
            for name, joins in variants.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("clips", len(clips), "missing", result["missing"], "tracks", len(tracks))
    for name, v in result["variants"].items():
        print(
            name,
            "joins",
            v["joins"],
            "share",
            v["named_share"],
            "ends",
            f"{v['join_ends_disagree']}/{v['join_ends_both_voted']} disagree",
            "twice",
            v["same_number_at_once"],
            "conflicts",
            v["conflicting_chains"],
            "off-roster",
            v["off_roster"],
            {t: (d["distinct_numbers"], d["with_60s"]) for t, d in v["teams"].items()},
        )


if __name__ == "__main__":
    main()
