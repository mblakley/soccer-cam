"""Assign shirt numbers over the whole game from every read, weak ones included.

A piece's evidence for a number is the summed confidence of its reads of it (digits that
folds and stripes imitate count for less), less its best rival. Numbers are handed out
strongest evidence first: one place at a time, no faster than a player runs, on the
roster where the team has one, and otherwise only a number some piece shows clearly.

Accuracy is checked by cutting strongly named pieces down to their weakest third of
reads, and an upper bound by pictures of unnamed pieces for a reviewer::

    python -m training.player_tracks.game_numbers --folders NEWEST OLDER \
        --camera camera.json --game-json game.json --roster roster.csv \
        --output out.json --readable readable/ --key readable-key.jsonl
"""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from training.player_tracks.camera import FieldCamera
from training.player_tracks.game_chains import (
    BLANK,
    LEAD,
    SUPPORT,
    fill_numbers,
    load_game,
    load_whole,
    share,
)
from training.player_tracks.game_gallery import Player, Rules, strip
from training.player_tracks.numbers import COMMON_MISREADS, clean, vote

CUTS = (0.3, 1.0, 2.4)  # least evidence, the last being today's vote threshold
QUESTION = "What shirt number is shown? Answer the number or 'cannot read'"


def usable(text):
    return text.isdigit() and len(text) <= 2 and text[0] != "0" and text not in BLANK


def evidence(raw):
    """``(number, lead over the best rival)`` of a piece's reads, or ``None``."""
    total = defaultdict(float)
    for text, confidence in raw:
        if usable(text):
            total[text] += confidence * COMMON_MISREADS.get(text, 1.0)
    if not total:
        return None
    number = max(total, key=total.get)
    # Half a number ("2" of "24") is no rival to the whole one.
    rival = max((s for n, s in total.items() if n not in number), default=0.0)
    return (number, total[number] - rival) if total[number] > rival else None


def strong(track):
    """The number today's vote gives this piece on its own reads."""
    got = vote([clean(*r) for r in track.raw], SUPPORT, LEAD)
    return None if got in BLANK else got


def solve(tracks, fps, roster, roster_team, floor=CUTS[0], held=None):
    """``{track index: (number, evidence)}``, strongest evidence first.

    ``held`` gives numbers already handed out, one or ``None`` per track: those tracks
    are left alone and their numbers are not given to anyone on the field with them.
    """
    known = {(t.team, strong(t)) for t in tracks} | {(roster_team, n) for n in roster}
    held = held or [None] * len(tracks)
    players = defaultdict(Player)
    for i, (t, number) in enumerate(zip(tracks, held, strict=True)):
        if number:
            players[t.team, number].add(i, t, [])
    wanted = []
    for i, t in enumerate(tracks):
        if held[i]:
            continue
        got = evidence(t.raw)
        if not got or got[1] < floor:
            continue
        if roster and t.team == roster_team:
            allowed = got[0] in roster
        else:
            allowed = (t.team, got[0]) in known
        if allowed:
            wanted.append((-got[1], i, got[0]))
    out = {}
    for lead, i, number in sorted(wanted):
        player = players[tracks[i].team, number]
        if player.fits(tracks[i], fps, Rules()):
            player.add(i, tracks[i], [])
            out[i] = (number, -lead)
    return out


def held_out(tracks, fps, roster, roster_team, seeds=range(5), hide=0.2):
    """Accuracy on strongly named pieces left with their weakest third of reads."""
    truth = {i: n for i, t in enumerate(tracks) if (n := strong(t))}
    tally = {cut: [0, 0, 0] for cut in CUTS}  # hidden, assigned, right
    for seed in seeds:
        rng = np.random.default_rng(seed)
        picked = rng.choice(sorted(truth), int(round(hide * len(truth))), replace=False)
        trial = list(tracks)
        for i in picked.tolist():
            reads = sorted(tracks[i].raw, key=lambda r: r[1])
            trial[i] = replace(tracks[i], raw=reads[: max(len(reads) // 3, 1)])
        got = solve(trial, fps, roster, roster_team)
        for cut, count in tally.items():
            mine = [i for i in picked.tolist() if i in got and got[i][1] >= cut]
            count[0] += len(picked)
            count[1] += len(mine)
            count[2] += sum(got[i][0] == truth[i] for i in mine)
    return {
        f"evidence>={cut}": {
            "hidden": n,
            "assigned": a,
            "right": right,
            "accuracy": round(right / a, 3) if a else None,
        }
        for cut, (n, a, right) in tally.items()
    }


def write_readable(tracks, names, solved, sources, clips, folder, key_path, seed):
    """Strips of unnamed pieces for a reviewer; our answers go in ``key_path``."""
    import cv2

    from training.player_tracks.appearance import load_crops

    pool = [
        i
        for i, t in enumerate(tracks)
        if not names[i]
        and len(t.frames) * 4 / clips[t.seg][2] >= Rules().min_seconds
        and (t.crops >= 0).any()
    ]
    rng = np.random.default_rng(seed)
    picked = rng.choice(pool, min(40, len(pool)), replace=False).tolist()
    folder.mkdir(parents=True, exist_ok=True)
    opened = {}
    items, keys = [], []
    for i in picked:
        t = tracks[i]
        if t.seg not in opened:
            path = Path(sources[f"seg{t.seg:02d}"]["folder"])
            path /= f"seg{t.seg:02d}-crops.npz"
            with np.load(path) as file:
                opened[t.seg] = (load_crops(path), file["rows"])
        crops, rows = opened[t.seg]
        ids = t.crops[t.crops >= 0]
        area = (rows[ids, 3] - rows[ids, 1]) * (rows[ids, 4] - rows[ids, 2])
        ids = sorted(ids[np.argsort(-area)[:6]].tolist())
        name = f"item{len(items) + 1:02d}"
        sizes = [(rows[c, 3] - rows[c, 1], rows[c, 4] - rows[c, 2]) for c in ids]
        cv2.imwrite(
            str(folder / f"{name}.jpg"),
            strip([crops[c] for c in ids], sizes, tall=448),
        )
        items.append({"id": name, "image": f"{name}.jpg", "question": QUESTION})
        number, lead = solved.get(i, (None, None))
        keys.append(
            {
                "id": name,
                "piece": t.key,
                "team": t.team,
                "number": number,
                "evidence": round(lead, 2) if lead is not None else None,
            }
        )
    for path, lines in ((folder / "items.jsonl", items), (key_path, keys)):
        path.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    return {
        "items": len(items),
        "of_pieces": len(pool),
        "with_our_number": sum(k["number"] is not None for k in keys),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folders", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--whole",
        type=Path,
        help="tracks made over the game as one timeline, in place of per-clip tracks",
    )
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--game-json", type=Path, required=True)
    parser.add_argument("--roster", type=Path, help="CSV with a number column")
    parser.add_argument("--roster-team", default="white")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--readable", type=Path, help="write reviewer strips here")
    parser.add_argument("--key", type=Path, help="answers, kept out of --readable")
    parser.add_argument("--seed", type=int, default=20260531)
    args = parser.parse_args(argv)
    if args.readable and not args.key:
        parser.error("--readable needs --key")
    camera = FieldCamera.load(args.camera)
    game = json.loads(args.game_json.read_text(encoding="utf-8-sig"))
    roster = set()
    if args.roster:
        with open(args.roster, encoding="utf-8-sig") as file:
            roster = {
                r["number"] for r in csv.DictReader(file) if r["number"].isdigit()
            }
    if args.whole:
        if args.readable:
            parser.error("--readable works on per-clip tracks")
        tracks, clips, sources = load_whole(args.whole, args.folders, camera, game)
    else:
        tracks, clips, sources = load_game(args.folders, camera, game)
    print("loaded", len(clips), "clips", len(tracks), "tracks", flush=True)
    fps = float(np.median([c[2] for c in clips.values()]))
    # One timeline has no clip cuts to chain across: today's names are its own.
    today = (
        [None if t.number in BLANK else t.number for t in tracks]
        if args.whole
        else fill_numbers(tracks, clips)
    )
    solved = solve(tracks, fps, roster, args.roster_team)
    shares, union = {}, {}
    filled = solve(tracks, fps, roster, args.roster_team, held=today)
    for cut in CUTS:
        names = [
            solved[i][0] if i in solved and solved[i][1] >= cut else None
            for i in range(len(tracks))
        ]
        key = f"evidence>={cut}"
        shares[key] = round(share(tracks, names), 3)
        # Today's names kept, the game-wide solve filling only what they leave.
        more = [
            a or (filled[i][0] if i in filled and filled[i][1] >= cut else None)
            for i, a in enumerate(today)
        ]
        union[key] = round(share(tracks, more), 3)
    result = {
        "schema": "game_numbers/1",
        "clips": sources,
        "named_share": {
            "today": round(share(tracks, today), 3),
            "solved": shares,
            "today_plus_solved": union,
        },
        "held_out": held_out(tracks, fps, roster, args.roster_team),
    }
    if args.readable:
        result["readable"] = write_readable(
            tracks, today, solved, sources, clips, args.readable, args.key, args.seed
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "clips"}))


if __name__ == "__main__":
    main()
