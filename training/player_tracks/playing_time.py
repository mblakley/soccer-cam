"""Who was on the field, and when, from one game's named track pieces.

A shirt number is read on a player for about two thirds of the time they play, so the
time a number is seen is not the time its player was on. The gaps are either "on, not
read" or "substituted". :func:`solve` decides that for all numbers of a team together:

* a number that is seen is on, unless the sighting is short enough to be a misread;
* coming on or going off costs something, except over half-time;
* a team never has more than 10 field players on. Where 10 others are on, a number that
  is not seen is off; where places are open, not being seen says nothing.

The goalkeeper wears another kit, so the tracker does not count them with the team: they
are not covered here.

Commands::

    # the software's answer
    python -m training.player_tracks.playing_time estimate --tracks game-tracks.json \
        --camera camera.json --fps 19.995 --reads reads.json --team B \
        --roster roster.csv --play 1924:49903 --play 58884:107341 --output est.json
    # a check that does not use the software's names: shirts at random moments
    python -m training.player_tracks.playing_time moments (same inputs) --output views.json
    python -m training.player_tracks.playing_time sheets --views views.json \
        --game-json game.json --video-dir DIR --output SHEET_DIR
    python -m training.player_tracks.playing_time score --estimate est.json \
        --views views.json --readers a.json b.json --output score.json

The sheets show players: they stay on the machine that made them and are never committed.
"""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from training.player_tracks.view_names import (
    choose_views,
    mostly_off_field,
    name_from_reads,
    outside_by,
    players,
)

FIELD_PLAYERS = 10  # the goalkeeper wears another kit and is not tracked with the team
BIN_S = 5.0
RULES = {
    "seen": 3.5,  # evidence for "on" from 30 s of a named piece
    "unseen": 1.0,  # evidence for "off" from 30 s without one, when all places are taken
    "switch": 5.0,  # cost of coming on or going off during play
    "guest_minutes": 10.0,  # a number off the roster is a player from here on
}


def intervals(on, times, step):
    """``[start, end]`` seconds of the runs of True in ``on``; a break in ``times``
    (half-time) ends a run."""
    out = []
    for flag, t in zip(on, times, strict=True):
        if not flag:
            continue
        if out and t - out[-1][1] < step * 0.5:
            out[-1][1] = float(t + step)
        else:
            out.append([float(t), float(t + step)])
    return out


def best_path(gain, switch):
    """On/off per bin with the highest sum of ``gain`` over on-bins less switch costs.
    ``switch[b]`` is paid for a change between bin ``b - 1`` and ``b``."""
    n = len(gain)
    score = np.zeros(2)
    back = np.zeros((n, 2), int)
    for b in range(n):
        if b:
            stay, change = score, score[::-1] - switch[b]
            back[b] = np.where(stay >= change, [0, 1], [1, 0])
            score = np.maximum(stay, change)
        score = score + [0.0, gain[b]]
    on = np.zeros(n, bool)
    state = int(score[1] > score[0])
    for b in range(n - 1, -1, -1):
        on[b] = state
        state = back[b, state]
    return on


def solve(seen, breaks, step=BIN_S, places=FIELD_PLAYERS, rules=RULES, rounds=400):
    """On/off per number and bin.

    ``seen``: numbers by bins, the share of each bin a piece with that number is on the
    field. ``breaks``: bins that start a new half, where changing is free. A price per bin
    keeps the count at ``places``: it rises while more are on, and falls while places
    are open, at most until "not seen" costs nothing.
    """
    seen = np.asarray(seen, float)
    scale = step / 30.0
    gain = np.where(seen > 0, seen * rules["seen"], -rules["unseen"]) * scale
    switch = np.full(seen.shape[1], rules["switch"])
    switch[list(breaks)] = 0.0
    price = np.zeros(seen.shape[1])
    best, best_over = None, None
    for r in range(rounds):
        on = np.array([best_path(row - price, switch) for row in gain])
        over = on.sum(0) - places
        excess = int(np.maximum(over, 0).sum())
        if best is None or (excess, -on.sum()) < best_over:
            best, best_over = on, (excess, -on.sum())
        move = 0.5 * scale / (1 + r / 20)
        price = np.maximum(price + move * np.sign(over), -rules["unseen"] * scale)
    return best


def read_roster(path):
    with open(path, encoding="utf-8-sig") as file:
        numbers = (row["number"].strip() for row in csv.DictReader(file))
        return frozenset(n for n in numbers if n.isdigit())


def load(args):
    """Every player piece of the team as ``(track, ground points, number or None)``,
    and the numbers it plays with (roster plus guests seen for long enough)."""
    from training.player_tracks.camera import FieldCamera

    camera = FieldCamera.load(args.camera)
    tracks = json.loads(args.tracks.read_text(encoding="utf-8"))["tracks"]
    pieces = [
        (track, world)
        for track, world in players(tracks, camera, args.fps, args.step)
        if track["team"] == args.team
    ]
    reads = defaultdict(list)
    for row in json.loads(args.reads.read_text(encoding="utf-8")):
        if row.get("reader", "ours") == "ours" and row.get("cut", "base") == "base":
            reads[row["track"]].append((row["text"], row["conf"]))
    minutes = defaultdict(float)
    for track, _ in pieces:
        if track.get("number"):
            minutes[str(track["number"])] += (
                len(track["frames"]) * args.step / args.fps / 60
            )
    roster = read_roster(args.roster)
    guests = {n for n, m in minutes.items() if m >= RULES["guest_minutes"]} - roster
    worn = roster | guests
    out = []
    for track, world in pieces:
        tracked = str(track.get("number") or "")
        tracked = tracked if tracked in worn else None
        number = name_from_reads(reads[track["id"]], worn)
        if args.names == "tracks-first":
            number = tracked or number
        elif args.names == "reads-first":
            number = number or tracked
        out.append((track, world, number))
    return camera, tracks, out, sorted(worn, key=int), sorted(guests, key=int)


def play_bins(play, fps, step=BIN_S):
    """Start times in seconds of all bins in play, and the first bin of each half."""
    times, breaks = [], []
    for start, end in play:
        breaks.append(len(times))
        times.extend(np.arange(start / fps, end / fps, step))
    return np.array(times), breaks


def seen_bins(pieces, numbers, times, fps, step, bin_s=BIN_S):
    seen = np.zeros((len(numbers), len(times)))
    row = {n: i for i, n in enumerate(numbers)}
    for track, _, number in pieces:
        if number is None:
            continue
        at = np.searchsorted(times, np.asarray(track["frames"]) / fps, "right") - 1
        ok = (at >= 0) & (np.asarray(track["frames"]) / fps < times[at] + bin_s)
        seen[row[number]] += np.bincount(at[ok], minlength=len(times))
    return np.minimum(seen * step / fps / bin_s, 1.0)


def baselines(seen, breaks):
    """Simple answers to beat: only while seen, and first to last sighting per half."""
    span = np.zeros(seen.shape, bool)
    edges = [*breaks, seen.shape[1]]
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        for i, row in enumerate(seen[:, a:b]):
            hit = np.flatnonzero(row > 0)
            if len(hit):
                span[i, a + hit[0] : a + hit[-1] + 1] = True
    return {"seen": seen > 0, "span": span}


def estimate(args):
    _, _, pieces, numbers, guests = load(args)
    times, breaks = play_bins(args.play, args.fps)
    seen = seen_bins(pieces, numbers, times, args.fps, args.step)
    answers = {
        "solved": solve(seen, breaks, places=args.places),
        **baselines(seen, breaks),
    }
    out = {
        "schema": "playing_time/1",
        "team": args.team,
        "guests": guests,
        "play_s": [[a / args.fps, b / args.fps] for a, b in args.play],
        "rules": {**RULES, "names": args.names, "places": args.places},
        "methods": {
            name: {
                n: intervals(on[i], times, BIN_S)
                for i, n in enumerate(numbers)
                if on[i].any()
            }
            for name, on in answers.items()
        },
    }
    args.output.write_text(json.dumps(out), encoding="utf-8")
    on = answers["solved"].sum(0)
    print(f"numbers {len(numbers)}, guests {guests}")
    print(f"on at once: median {np.median(on):.0f}, most {on.max()}")
    for n, spans in out["methods"]["solved"].items():
        total = sum(b - a for a, b in spans) / 60
        text = ", ".join(f"{a / 60:.1f}-{b / 60:.1f}" for a, b in spans)
        print(f"#{n:>2} {total:5.1f} min  {text}")


def moment_times(play, fps, every_s=240.0, seed=20261230):
    """One random moment in every ``every_s`` of play."""
    rng = random.Random(seed)
    out = []
    for start, end in play:
        a, b = start / fps, end / fps
        n = max(1, round((b - a) / every_s))
        width = (b - a) / n
        out.extend(a + width * (i + rng.uniform(0.1, 0.9)) for i in range(n))
    return out


def moments(args):
    """Views of everybody of the team on the field at random moments. Numbers the
    software found are not written, so the reader of the sheets cannot see them."""
    from training.player_tracks.camera import FieldCamera

    camera = FieldCamera.load(args.camera)
    tracks = json.loads(args.tracks.read_text(encoding="utf-8"))["tracks"]
    worlds = {}
    out = []
    for m, t in enumerate(moment_times(args.play, args.fps)):
        frame = t * args.fps
        here = []
        for track in tracks:
            frames = np.asarray(track["frames"])
            if frames[0] > frame + args.fps or frames[-1] < frame - args.fps:
                continue
            near = int(np.argmin(np.abs(frames - frame)))
            if abs(frames[near] - frame) > args.fps:
                continue
            if track.get("team") not in (args.team, None):
                continue
            if track["id"] not in worlds:
                boxes = np.asarray(track["boxes"], float)
                feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
                worlds[track["id"]] = camera.image_to_world(feet)
            world = worlds[track["id"]]
            if outside_by(world[near : near + 1], camera.length_m, camera.width_m) > 2:
                continue
            if mostly_off_field(world, camera.length_m, camera.width_m):
                continue
            here.append((track, near, world))
        random.Random(m).shuffle(here)
        for row, (track, near, world) in enumerate(here):
            frames = np.asarray(track["frames"])
            boxes = np.asarray(track["boxes"], float)
            heights = boxes[:, 3] - boxes[:, 1]
            close = np.flatnonzero(np.abs(frames - frame) <= 45 * args.fps)
            views = [
                int(close[i])
                for i in choose_views(
                    frames[close],
                    np.where(heights[close] >= 60, 999, 0),
                    world[close],
                    camera.position[:2],
                    args.fps,
                )
            ] or [near]
            # The largest views, at least 1.5 s apart.
            picked = []
            for i in sorted(views, key=lambda i: -heights[i]):
                if all(abs(frames[i] - frames[j]) >= 1.5 * args.fps for j in picked):
                    picked.append(i)
                if len(picked) == 12:
                    break
            out.append(
                {
                    "moment": m,
                    "t": round(t, 1),
                    "row": row,
                    "track": track["id"],
                    "team": track.get("team"),
                    "field": world[near].round(1).tolist(),
                    "views": [
                        [int(frames[i]), *boxes[i].round(1).tolist()]
                        for i in sorted(picked, key=lambda i: frames[i])
                    ],
                }
            )
    args.output.write_text(json.dumps(out), encoding="utf-8")
    print(f"{len({r['moment'] for r in out})} moments, {len(out)} people")
    print(f"{len({v[0] for r in out for v in r['views']})} frames to read")


def sheets(args):
    """Draw one row of enlarged shirts per person, six people to a picture."""
    import cv2

    from training.player_tracks.frames import pictures

    game = json.loads(args.game_json.read_text(encoding="utf-8-sig"))
    if game.get("video_rotation", 0):
        raise SystemExit("rotated video is not handled here")
    rows = json.loads(args.views.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    wanted = defaultdict(list)
    for r, row in enumerate(rows):
        for v, view in enumerate(row["views"]):
            wanted[view[0]].append((r, v, view[1:]))
    width, height = 150, 180
    tiles = {}
    for seg in game["segments"]:
        start, length = seg["global_offset"], seg["frames"]
        mine = sorted(f for f in wanted if start <= f < start + length)
        if not mine:
            continue
        path = args.video_dir / (seg["seg"] + ".mp4")
        for local, picture in pictures(path, [f - start for f in mine]):
            image = picture.to_ndarray(format="bgr24")
            for r, v, (x0, y0, x1, y1) in wanted[start + local]:
                tall = y1 - y0  # shoulders to hips, a little wider than the box
                side = 0.42 * tall
                cx, top = (x0 + x1) / 2, y0 + 0.08 * tall
                a, b = max(0, int(cx - side / 2)), int(cx + side / 2)
                c, d = max(0, int(top)), int(top + side * height / width)
                crop = image[c:d, a:b]
                if crop.size:
                    tiles[r, v] = cv2.resize(
                        crop, (width, height), interpolation=cv2.INTER_CUBIC
                    )
        print(f"{seg['seg']}: {len(tiles)} shirts", flush=True)
    by_moment = defaultdict(list)
    for r, row in enumerate(rows):
        by_moment[row["moment"]].append((r, row))
    for m, people in sorted(by_moment.items()):
        for part in range(0, len(people), 6):
            block = people[part : part + 6]
            sheet = np.full((len(block) * (height + 8), 60 + 12 * width, 3), 40, "u1")
            for k, (r, row) in enumerate(block):
                y = k * (height + 8)
                cv2.putText(
                    sheet,
                    str(row["row"]),
                    (6, y + 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.1,
                    (255, 255, 255),
                    2,
                )
                for v in range(len(row["views"])):
                    if (r, v) in tiles:
                        x = 60 + v * width
                        sheet[y : y + height, x : x + width] = tiles[r, v]
            name = args.output / f"m{m:02d}-{part // 6}.jpg"
            cv2.imwrite(str(name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"{len(by_moment)} moments drawn", flush=True)


def agreed_numbers(views, first, second):
    """What both readers saw: ``{"t", "numbers", "disputed"}`` per moment.

    A number counts when both read it, each on its own, on the same field player of the
    team. Where they name different numbers, or only one names one, it is
    ``disputed`` and counts for nothing.
    """
    kinds = ("team", "mixed")
    answers = [
        {(r["moment"], r["row"]): r for r in reader} for reader in (first, second)
    ]
    out = {}
    for row in views:
        here = out.setdefault(
            row["moment"], {"t": row["t"], "numbers": set(), "disputed": set()}
        )
        a, b = (reader[row["moment"], row["row"]] for reader in answers)
        said = {str(r["number"]) for r in (a, b) if r["number"] and r["kind"] in kinds}
        both = a["number"] and str(a["number"]) == str(b["number"])
        if both and a["kind"] in kinds and b["kind"] in kinds:
            here["numbers"] |= said
        else:
            here["disputed"] |= said
    for here in out.values():
        here["disputed"] -= here["numbers"]
    return [
        {
            **here,
            "numbers": sorted(here["numbers"]),
            "disputed": sorted(here["disputed"]),
        }
        for _, here in sorted(out.items())
    ]


def score_moments(spans, answers, places=FIELD_PLAYERS):
    """Compare on/off with the numbers read at each moment.

    ``missed``: read on the field, but the software says off. ``surely_wrong_on``: the
    software has more others on than there are places left beside the numbers read, so at
    least this many of them were off.
    """
    read = right = wrong_on = said_on = 0
    misses = []
    for row in answers:
        on = {
            n for n, parts in spans.items() if any(a <= row["t"] < b for a, b in parts)
        }
        there = set(row["numbers"])
        read += len(there)
        right += len(there & on)
        said_on += len(on)
        wrong_on += max(0, len(on - there) - max(0, places - len(there)))
        misses += [{"minute": round(row["t"] / 60, 1), "number": n} for n in there - on]
    return {
        "read_on_field": read,
        "said_on_of_those": right,
        "share": round(right / read, 3) if read else None,
        "said_on": said_on,
        "surely_wrong_on": wrong_on,
        "missed": sorted(misses, key=lambda m: m["minute"]),
    }


def score(args):
    est = json.loads(args.estimate.read_text(encoding="utf-8"))
    views = json.loads(args.views.read_text(encoding="utf-8"))
    readers = [json.loads(p.read_text(encoding="utf-8")) for p in args.readers]
    answers = agreed_numbers(views, *readers)
    out = {
        "moments": answers,
        "methods": {m: score_moments(s, answers) for m, s in est["methods"].items()},
    }
    args.output.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for name, got in out["methods"].items():
        print(name, {k: v for k, v in got.items() if k != "missed"})
        if name == "solved":
            print("  missed:", got["missed"])


def frames_range(text):
    start, end = text.split(":")
    return int(start), int(end)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("estimate", "moments", "sheets", "score"):
        p = sub.add_parser(command)
        p.add_argument("--output", type=Path, required=True)
        if command in ("estimate", "moments"):
            p.add_argument("--fps", type=float, required=True)
            p.add_argument("--tracks", type=Path, required=True)
            p.add_argument("--camera", type=Path, required=True)
            p.add_argument("--team", choices=("A", "B"), required=True)
            p.add_argument("--play", type=frames_range, action="append", required=True)
            p.add_argument("--step", type=int, default=4)
    sub.choices["estimate"].add_argument("--reads", type=Path, required=True)
    sub.choices["estimate"].add_argument("--roster", type=Path, required=True)
    sub.choices["estimate"].add_argument(
        "--names",
        choices=("reads", "reads-first", "tracks-first"),
        default="tracks-first",
        help="a piece's number from the chosen-view reads only, those before the "
        "tracker's own number, or the other way round",
    )
    sub.choices["estimate"].add_argument("--places", type=int, default=FIELD_PLAYERS)
    sub.choices["sheets"].add_argument("--views", type=Path, required=True)
    sub.choices["sheets"].add_argument("--game-json", type=Path, required=True)
    sub.choices["sheets"].add_argument("--video-dir", type=Path, required=True)
    sub.choices["score"].add_argument("--estimate", type=Path, required=True)
    sub.choices["score"].add_argument("--views", type=Path, required=True)
    sub.choices["score"].add_argument(
        "--readers",
        type=Path,
        nargs=2,
        required=True,
        help="two blind readers' answers",
    )
    args = parser.parse_args()
    commands = {
        "estimate": estimate,
        "moments": moments,
        "sheets": sheets,
        "score": score,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
