"""Could Detector B look at two tiles while the ball is held, and be called back by signals? Counted from saved finds.

An ordinary PC has about 2.1 s for a look, everything included (``LIMIT_H`` hours for 90 minutes at every 8 frames). Following with
two tiles is cheap; a look at which a signal comes is dear, because the whole field is searched again. So the way stands or
falls with two numbers: at what share of the looks a signal comes, and in what share of the stretches in which the followed
thing is not the ball a signal comes within ``NOTICE_S``. The rule was committed before any row was counted (EXPERIMENTS.md,
"follow first").

The two tiles are the one that holds the last find and the one that holds the place it moves to. Their best saved find is
followed. At a look with a signal the best find of all tiles is taken in its place; that stands in for the search of the whole
field and is kinder than the real one. Signals:

- ``none``       no find of ``FLOOR`` or more in the two tiles. Always on, without it nothing lost is ever found.
- ``weak30``, ``weak50``  the find's score is under 0.3 or 0.5
- ``jump``       the ball cannot have come that far (``path_score.reachable``)
- ``still``      the followed thing has not moved ``STILL_PX`` for ``STILL_S``
- ``beside``     it lies outside the outline, but not above the far line
- ``above``      it lies above the far line, as every high ball on the far side does
- ``lonely``     no player within ``LONELY_M``
- ``same-spot``  it keeps its place in one player's box from one look for players to the next
- ``several``    another find in the tiles has half its score or more, ``APART_PX`` or more away
- ``size``       it is under ``SIZES[0]`` or over ``SIZES[1]`` times the size of a ball there
- ``leaving``    the three nearest players are ``LEAVE_M`` or more farther from it than at the look for players before

Players are looked for at every ``PLAYERS_EVERY``-th look, as the sum has it; the signals use the latest.
The first game chooses the signals, one at a time, always the one that notices most for its price; the others are counted once
with that choice. A stretch is noticed only by a signal at a later look than the one at which the wrong thing was taken.

Usage: run_follow_first.ps1. No video, no model.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from training.experiments.hare import run_version
from training.experiments.hare.clip_path import join
from training.experiments.hare.field_score import edge_px
from training.experiments.hare.path_score import (
    BALL_M,
    TRUTH_GAP_S,
    ball_diameter,
    degrees_off,
    known_places,
    reachable,
)
from training.experiments.hare.two_stage_finds import Grid, field_band_rect, strike

SCHEMA = "hare_follow_first/1"
EVERY, PLAYERS_EVERY, FLOOR = 8, 4, 0.1
STILL_PX, STILL_S, LONELY_M, APART_PX = 24.0, 4.0, 15.0, 40.0
SIZES, SAME_SPOT, LEAVE_M = (0.6, 1.7), 0.15, 3.0
SIGNALS = ("weak30", "weak50", "jump", "still", "beside", "above", "lonely", "same-spot", "several", "size", "leaving")  # fmt: skip
NOTICE_S, NOTICED, LIMIT_H = 2.0, 0.9, 8.0
# seconds on an i7-1270P: film and two decodings, two tiles, players at every 4th look, path; a look with a signal
BASE_S, SIGNAL_S, LOOKS = 1.70, 2.81, 13_500
RIGHT_DEG, WRONG_DEG = 5.0, 10.0


def hours(share: float) -> float:
    return LOOKS * (BASE_S + share * SIGNAL_S) / 3600


def metres(a, b, diameter) -> float:
    size = (diameter(a) + diameter(b)) / 2
    return float(np.hypot(a[0] - b[0], a[1] - b[1])) / size * BALL_M


def feet(boxes) -> list[tuple]:
    return [((b[0] + b[2]) / 2, b[3]) for b in boxes]


def place_in_box(xy, boxes):
    """Where in the nearest player's box it lies, or None if it lies in none (a fifth of a box beyond it counts)."""
    best = None
    for x1, y1, x2, y2 in (b[:4] for b in boxes):
        if x2 <= x1 or y2 <= y1:
            continue
        u, v = (xy[0] - x1) / (x2 - x1), (xy[1] - y1) / (y2 - y1)
        if -0.2 <= u <= 1.2 and -0.2 <= v <= 1.2:
            off = np.hypot(u - 0.5, v - 0.5)
            if best is None or off < best[0]:
                best = (off, (u, v))
    return None if best is None else best[1]


def above_far_line(polygon, xy) -> bool:
    """Outside, and above the outline at its column."""
    if edge_px(polygon, xy) >= 0:
        return False
    ys = polygon[:, 1]
    inside = polygon[:, 0].min() <= xy[0] <= polygon[:, 0].max()
    middle = (float(xy[0]), float((ys.min() + ys.max()) / 2))
    return bool(inside and xy[1] < middle[1])


def signs(find, last, dt, kept, history, seen, before, polygon, diameter) -> set:
    """What speaks against ``find`` being the ball at this look. ``seen`` and ``before``: players at the last two looks for them."""
    xy, out = find[:2], set()
    out |= {n for n, s in (("weak30", 0.3), ("weak50", 0.5)) if find[2] < s}
    if last is not None and not reachable(last, xy, dt, diameter):
        out.add("jump")
    if history and all(np.hypot(p[0] - xy[0], p[1] - xy[1]) <= STILL_PX for p in history):  # fmt: skip
        out.add("still")
    if edge_px(polygon, xy) < 0:
        out.add("above" if above_far_line(polygon, xy) else "beside")
    if any(f[2] >= max(FLOOR, find[2] / 2) and np.hypot(f[0] - xy[0], f[1] - xy[1]) >= APART_PX for f in kept):  # fmt: skip
        out.add("several")
    if not SIZES[0] <= find[3] / diameter(xy) <= SIZES[1]:
        out.add("size")
    if seen is not None:
        away = sorted(metres(xy, p, diameter) for p in feet(seen["boxes"]))
        if away and away[0] > LONELY_M:
            out.add("lonely")
        if before is not None and before["xy"] is not None and seen["xy"] is not None:
            was, now = (place_in_box(s["xy"], s["boxes"]) for s in (before, seen))
            if was and now and np.hypot(was[0] - now[0], was[1] - now[1]) <= SAME_SPOT:
                out.add("same-spot")
            then = sorted(metres(before["xy"], p, diameter) for p in feet(before["boxes"]))  # fmt: skip
            if len(away) >= 3 and len(then) >= 3 and np.mean(away[:3]) - np.mean(then[:3]) >= LEAVE_M:  # fmt: skip
                out.add("leaving")
    return out


def tiles_for(grid, last, before) -> set:
    """The tile that holds the last find, and the one that holds the place it moves to (or the next nearest)."""
    first = grid.holding(*last)
    ahead = last if before is None else (2 * last[0] - before[0], 2 * last[1] - before[1])  # fmt: skip
    second = grid.holding(*ahead) - first
    if not second:
        order = np.abs(grid.centres - ahead).max(axis=1).argsort()
        second = {next(int(i) for i in order if int(i) not in first)}
    return first | second


def follow(game: dict, on) -> dict:
    """Every look: the find that is followed, and the signals of ``on`` that came."""
    grid, fps, diameter = game["grid"], game["fps"], game["diameter"]
    polygon, keep = game["polygon"], round(STILL_S * game["fps"] / EVERY)
    places, came, all_signs = {}, {}, {}
    last = before = seen = older = None
    history: list = []
    for first, final in game["play"]:
        last = before = seen = older = None
        history = []
        since = 0
        for n, t in enumerate(k for k in game["looks"] if first <= k < final):
            rows = [f for f in game["finds"].get(t, []) if f[2] >= FLOOR]
            kept = strike(grid, rows, tiles_for(grid, last, before))[0] if last else []
            find = max(kept, key=lambda f: f[2], default=None)
            if n % PLAYERS_EVERY == 0:
                older, seen = seen, {"boxes": game["people"].get(t, []), "xy": find and find[:2]}  # fmt: skip
            if find is None:
                here = {"none"}
            else:
                full = len(history) >= keep
                here = signs(find, last, (since + 1) * EVERY / fps, kept, history if full else [], seen, older, polygon, diameter)  # fmt: skip
            all_signs[t] = here
            came[t] = here & (set(on) | {"none"})
            if came[t]:
                find = max(rows, key=lambda f: f[2], default=None)
            if find is None:
                since += 1  # the last place stays the one to look at
                continue
            places[t] = tuple(find[:2])
            before = last if since == 0 else None
            last, since = places[t], 0
            history = [*history, last][-keep:]
    return {"places": places, "came": came, "signs": all_signs}


def wrong_stretches(game: dict, places: dict) -> list[list[int]]:
    """Looks at which a thing far from the ball is followed, by the marks, run by run."""
    out: list[list[int]] = []
    path = np.full((game["n"], 2), np.nan)
    for t, xy in places.items():
        path[t] = xy
    off = degrees_off(path, game["ball"], game["size"], game["fps"])
    was = None
    for t in game["looks"]:
        if t not in off:
            continue
        state = "none" if off[t] is None else "right" if off[t] <= RIGHT_DEG else "wrong" if off[t] >= WRONG_DEG else "near"  # fmt: skip
        if state == "wrong":
            if was == "wrong" and t - out[-1][-1] <= TRUTH_GAP_S * game["fps"]:
                out[-1].append(t)
            else:
                out.append([t])
        was = state
        game["states"][state] += 1
    return out


def noticing(game: dict, places: dict, came: dict) -> dict:
    """In how many of the stretches in which ``places`` are far from the ball something of ``came`` comes in time."""
    looks = list(came)
    limit = NOTICE_S * game["fps"]
    noticed, alone, after = 0, 0, []
    stretches = wrong_stretches(game, places)
    for run in stretches:
        # a signal at the first look took the wrong thing; it did not notice it
        later = [t for t in looks if t > run[0] and came[t]]
        wait = (later[0] - run[0]) / game["fps"] if later else None
        ended = next((t for t in looks if run[-1] < t <= run[0] + limit and t in places and on_ball(game, places, t)), None)  # fmt: skip
        if wait is not None and wait <= NOTICE_S and (ended is None or later[0] <= ended):  # fmt: skip
            noticed += 1
            after.append(round(wait, 1))
        elif ended is not None:
            alone += 1  # it was over before anything could be noticed
        else:
            after.append(None if wait is None else round(wait, 1))
    asked = len(stretches) - alone
    return {
        "stretches on a wrong object": len(stretches),
        "over by themselves": alone,
        "noticed in time": noticed,
        "share noticed": round(noticed / asked, 3) if asked else None,
        "seconds to the signal": after,
    }


def count(game: dict, on) -> dict:
    game["states"] = Counter()
    got = follow(game, on)
    looks = list(got["came"])
    share = sum(bool(v) for v in got["came"].values()) / len(looks)
    found = noticing(game, got["places"], got["came"])
    judged = sum(game["states"].values())
    return {
        "signals": sorted(on),
        "looks": len(looks),
        "share of looks with a signal": round(share, 4),
        "hours for 90 minutes": round(hours(share), 2),
        "by signal": {s: round(sum(s in v for v in got["signs"].values()) / len(looks), 4) for s in ("none", *SIGNALS)},
        **found,
        "judged looks": judged,
        "states": {k: round(v / judged, 3) for k, v in sorted(game["states"].items())} if judged else {},
    }  # fmt: skip


def on_ball(game, places, t) -> bool:
    known = game["known"][t]
    if np.isnan(known[0]):
        return False
    here = np.array([places[t]], float)
    off = degrees_off(here, {0: tuple(known)}, game["size"], game["fps"])[0]
    return off is not None and off <= RIGHT_DEG


def choose(game: dict) -> list[dict]:
    """The curve: signals added one at a time, each the one that notices most more for its share of looks."""
    chosen: list[str] = []
    curve = [count(game, chosen)]
    left = list(SIGNALS)
    while left:
        now = curve[-1]
        tried = []
        for s in left:
            r = count(game, [*chosen, s])
            more = (r["share noticed"] or 0) - (now["share noticed"] or 0)
            price = max(r["share of looks with a signal"] - now["share of looks with a signal"], 0.001)  # fmt: skip
            tried.append((more / price, more, s, r))
        rate, more, s, r = max(tried, key=lambda v: (v[0], v[1], v[2]))
        run_version.progress(f"{game['name']}: {s} is added")
        if more <= 0:
            break
        chosen.append(s)
        left.remove(s)
        curve.append(r | {"added": s})
        if (r["share noticed"] or 0) >= NOTICED:
            break
    return curve


def verdict(results: dict) -> dict:
    dear = [g for g, r in results.items() if r["hours for 90 minutes"] > LIMIT_H]
    blind = [g for g, r in results.items() if (r["share noticed"] or 0) < NOTICED]
    return {"over 8 hours": dear, "noticed in fewer than nine of ten": blind, "lives": not dear and not blind}  # fmt: skip


def read_game(text: str, playing=False) -> dict:
    """``playing``: only the marks in play count, as in the table of a game; else all marks of the halves."""
    from training.experiments.hare.game_table import in_play, load, marks_in  # noqa: PLC0415,I001  # fmt: skip

    name, work, table, *rows = text.split("=")
    way = load(Path(work))
    play = [tuple(p) for p in json.loads(Path(table).read_bytes())["play"]]
    finds, people = join(rows)
    marks = marks_in(way, play)
    polygon = np.asarray(way["polygon"], np.float32)
    if playing:
        on, _ = in_play(marks, marks, way["samples"], way["polygon"], way["fps"])
        marks = {t: xy for t, xy in marks.items() if t in on}
    w, h = way["size"]
    n = len(way["path"])
    return {
        "name": name,
        "n": n,
        "fps": way["fps"],
        "size": (w, h),
        "play": play,
        "finds": finds,
        "people": people,
        "looks": [t for t in sorted(finds) if t % EVERY == 0],
        "ball": marks,
        "known": known_places(marks, n, way["fps"]),
        "polygon": polygon,
        "grid": Grid(field_band_rect(polygon, w, h)),
        "diameter": ball_diameter(polygon, (w, h)),
        "states": Counter(),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game", nargs="+", required=True, metavar="NAME=PATH_DIR=TABLE=ROWS=ROWS")  # fmt: skip
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    first = read_game(a.game[0])
    alone = {s: count(first, [s]) for s in SIGNALS}
    curve = choose(first)
    chosen = curve[-1]["signals"]
    results = {first["name"]: curve[-1]}
    del first
    for text in a.game[1:]:
        game = read_game(text)
        results[game["name"]] = count(game, chosen)
        run_version.progress(f"{game['name']} is counted")
    if a.require_clean:
        run_version.check_unchanged(version)
    doc = {"schema": SCHEMA, "version": version, "alone": alone, "curve": curve, "chosen": chosen, "games": results, "verdict": verdict(results)}  # fmt: skip
    a.out.write_text(json.dumps(doc, indent=1, allow_nan=False))
    for s, r in alone.items():
        print(json.dumps({"alone": s} | {k: r[k] for k in ("share of looks with a signal", "share noticed", "stretches on a wrong object", "over by themselves", "noticed in time")}))  # fmt: skip
    for r in curve:
        print(json.dumps({"added": r.get("added", "none")} | {k: r[k] for k in ("share of looks with a signal", "hours for 90 minutes", "share noticed", "stretches on a wrong object")}))  # fmt: skip
    for g, r in results.items():
        print(json.dumps({"game": g} | r))
    print(json.dumps(doc["verdict"]))


if __name__ == "__main__":
    main()
