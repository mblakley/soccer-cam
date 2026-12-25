"""Does the path without the charge for lying far from the players win on a game? The rule of 2026-12-25, as code.

Compared are two paths from the same finds, with the charge (``--base``) and without it (``--way``), from the table of
``game_table.py``. All of these must hold (EXPERIMENTS.md, "the charge far from the players on the release's path"):

1. more marks right in play, and not fewer over all marks; with ``--tie-passes`` (a proof game) not fewer in play is
   enough, and the lower end of the 95% interval must be at least -2 in 100 marks;
2. in play, near the camera not fewer right, far away at most 1 in 100 marks fewer;
3. in play, the ball in the picture at not fewer marks;
4. in play, the share of time on a wrong object not higher;
5. in play, not more stretches over 5 s with a lost ball, wrong or without a position;
6. not more passages of 10 s or more beside the field while the marks put the ball elsewhere;
7. passages of 10 s or more in which one path is beside the field while the other is on it: at most 3 more, and at most
   60 s more, than the other way round. Marks are not needed for this one.

A second verdict stands beside this one. Its point was added on 2026-12-25 after Lakefront 06.07 was seen and before
Fairport 05.30 was counted: at most 1 more stretch over 5 s without a position than with the charge, marks or not.

The game counts only if the charge is in force: twelve or more players on the field at 80% of the looks or more, and in
``--stretch`` (the corner with a spare ball) too. Below that both paths are the same and nothing is shown.

Usage: python -m training.experiments.hare.charge_rule --table TABLE.json --out-dirs DIR --base release --way release-off
       --players ROWS.json [ROWS.json] [--stretch FIRST:LAST] [--tie-passes] --out FILE --require-clean
"""

import argparse
import json
from pathlib import Path

import numpy as np

from training.experiments.hare import clip_path, run_version
from training.experiments.hare.field_score import edge_px
from training.experiments.hare.game_table import LONG_S, load
from training.experiments.hare.release_check import on_field_counts

SCHEMA = "hare_charge_rule/1"
FAR_FEWER, LOWER_END = 0.01, -0.02  # of the marks
MORE_PASSAGES, MORE_SECONDS = 3, 60.0
MORE_GAPS = 1
TWELVE, IN_FORCE = 12, 0.8


def beside_alone(way: dict, other: dict) -> list[dict]:
    """Passages of ``LONG_S`` or more in which ``way`` is beside the field while ``other`` is on it.

    Built like every passage beside the field. A look at which both are beside it, or ``way`` is on it, ends one; a
    look at which ``other`` has no position neither counts nor ends it."""
    fps = way["fps"]
    outline = np.asarray(way["polygon"], np.float32)
    inside = outline.mean(axis=0)
    path = {}
    for t in way["frames"]:
        x, y = map(float, way["path"][t])
        if not np.isfinite([x, y]).all():
            continue
        if edge_px(outline, (x, y)) < 0:
            there = other["path"][t]
            if not np.isfinite(there).all():
                continue
            if edge_px(outline, there) < 0:
                x, y = map(float, inside)
        path[str(t)] = [x, y, "chosen"]
    return [
        {"at_s": round(p[0][0] / fps, 1), "seconds": (p[-1][0] - p[0][0]) / fps}
        for p in clip_path.passages_outside(path, way["polygon"], fps)
        if p[-1][0] - p[0][0] >= LONG_S * fps
    ]


def only_the_charge_differs(base: dict, way: dict) -> bool:
    """The same recording and settings but for the charge. A receipt from before 2026-12-25 does not say how often
    players were looked for; it was at every look."""

    def rest(settings):
        return settings | {"crowd": 0, "players_every": settings["players_every"] or 1}

    same = rest(base["settings"]) == rest(way["settings"])
    return same and base["source"] == way["source"]


def in_force(people: dict, outline, size, stretch) -> dict:
    """At which share of the looks the charge can apply, over all and in ``stretch``."""
    counts = on_field_counts(people, outline, size)
    parts = {"all": list(counts.values())}
    if stretch:
        parts["stretch"] = [
            n for t, n in counts.items() if stretch[0] <= t < stretch[1]
        ]
    return {
        k: float(np.mean(np.asarray(v) >= TWELVE)) if v else 0.0
        for k, v in parts.items()
    }


def judge(base: dict, way: dict, gain: dict, alone: tuple, tie_passes: bool) -> dict:
    """Every point of the rule: whether it holds, with and without the charge."""
    a, b = base["play_only"], way["play_only"]
    out = {}

    def point(name, holds, before, after):
        out[name] = {"holds": bool(holds), "with": before, "without": after}

    right = a["marks"]["rough"], b["marks"]["rough"]
    more = right[1] >= right[0] if tie_passes else right[1] > right[0]
    point("right in play", more, *right)
    whole = base["marks"]["rough"], way["marks"]["rough"]
    point("right, all marks", whole[1] >= whole[0], *whole)
    if tie_passes:
        low = gain["play_only"]["interval"]
        least = LOWER_END * gain["play_only"]["marks"]
        out["lower end of the interval"] = {
            "holds": bool(low) and low[0] >= least,
            "interval": low,
            "least": least,
        }
    near = a["near"]["rough"], b["near"]["rough"]
    point("near, in play", near[1] >= near[0], *near)
    far = a["far"]["rough"], b["far"]["rough"]
    point("far, in play", far[0] - far[1] <= FAR_FEWER * a["far"]["marks"], *far)
    seen = a["marks"]["in_picture"], b["marks"]["in_picture"]
    point("in the picture, in play", seen[1] >= seen[0], *seen)
    wrong = a["time"]["wrong"], b["time"]["wrong"]
    point("time on a wrong object, in play", wrong[1] <= wrong[0], *wrong)
    long = a["losses"]["longer_than"]["5"], b["losses"]["longer_than"]["5"]
    point("lost for over 5 s, in play", long[1] <= long[0], *long)
    told = [
        sum(p["elsewhere"] for p in c["beside_the_field"]["passages"])
        for c in (base, way)
    ]
    point("beside the field, the ball elsewhere", told[1] <= told[0], *told)
    count = [len(p) for p in alone]
    seconds = [sum(p["seconds"] for p in part) for part in alone]
    holds = (
        count[1] - count[0] <= MORE_PASSAGES and seconds[1] - seconds[0] <= MORE_SECONDS
    )
    point("alone beside the field, passages and seconds", holds, 0, 0)
    out["alone beside the field, passages and seconds"] |= {
        "with": [count[0], round(seconds[0], 1)],
        "without": [count[1], round(seconds[1], 1)],
    }
    return out


def gaps(base: dict, way: dict) -> dict:
    """The point added later: stretches over 5 s without a position, in all of the play."""
    n = [c["without_a_position"]["longer_than"]["5"] for c in (base, way)]
    return {"holds": n[1] - n[0] <= MORE_GAPS, "with": n[0], "without": n[1]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table", type=Path, required=True)
    ap.add_argument("--out-dirs", type=Path, required=True)
    ap.add_argument("--base", default="release")
    ap.add_argument("--way", default="release-off")
    ap.add_argument("--players", type=Path, nargs="+", required=True)
    ap.add_argument("--stretch", help="first:last frame that needs the players too")
    ap.add_argument("--tie-passes", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    doc = json.loads(a.table.read_bytes())
    if (doc.get("against") or {}).get("base") != a.base:
        raise SystemExit(f"refused: the table does not compare with {a.base}")
    paths = {w: load(a.out_dirs / w) for w in (a.base, a.way)}
    base, way = paths[a.base], paths[a.way]
    if not only_the_charge_differs(base, way):
        raise SystemExit("refused: the two paths differ in more than the charge")
    people: dict = {}
    for f in a.players:
        people |= clip_path.read_rows(f)[1]
    stretch = tuple(map(int, a.stretch.split(":"))) if a.stretch else None
    force = in_force(people, base["polygon"], base["size"], stretch)
    counts = all(v >= IN_FORCE for v in force.values())
    alone = beside_alone(base, way), beside_alone(way, base)
    columns, gain = doc["columns"], doc["against"]["ways"][a.way]
    points = judge(columns[a.base], columns[a.way], gain, alone, a.tie_passes)
    wins = counts and all(p["holds"] for p in points.values())
    later = gaps(columns[a.base], columns[a.way])
    if a.require_clean:
        run_version.check_unchanged(version)
    out = {
        "schema": SCHEMA,
        "version": version,
        "wins": wins if counts else None,
        "looks_with_twelve": force,
        "points": points,
        "gaps_over_5_s": later,
        "wins_with_the_later_point": wins and later["holds"] if counts else None,
        "alone_beside_the_field": {a.base: alone[0], a.way: alone[1]},
        "gain": gain,
    }
    a.out.write_text(json.dumps(out, indent=1, allow_nan=False))
    print(f"twelve or more players: {force}")
    for name, p in points.items():
        print("holds" if p["holds"] else "FAILS", name, {**p, "holds": None})
    if not counts:
        print("the game does not count: too few players for the charge")
    else:
        print(f"{a.way} {'wins' if wins else 'does not win'} on this game")
        wins = wins and later["holds"]
        print(f"with the later point {later}: {'wins' if wins else 'does not win'}")


if __name__ == "__main__":
    main()
