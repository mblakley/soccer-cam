"""Which way is the candidate? By the goal itself: within 3 ball widths of the ball, few losses, few hours. Fixed 2026-12-26 in
training/docs/EXPERIMENTS.md, before a count on the retrained Hare's finds was read; amended there after the first of two games.

A **loss**, in the tables "a stretch of 5 s or more away from the reference", is ``LOSS_LOOKS`` looks or more, one after the other, at which a way has no position or is over 60 px from the strong path
(``strong_path.apart``). Only looks of the halves at which the strong path has a place count; one without is passed over: it neither
counts nor ends the stretch. A look at which the way is with the strong path ends it, and so does half-time.

1. Out: ``TOO_LONG_H`` hours or more on either game, unrounded.
2. Qualifies: on each game within 3 widths at ``CLOSE`` of the marks in play or more, and at most ``LOSSES`` losses.
3. Of those: the fewest hours (the higher of a way's games); then the better share within 3 widths in its worse game.
4. If none qualifies: the fewest losses in its worse game; then the higher share there; then the fewer hours.
5. A way filled from the Hare's own path (``-fill``) is never named. If it would have been, it is "second, with filling".

Usage: python -m training.experiments.hare.name_way --game NAME WAYS ROUND GAME_JSON [--game ...] [--out FILE]

WAYS is the folder of ``count_ways``, ROUND the folder in it with the tables (WAYS itself if it was counted in one round).
"""

import argparse
import csv
import json
from pathlib import Path

from training.experiments.hare.strong_path import apart
from training.experiments.hare.two_stage_finds import FILL

LOSS_LOOKS = 13  # 5 s at every 8th frame
TOO_LONG_H, CLOSE, LOSSES = 8.0, 0.85, 4


def losses(places: dict, strong: dict, looks, play) -> list[list[int]]:
    """The losses of a path; each is the looks at which it is apart. ``play``: first frame and end of each half."""
    out = []
    for begin, end in play:
        run: list[int] = []
        here = [t for t in looks if begin <= t < end]
        for t, state in apart(places, strong, here).items():
            if state:
                run.append(t)
                continue
            out.append(run)
            run = []
        out.append(run)
    return [r for r in out if len(r) >= LOSS_LOOKS]


def name(ways: dict[str, dict[str, dict]]) -> dict:
    """``ways``: {way: {game: {"hours", "close" (a share), "losses" (how many)}}}. The named way, by which step, and what each fails."""
    fails: dict[str, list[str]] = {}
    for way, games in ways.items():
        fails[way] = [f"{g}: {r['hours']:.2f} h" for g, r in games.items() if r["hours"] >= TOO_LONG_H]  # fmt: skip
        fails[way] += [f"{g}: {100 * r['close']:.1f}% within 3 widths" for g, r in games.items() if r["close"] < CLOSE]  # fmt: skip
        fails[way] += [f"{g}: {r['losses']} losses" for g, r in games.items() if r["losses"] > LOSSES]  # fmt: skip

    def worse(way):
        rows = ways[way].values()
        return max(r["losses"] for r in rows), -min(r["close"] for r in rows), max(r["hours"] for r in rows)  # fmt: skip

    short = [w for w in ways if worse(w)[2] < TOO_LONG_H]
    good = [w for w in short if not fails[w]]
    order = sorted(good, key=lambda w: (worse(w)[2], worse(w)[1])) if good else sorted(short, key=worse)  # fmt: skip
    return {"named": order[0] if order else None, "step": 3 if good else 4, "order": order, "fails": fails}  # fmt: skip


def name_both(ways: dict[str, dict[str, dict]]) -> dict:
    """``name`` among the ways without filling, and the filled way that would have been named by the same rule, if one would."""
    got = name({w: g for w, g in ways.items() if not w.endswith(FILL)})
    everyone = name(ways)
    first = everyone["named"]
    second = first if first and first.endswith(FILL) else None
    return got | {"second, with filling": second, "fails with filling": everyone["fails"].get(second)}  # fmt: skip


def halves(game_json: Path) -> list[tuple[int, int]]:
    """First frame and end of each half, counted over the segments."""
    doc = json.loads(game_json.read_bytes())
    at = {s["seg"]: s["global_offset"] for s in doc["segments"]}
    play = [p for p in doc["game_state"] if p["phase"].endswith("_half")]
    return [(at[p["start"][0]] + p["start"][1], at[p["end"][0]] + p["end"][1]) for p in play]  # fmt: skip


def read(work: Path, part: Path, game_json: Path) -> dict[str, dict]:
    """{way: its row} of one game, from the finished tables of ``count_ways``."""
    import numpy as np  # noqa: PLC0415

    from training.experiments.hare.game_table import load  # noqa: PLC0415
    from training.experiments.hare.two_stage_finds import (  # noqa: PLC0415  # fmt: skip
        passes_of,
        strong_places,
        within_widths,
    )

    with (part / "tiles-all.csv").open(newline="") as f:
        shown = {r["way"]: float(r["hours_every_8"]) for r in csv.DictReader(f)}
    # the tables round the hours; the rule compares them as reckoned
    margin = json.loads((work / "setting.json").read_bytes())["hare_margin"]
    field = work / "out" / "b" / "field_polygon.json"
    rows = passes_of(work / "finds" / "tiles.csv", work / "out", list(shown), field, margin)  # fmt: skip
    hours = {r["way"]: r["hours_unrounded"] for r in rows}
    if other := [r["way"] for r in rows if r["hours_every_8"] != shown[r["way"]]]:
        raise SystemExit(f"refused: the table has other hours for {', '.join(other)}")
    with (part / "rows" / "marks.csv").open(newline="") as f:
        marks = [r for r in csv.DictReader(f) if r["in_play"] == "1"]
    within_widths(marks, json.loads((part / "rows" / "outline.json").read_bytes()))
    play = halves(game_json)
    asked = json.loads((work / "out" / "b" / "looks.json").read_bytes())["frames"]
    looks = sorted(map(int, asked))
    strong, out = None, {}
    step = min(np.diff(looks))
    for way, h in hours.items():
        path = load(work / "out" / way)
        if strong is None:
            strong = strong_places(work / "out" / "release", path["source"], looks)
        at = path["path"]
        places = {t: tuple(at[t]) for t in looks if not np.isnan(at[t][0])}
        runs = losses(places, strong, looks, play)
        longest = max(runs, key=len, default=[])
        close = sum(bool(r["close"][way]) for r in marks)
        nowhere = sum(t not in places for r in runs for t in r)
        far = sum(map(len, runs)) - nowhere
        out[way] = {
            "hours": h,
            "within 3 widths": close,
            "marks": len(marks),
            "close": close / len(marks),
            "losses": len(runs),
            "longest loss, looks": len(longest),
            "longest loss, seconds": round((longest[-1] - longest[0]) / path["fps"], 1) if longest else 0.0,
            "seconds in losses without a position": round(float(nowhere * step / path["fps"]), 1),
            "seconds in losses far off": round(float(far * step / path["fps"]), 1),
            "losses begin at second": [round(r[0] / path["fps"], 1) for r in runs],
        }  # fmt: skip
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--game", nargs=4, action="append", required=True, metavar=("NAME", "WAYS", "ROUND", "GAME_JSON"))  # fmt: skip
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    games = {g: read(*map(Path, rest)) for g, *rest in a.game}
    if len(games) != len(a.game):
        raise SystemExit("refused: a game is named twice")
    head = (
        "within 3 widths | stretches of 5 s or more away from the reference | "
        "seconds in them: without a position + over 60 px off | longest | hours"
    )
    print("| way | " + " | ".join(f"{g}: {head}" for g in games) + " |")
    print("|---" * (1 + 5 * len(games)) + "|")
    every = list(dict.fromkeys(w for rows in games.values() for w in rows))
    for w in every:
        cells = []
        for rows in games.values():
            r = rows.get(w)
            if not r:
                cells.append("- | - | - | - | -")
                continue
            without, far = r["seconds in losses without a position"], r["seconds in losses far off"]  # fmt: skip
            digits = 2 if 7.5 <= r["hours"] <= 8.5 else 1
            cells.append(
                f"{r['within 3 widths']} of {r['marks']} ({100 * r['close']:.1f}%) | {r['losses']} | "
                f"{without + far:.0f}: {without:.0f} + {far:.0f} | {r['longest loss, seconds']} s | {r['hours']:.{digits}f}"
            )
        print(f"| {w} | " + " | ".join(cells) + " |")
    if len(games) == 1:
        print("one game only: this names nothing")
        got = None
    else:
        both = [w for w in every if all(w in rows for rows in games.values())]
        got = name_both({w: {g: rows[w] for g, rows in games.items()} for w in both})
        fails = got["fails"].get(got["named"])
        print(f"named by step {got['step']}: {got['named']}; it fails: {fails or 'nothing'}")  # fmt: skip
        print("in the order of that step: " + ", ".join(got["order"]))
        if second := got["second, with filling"]:
            print(f"second, with filling: {second}; it fails: {got['fails with filling'] or 'nothing'}")  # fmt: skip
    if a.out:
        a.out.write_text(json.dumps({"games": games, "name": got}, indent=1))


if __name__ == "__main__":
    main()
