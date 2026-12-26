"""Compare trained hares at every mark of the same games: is the ball the best find, among the finds, or not found?

Reads the scores of ``field_score`` (one folder a model) and, for "in play", the ``marks.csv`` of each game that
``game_table rows`` wrote. A mark that is not in that table counts under "all marks" only, and how many there are is
printed. Near the camera means y at or above ``--near-y``.

The rule (2026-12-25, fixed before any of these models was trained), on marks in play, all games together: the arm
with the largest share of near marks where the ball is the best find, provided its far share is at most ``--far-loss``
points below the first arm's (``plain``). No arm meets that, or none is ahead near: the first arm.

A tie (added 2026-12-26, after four of the five arms were scored and before the fifth was read; until then the program took the
earlier arm): arms that meet the far condition and lie within ``--near-band`` marks of the largest near count are tied. Of these the one
with the most far marks where the ball is the best find, then the one with the fewest seconds a look (``--look-s``).

``first in one window`` does not enter the rule: is the ball the best of the finds within ``WINDOW_PX`` of its mark, sideways and up and
down? It is the most a hare can reach that looks at one crop centred on the ball, and only roughly that, since the finds come from
the crops of a whole-field look.

Usage: python -m training.experiments.hare.arms_at_marks --scores plain=DIR sized10=DIR
       --marks GAME_ID=marks.csv ... --out table.json
"""

import argparse
import csv
import json
import math
from pathlib import Path

WINDOW_PX = 128.0  # half a crop
NEAR_BAND = 2  # near marks; one or two decide nothing


def named(text: str) -> tuple[str, Path]:
    name, _, path = text.partition("=")
    if not name or not path:
        raise argparse.ArgumentTypeError(f"wants NAME=PATH, got {text}")
    return name, Path(path)


def read_play(path: Path) -> dict[int, bool]:
    with path.open(newline="", encoding="utf-8") as f:
        return {int(r["frame"]): r["in_play"] == "1" for r in csv.DictReader(f)}


def judged(finds, xy, tolerance: float) -> str:
    hit = [math.dist(f[:2], xy) <= tolerance for f in finds]
    return "first" if hit and hit[0] else "among" if any(hit) else "none"


def count(marks: list[dict]) -> dict:
    out: dict = {"marks": len(marks)}
    for how in ("first", "among", "none"):
        out[how] = sum(m["how"] == how for m in marks)
    out["first in one window"] = sum(m["window"] == "first" for m in marks)
    return out


def read_arm(folder: Path, play: dict, near_y: float, tolerance: float) -> list[dict]:
    total = json.loads((folder / "total.json").read_bytes())
    if set(total["games"]) != play.keys():
        raise SystemExit(f"refused: {folder} scored other games than the marks given")
    out = []
    for game in total["games"]:
        for r in json.loads((folder / f"{game}.json").read_bytes())["rows"]:
            (x, y), finds = r["xy"], r["hare"]
            near = [f for f in finds if max(abs(f[0] - x), abs(f[1] - y)) <= WINDOW_PX]
            out.append(
                {
                    "game": game,
                    "t": r["t"],
                    "side": "near" if r["xy"][1] >= near_y else "far",
                    "in_play": play[game].get(r["t"]),
                    "how": judged(finds, (x, y), tolerance),
                    "window": judged(near, (x, y), tolerance),
                }
            )
    return out


def table(arms: dict[str, list[dict]]) -> dict:
    first = next(iter(arms.values()))
    same = {(m["game"], m["t"]) for m in first}
    for name, marks in arms.items():
        if {(m["game"], m["t"]) for m in marks} != same or len(marks) != len(same):
            raise SystemExit(f"refused: {name} was scored at other marks")
    out: dict = {"not_in_the_marks_table": sum(m["in_play"] is None for m in first)}
    games = ["all games", *sorted({m["game"] for m in first})]
    out["arms"] = {
        name: {
            game: {
                f"{what}, {side}": count(
                    [
                        m
                        for m in marks
                        if m["side"] == side
                        and (what == "all marks" or m["in_play"])
                        and game in ("all games", m["game"])
                    ]
                )
                for what in ("in play", "all marks")
                for side in ("near", "far")
            }
            for game in games
        }
        for name, marks in arms.items()
    }
    return out


def choose(arms: dict[str, dict], far_loss: float, look_s=None, band=NEAR_BAND) -> str:  # fmt: skip
    """The arm the rule names; the first arm is the one to beat."""

    def share(name, side):
        c = arms[name]["all games"][f"in play, {side}"]
        if not c["marks"]:
            raise SystemExit(f"refused: no {side} mark in play")
        return 100 * c["first"] / c["marks"]

    names = list(arms)
    fit = [n for n in names if share(n, "far") >= share(names[0], "far") - far_loss - 1e-9]  # fmt: skip

    def first(name, side):
        return arms[name]["all games"][f"in play, {side}"]["first"]

    most = max(first(n, "near") for n in fit)
    tied = [n for n in fit if first(n, "near") >= most - band]
    far = max(first(n, "far") for n in tied)
    tied = [n for n in tied if first(n, "far") == far]
    if len(tied) > 1:
        if not look_s or any(n not in look_s for n in tied):
            raise SystemExit(f"refused: {', '.join(tied)} are tied near and far; --look-s must name their seconds a look")  # fmt: skip
        tied.sort(key=lambda n: look_s[n])
        if look_s[tied[0]] == look_s[tied[1]]:
            raise SystemExit(
                f"refused: {tied[0]} and {tied[1]} are tied near, far and in seconds a look"
            )
    return tied[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=named, nargs="+", required=True)
    ap.add_argument("--marks", type=named, nargs="+", required=True)
    ap.add_argument("--near-y", type=float, default=1000)
    ap.add_argument("--tolerance", type=float, default=30)
    ap.add_argument("--far-loss", type=float, default=2.0)
    ap.add_argument("--near-band", type=int, default=NEAR_BAND)
    ap.add_argument("--look-s", nargs="+", default=[], help="NAME=SECONDS a look over the whole field, for a tie near and far")  # fmt: skip
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    play = {game: read_play(path) for game, path in a.marks}
    arms = {n: read_arm(d, play, a.near_y, a.tolerance) for n, d in a.scores}
    doc = table(arms)
    doc["chosen"] = choose(doc["arms"], a.far_loss, {n: float(s) for n, _, s in (t.partition("=") for t in a.look_s)}, a.near_band)  # fmt: skip
    a.out.write_text(json.dumps(doc, indent=1))
    for name, games in doc["arms"].items():
        for game, parts in games.items():
            for part, c in parts.items():
                print(f"{name:20} {game:45} {part:16} {c['marks']:5} marks: first {c['first']}, among {c['among']}, none {c['none']}; first in one window {c['first in one window']}")  # fmt: skip
    print(f"{doc['not_in_the_marks_table']} marks are not in the marks table; chosen by the rule: {doc['chosen']}")  # fmt: skip


if __name__ == "__main__":
    main()
