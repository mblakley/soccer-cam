"""One rising map from the Hare's score to the score at which Detector B's finds are right as often, from saved finds and marks.

The rule is in EXPERIMENTS.md, 2026-12-26, "the Hare's scores read on Detector B's scale". The path chooser pays minus the logarithm of a
score and does not know which finder gave it. For each finder: all its finds at the looks at most half a step from a mark in play, the best
``TOP`` of a look. A find is right within ``WIDTHS`` ball widths of the ball's place at the look, never under ``LEAST_PX``; a look without a
known place stays out. Sorted by score they are cut into ``GROUPS`` groups with equally many right finds; neighbours that fall are joined.
The curve goes in straight lines from (0, 0) through (mean score, share of right finds) of the groups and stays level after the last.

    python -m training.experiments.hare.score_map points --game NAME --marks rows/marks.csv --field field_polygon.json --fps 19.709 \\
        --hare hare-h1.json hare-h2.json --b b-h1.json b-h2.json --out points-NAME.json
    python -m training.experiments.hare.score_map maps --points points-*.json --out maps.json

``points`` reads one game, ``maps`` makes for every game the map of the OTHER games, and one of all (for a game that is not among them), and
prints the curves with the right finds behind every point. ``two_stage_finds --score-map maps.json --score-map-game NAME`` reads one of them.
No video is decoded, no model runs and no path is chosen.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

TOP, WIDTHS, LEAST_PX, GROUPS = 12, 3.0, 30.0, 20
APART, BETWEEN = 0.1, (0.3, 0.9)  # the maps of the games lie apart: said in the result


def judged_finds(finds: dict, known, polygon, size, looks) -> list[list]:
    """``[[score, right]]`` of the best ``TOP`` finds at ``looks``."""
    from training.experiments.hare.scoreboard import widths_at  # noqa: PLC0415

    wide = widths_at([known[t] for t in looks], polygon, size)
    out = []
    for t, w in zip(looks, wide, strict=True):
        limit = max(LEAST_PX, WIDTHS * w) if np.isfinite(w) else LEAST_PX
        for f in sorted(finds.get(t, []), key=lambda f: -f[2])[:TOP]:
            near = np.hypot(f[0] - known[t][0], f[1] - known[t][1]) <= limit
            out.append([float(f[2]), int(near)])
    return out


def looks_at(marks: dict, known, looks, every: int) -> list[int]:
    """The looks at most half a step from a mark at which the ball's place is known."""
    at = np.array(sorted(marks))
    return [t for t in looks if t < len(known) and np.abs(at - t).min() <= every // 2 and np.isfinite(known[t][0])]  # fmt: skip


def curve(rows) -> list[dict]:
    """The points of one finder's curve, by rising score."""
    rows = sorted(rows, key=lambda r: -r[0])
    right = np.array([r[1] for r in rows])
    if right.sum() < GROUPS:
        raise SystemExit(f"refused: {right.sum()} right finds are too few for {GROUPS} groups")  # fmt: skip
    ends = np.searchsorted(np.cumsum(right), np.round(np.linspace(0, right.sum(), GROUPS + 1))[1:]) + 1  # fmt: skip
    ends[-1] = len(rows)
    groups = []
    for a, b in zip([0, *ends[:-1]], ends, strict=True):
        part = rows[a:b]
        groups.append([sum(r[0] for r in part), len(part), sum(r[1] for r in part)])
    joined: list[list] = []
    for g in groups[::-1]:
        joined.append(g)
        while len(joined) > 1 and joined[-1][2] / joined[-1][1] <= joined[-2][2] / joined[-2][1]:  # fmt: skip
            last = joined.pop()
            joined[-1] = [x + y for x, y in zip(joined[-1], last, strict=True)]
    return [{"score": s / n, "share": k / n, "right": int(k), "finds": int(n)} for s, n, k in joined]  # fmt: skip


def made_from(hare: list[dict], b: list[dict]) -> dict:
    """The map as straight lines: the Hare's score at every bend of either curve, and the Detector B score there."""
    hs, hp = ([0.0, *(p[k] for p in hare)] for k in ("score", "share"))
    bs, bp = ([0.0, *(p[k] for p in b)] for k in ("score", "share"))
    at = sorted({*hs, *(float(np.interp(p, hp, hs)) for p in bp if p <= hp[-1]), 1.0})
    to = [float(np.interp(np.interp(s, hs, hp), bp, bs)) for s in at]
    return {"from": at, "to": to}


def read(doc: dict, scores) -> np.ndarray:
    return np.interp(scores, doc["from"], doc["to"])


def through(finds: dict, doc: dict) -> dict:
    """``{frame: finds}`` with every score read through the map; the order of a look's finds does not change."""
    return {t: [[*f[:2], float(read(doc, f[2])), *f[3:]] for f in rows] for t, rows in finds.items()}  # fmt: skip


def maps(games: dict[str, dict]) -> dict:
    out = {}
    for name in [*games, "all"]:
        others = [g for g in games if g != name]
        rows = {k: [r for g in others for r in games[g][k]] for k in ("hare", "b")}
        curves = {k: curve(v) for k, v in rows.items()}
        out[name] = {"made_from": others, "hare": curves["hare"], "b": curves["b"]}
        out[name]["map"] = made_from(curves["hare"], curves["b"])
    return out


def points(a) -> None:
    from training.experiments.hare.path_score import known_places  # noqa: PLC0415
    from training.experiments.hare.two_stage_finds import join  # noqa: PLC0415

    with a.marks.open(newline="") as f:
        marks = {int(r["frame"]): (float(r["ball_x"]), float(r["ball_y"])) for r in csv.DictReader(f) if r["in_play"] == "1"}  # fmt: skip
    polygon = json.loads(a.field.read_bytes())["polygon"]
    finds = {"hare": join(a.hare), "b": join(a.b)}
    known = known_places(marks, max(marks) + a.every, a.fps)
    both = sorted(t for t in finds["hare"].keys() & finds["b"].keys() if t % a.every == 0)  # fmt: skip
    looks = looks_at(marks, known, both, a.every)
    doc = {"game": a.game, "marks_in_play": len(marks), "looks": len(looks)}
    for k, rows in finds.items():
        doc[k] = judged_finds(rows, known, polygon, a.size, looks)
    a.out.write_text(json.dumps(doc))
    print(f"{a.game}: {len(marks)} marks in play, {len(looks)} looks with a known place; right finds: the Hare {sum(r[1] for r in doc['hare'])} of {len(doc['hare'])}, Detector B {sum(r[1] for r in doc['b'])} of {len(doc['b'])}")  # fmt: skip


def report(out: dict) -> None:
    for name, d in out.items():
        print(f"\nfor {name}, made from {', '.join(d['made_from'])}")
        for k, who in (("hare", "the Hare"), ("b", "Detector B")):
            print(f"  {who}: score -> share right (right finds of all)")
            print("   " + "  ".join(f"{p['score']:.2f}->{p['share']:.2f} ({p['right']} of {p['finds']})" for p in d[k]))  # fmt: skip
    steps = np.arange(0.1, 1.01, 0.1)
    print("\nHare score      " + "  ".join(f"{s:.1f} " for s in steps))
    for name, d in out.items():
        print(f"{name:15s} " + "  ".join(f"{v:.2f}" for v in read(d["map"], steps)))
    fine = np.linspace(*BETWEEN, 61)
    each = np.array([read(d["map"], fine) for name, d in out.items() if name != "all"])
    gap = each.max(axis=0) - each.min(axis=0)
    print(f"\nthe maps of the games lie at most {gap.max():.2f} apart between {BETWEEN[0]} and {BETWEEN[1]}, at {fine[gap.argmax()]:.2f}: {'MORE than' if gap.max() > APART else 'not more than'} {APART}")  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("points")
    p.add_argument("--game", required=True)
    for name in ("--marks", "--field"):
        p.add_argument(name, type=Path, required=True)
    for name in ("--hare", "--b"):
        p.add_argument(name, type=Path, nargs="+", required=True)
    p.add_argument("--fps", type=float, required=True)
    p.add_argument("--every", type=int, default=8)
    p.add_argument("--size", type=int, nargs=2, default=(7680, 2160))
    m = sub.add_parser("maps")
    m.add_argument("--points", type=Path, nargs="+", required=True)
    for s in (p, m):
        s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    if a.step == "points":
        return points(a)
    games = {d["game"]: d for d in (json.loads(f.read_bytes()) for f in a.points)}
    if len(games) != len(a.points) or len(games) < 2:
        raise SystemExit("refused: a map needs two games or more, each once")
    out = maps(games)
    a.out.write_text(json.dumps(out, indent=1))
    return report(out)


if __name__ == "__main__":
    main()
