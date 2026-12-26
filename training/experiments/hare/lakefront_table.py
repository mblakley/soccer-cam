"""Recount a whole-game table from its rows. Written 2026-12-25, before the new Lakefront rows existed.

Reads the two row files the Hare session sends with a table:
  marks:     frame, at_s, ball_x, ball_y, side, and for each path <path>_state (right / near / wrong / none),
             <path>_in_picture (0 / 1). An optional column in_play (0 / 1) is used if it is there.
  stretches: path, start_s, seconds, cause, side (every stretch off the ball).

Prints, fixed before the new rows were seen:
  1. per path: marks right, near and far apart, in the picture, and the other states;
  2. per path: listed lost seconds by cause, with and without "out of play" (Mark's rule: stopped play counts
     from the restart only), near and far apart;
  3. for each pair named with --pairs A:B: marks B has right that A has not (gained), the reverse (lost), the
     net, and a 95% interval from 10,000 resamples of passages (marks at most 10 s apart are one passage,
     because neighbouring marks are not independent), seed 20261225; near and far apart.

Usage: python -m training.experiments.hare.lakefront_table MARKS.csv STRETCHES.csv --pairs hare:release hare:hare-off
       python -m training.experiments.hare.lakefront_table --selftest OLD_MARKS.csv OLD_STRETCHES.csv
"""

import argparse
import collections
import csv

import numpy as np

SEED, RESAMPLES, PASSAGE_S = 20261225, 10_000, 10.0
OLD = {
    "hare": (403, 50, 353, 438),
    "release": (529, 78, 451, 551),
    "b": (505, 69, 436, 526),
    "reference": (459, 75, 384, 514),
}


def paths_of(rows):
    return [k[: -len("_state")] for k in rows[0] if k.endswith("_state")]


def passages(rows):
    """Index of the passage each mark belongs to: a new one starts after a gap of more than PASSAGE_S."""
    order = sorted(range(len(rows)), key=lambda i: float(rows[i]["at_s"]))
    ids, current, last = [0] * len(rows), -1, None
    for i in order:
        t = float(rows[i]["at_s"])
        if last is None or t - last > PASSAGE_S:
            current += 1
        ids[i], last = current, t
    return np.array(ids)


def counts(rows, path):
    right = [r[path + "_state"] == "right" for r in rows]
    near = sum(x for x, r in zip(right, rows, strict=False) if r["side"] == "near")
    far = sum(x for x, r in zip(right, rows, strict=False) if r["side"] == "far")
    picture = sum(r.get(path + "_in_picture") == "1" for r in rows)
    return sum(right), near, far, picture


def pair(rows, a, b, ids, keep=lambda r: True):
    use = [i for i, r in enumerate(rows) if keep(r)]
    if not use:
        return None
    ra = np.array([rows[i][a + "_state"] == "right" for i in use])
    rb = np.array([rows[i][b + "_state"] == "right" for i in use])
    diff = rb.astype(int) - ra.astype(int)
    groups = collections.defaultdict(list)
    for k, i in enumerate(use):
        groups[ids[i]].append(k)
    sums = np.array([diff[g].sum() for g in groups.values()])
    sizes = np.array([len(g) for g in groups.values()])
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(sums), size=(RESAMPLES, len(sums)))
    # a draw has its own number of marks: its net share, given in marks of the game
    nets = len(use) * sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    lo, hi = np.percentile(nets, [2.5, 97.5])
    return {
        "marks": len(use),
        "passages": len(sums),
        "a_right": int(ra.sum()),
        "b_right": int(rb.sum()),
        "gained": int((diff > 0).sum()),
        "lost": int((diff < 0).sum()),
        "net": int(diff.sum()),
        "interval": (float(lo), float(hi)),
    }


def causes(stretches, path):
    out = collections.defaultdict(float)
    for r in stretches:
        if r["path"] == path:
            out[(r["cause"], r["side"])] += float(r["seconds"])
    return out


def report(marks, stretches, pairs):
    ids = passages(marks)
    sides = collections.Counter(r["side"] for r in marks)
    print(
        f"marks {len(marks)}, near {sides['near']}, far {sides['far']}, passages {len(set(ids))}"
    )
    has_play = "in_play" in marks[0]
    print("\n1. marks right (near / far), in the picture, other states")
    for p in paths_of(marks):
        total, near, far, picture = counts(marks, p)
        states = collections.Counter(r[p + "_state"] for r in marks)
        line = f"  {p:14s} {total:4d} of {len(marks)}  ({near} / {far})  picture {picture}  "
        line += ", ".join(f"{k} {v}" for k, v in sorted(states.items()) if k != "right")
        if has_play:
            play = [r for r in marks if r["in_play"] == "1"]
            line += f"  | in play: {counts(play, p)[0]} of {len(play)}"
            if "outside_brief" in marks[0]:
                # marks outside the outline only briefly (a ball in flight) count as play; shown without them too
                strict = [r for r in play if r["outside_brief"] != "1"]
                line += f"  | in play, without brief outside: {counts(strict, p)[0]} of {len(strict)}"
        print(line)
    if not has_play:
        print(
            "  (no in_play column: right marks in stopped play cannot be told apart here)"
        )
    print("\n2. listed lost seconds by cause; 'play only' leaves out 'out of play'")
    for p in sorted({r["path"] for r in stretches}):
        c = causes(stretches, p)
        total = sum(c.values())
        out = sum(v for (cause, _), v in c.items() if cause == "out of play")
        by = collections.defaultdict(float)
        for (cause, _), v in c.items():
            by[cause] += v
        print(
            f"  {p:14s} all {total:6.1f} s   play only {total - out:6.1f} s   "
            + ", ".join(
                f"{k} {v:.1f}" for k, v in sorted(by.items(), key=lambda kv: -kv[1])
            )
        )
        for side in ("near", "far"):
            part = {cause: v for (cause, s), v in c.items() if s == side}
            print(
                f"  {'':14s} {side}: "
                + ", ".join(
                    f"{k} {v:.1f}"
                    for k, v in sorted(part.items(), key=lambda kv: -kv[1])
                )
            )
    print(
        "\n3. pairs: marks the second path has right and the first has not (gained), and the reverse (lost)"
    )
    for spec in pairs:
        a, b = spec.split(":")
        for name, keep in (
            ("all", lambda r: True),
            ("near", lambda r: r["side"] == "near"),
            ("far", lambda r: r["side"] == "far"),
        ):
            res = pair(marks, a, b, ids, keep)
            if res is None:
                continue
            lo, hi = res["interval"]
            print(
                f"  {a} -> {b}, {name:4s}: {res['a_right']} -> {res['b_right']} of {res['marks']}  gained {res['gained']}, lost {res['lost']}, net {res['net']:+d}  interval {lo:+.0f} to {hi:+.0f}  ({res['passages']} passages)"
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("marks")
    ap.add_argument("stretches")
    ap.add_argument("--pairs", nargs="*", default=[])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    marks = list(csv.DictReader(open(args.marks)))
    stretches = list(csv.DictReader(open(args.stretches)))
    if args.selftest:
        for p, want in OLD.items():
            got = counts(marks, p)
            assert got == want, (p, got, want)
        res = pair(marks, "hare", "hare-off", passages(marks))
        assert (res["gained"], res["lost"]) == (39, 9), res
        same = pair(marks, "hare", "hare", passages(marks))
        assert same["net"] == 0 and same["interval"] == (0.0, 0.0)
        print("selftest ok")
        return
    report(marks, stretches, args.pairs)


if __name__ == "__main__":
    main()
