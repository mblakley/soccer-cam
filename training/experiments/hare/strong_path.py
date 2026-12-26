"""How long is a path apart from the strong PC's path, and does a way come back to it? Fixed 2026-12-26, before any count was read.

The marks say where the ball is for a few minutes of three games. The strong PC's path has a place at nearly every moment: it is chosen
from Detector B's finds over the whole field at every 4th frame, with the charge beside the field (``release-beside``). It is a stand-in,
not the truth: at the marks in play it is within 3 ball widths of the ball at 87.4%. "Comes back" means back to that path, not to the ball.

At every look of the halves, stoppages included, that the strong path has a place for:
- **apart**: more than ``APART_PX`` from it (``far``), or without a position (``no position``). Looks without a strong place count nowhere
  and are told.
- **a stretch**: looks one after the other at which the way's first path is apart, ``SURE_S`` or more from the first to the last. A look that
  is not apart, one without a strong place and the end of a half end it.
- **found out**: the first look over the whole field that the way added after the stretch's first look comes ``EARLY_S`` or more before its
  end; one that comes later is **too late**: the first path was about to come back by itself (2026-12-26, before any count was read).
  **corrected**: found out, and the final path is not apart at any of its looks from that look on; **mended**: its looks that are not apart in the end, found out or not.
- **harm**: looks at which the first path was not apart and the final path is, anywhere in the game.

A way comes back to the strong path on a game if 9 of 10 stretches are found out, 8 of 10 corrected, and the harm is at most a tenth of what
is mended in the stretches; with fewer than ``ENOUGH`` stretches on that game they are too few to judge. This chooses nothing.

The program puts the games together, from the ``called.json`` of each (``two_stage_finds --called --strong``). The same words on the marks
(``two_stage_finds.found_out``) are read for all games together, and are too few to judge below ``ENOUGH`` stretches.

Usage: python -m training.experiments.hare.strong_path --called GAME=called.json [...] --out FILE
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

APART_PX = 60.0
SURE_S, EARLY_S = 2.0, 1.0
FOUND, CORRECTED, HARM = 0.9, 0.8, 0.1
ENOUGH = 20  # stretches: by the marks all games together, against the strong path on one game


def apart(places: dict, strong: dict, looks) -> dict[int, str]:
    """At the looks with a strong place: '' if the path is with it, else the kind of being apart."""
    out = {}
    for t in looks:
        if t in strong:
            p, q = places.get(t), strong[t]
            out[t] = "no position" if p is None else "far" if np.hypot(p[0] - q[0], p[1] - q[1]) > APART_PX else ""  # fmt: skip
    return out


def stretches(state: dict[int, str], looks, fps) -> list[list[int]]:
    """The runs of looks apart, of ``SURE_S`` or more."""
    step = min(np.diff(looks))
    runs: list[list[int]] = []
    last = None
    for t in looks:
        if state.get(t):
            if last is None or t - last != step:
                runs.append([])
            runs[-1].append(t)
            last = t
        else:
            last = None
    return [r for r in runs if r[-1] - r[0] >= SURE_S * fps]


def in_time(run: list[int], added, fps) -> int | None:
    """The first added look after the first look of the stretch ``run``; negative if it comes too late in it to find it out."""
    came = [t for t in added if run[0] < t <= run[-1]]
    if not came:
        return None
    return min(came) if run[-1] - min(came) >= round(EARLY_S * fps) else -1


def against(game: dict, strong: dict, final: dict, first=None, added=()) -> dict:
    """The counts of one way in looks; ``first`` and ``added``: its first path and the looks over the whole field it added."""
    looks = sorted(t for t in game["looks"] if any(p <= t < q for p, q in game["play"]))
    now = apart(final, strong, looks)
    kinds = Counter(now.values())
    out = {
        "seconds a look": round(float(min(np.diff(looks))) / game["fps"], 4),
        "looks of the halves": len(looks),
        "without a strong place": len(looks) - len(now),
        "far": kinds["far"],
        "no position": kinds["no position"],
    }
    if first is None:
        return out
    was = apart(first, strong, looks)
    long = stretches(was, looks, game["fps"])
    found = corrected = late = 0
    for run in long:
        came = in_time(run, added, game["fps"])
        late += came == -1
        if came is None or came == -1:
            continue
        found += 1
        corrected += not any(now[t] for t in run if t >= came)
    return out | {
        "stretches": len(long),
        "looks in them": sum(map(len, long)),
        "mended": sum(not now[t] for run in long for t in run),
        "found out": found,
        "too late": late,
        "corrected": corrected,
        "harm": sum(not was[t] and bool(now[t]) for t in now),
    }


def comes_back(r: dict) -> str:
    """The word for one game: do the three marks hold?"""
    if r["stretches"] < ENOUGH:
        return f"too few to judge ({r['stretches']})"
    good = (
        r["found out"] >= FOUND * r["stretches"]
        and r["corrected"] >= CORRECTED * r["stretches"]
        and r["harm"] <= HARM * r["mended"]
    )
    return "yes" if good else "no"


def on_marks(found: dict) -> str:
    """The word for one way by the marks, all games together."""
    n = found["stretches"]
    if n < ENOUGH:
        return f"too few to judge ({n})"
    good = found["found out"] >= FOUND * n and found["corrected"] >= CORRECTED * n
    return "passed" if good else "not passed"


def pool(games: dict[str, dict]) -> dict:
    """``{way: ...}`` over the ``ways`` of each game's called.json."""
    names = [set(ways) for ways in games.values()]
    if any(n != names[0] for n in names):
        raise SystemExit("refused: the games do not hold the same ways")
    out = {}
    for way in sorted(names[0]):
        rows = {g: ways[way] for g, ways in games.items()}
        if any("against the strong path" not in r for r in rows.values()):
            raise SystemExit(f"refused: {way} was not compared with the strong path")
        each = {g: r["against the strong path"] for g, r in rows.items()}
        if len({r["seconds a look"] for r in each.values()}) != 1:
            raise SystemExit("refused: the looks of the games are not the same time apart")  # fmt: skip
        step = next(iter(each.values()))["seconds a look"]
        both = {k: sum(r[k] for r in each.values()) for k in next(iter(each.values())) if k != "seconds a look"}  # fmt: skip
        table = {}
        for g, r in [*each.items(), ("together", both)]:
            table[g] = {
                "seconds of the halves": round(r["looks of the halves"] * step),
                "without a strong place": round(r["without a strong place"] * step),
                "seconds apart": round((r["far"] + r["no position"]) * step),
                "of them far": round(r["far"] * step),
                "of them without a position": round(r["no position"] * step),
            }
            if "stretches" in r:
                table[g] |= {
                    "stretches": r["stretches"],
                    "seconds in them": round(r["looks in them"] * step),
                    "mended": round(r["mended"] * step),
                    "found out": r["found out"],
                    "too late": r["too late"],
                    "corrected": r["corrected"],
                    "harm": round(r["harm"] * step),
                }
                if g != "together":
                    table[g]["comes back"] = comes_back(r)
        out[way] = {"against the strong path": table}
        told = {g: r.get("corrected", {}).get("found out") for g, r in rows.items()}
        if all(told.values()):
            found = {k: sum(f[name] for f in told.values()) for k, name in MARKS.items()}  # fmt: skip
            out[way]["by the marks"] = found | {"word": on_marks(found), "each": told}
    return out


# the counts of two_stage_finds.found_out
MARKS = {
    "stretches": f"stretches of {SURE_S:g} s or more",
    "looks": "looks in them",
    "right in the end": "of them right in the end",
    "found out": "found out",
    "too late": "too late",
    "corrected": "corrected for the rest",
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--called", nargs="+", required=True, metavar="GAME=FILE")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    files = dict(g.split("=", 1) for g in a.called)
    if len(files) != len(a.called):
        raise SystemExit("refused: a game is named twice")
    out = pool({g: json.loads(Path(f).read_bytes())["ways"] for g, f in files.items()})
    a.out.write_text(json.dumps(out, indent=1))
    print("Against the strong PC's path, a stand-in and not the truth: itself within 3 ball widths at 87.4% of the marks in play")  # fmt: skip
    for way, r in out.items():
        for g, row in r["against the strong path"].items():
            print(f"{way}, {g}: " + ", ".join(f"{k} {v}" for k, v in row.items()))
        if "by the marks" in r:
            print(f"{way}, by the marks, all games: {r['by the marks']}")


if __name__ == "__main__":
    main()
