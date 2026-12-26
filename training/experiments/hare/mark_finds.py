"""At every mark: did the finder have the ball at all, how sure was it, and does the path hold it? The finder or the chooser?

For every mark the look nearest in time is taken (at most half a step away) and the finds of that look within ``NEAR_PX`` of the
ball's place. Rank 1 is the surest find of the look; the path chooser gets the best ``TOP``. Marks are split by where the ball is:

- ``on the field``     in play and inside the outline
- ``briefly outside``  in play and outside it: a high ball over the far line, or a ball just over a line
- ``stopped``          out of play

each also near and far. Passages are runs of marks at most five seconds apart. No video is decoded, no model runs, and nothing is
chosen: it reads ``marks.csv`` of ``game_table rows`` and the saved finds.

Writes ``marks.csv`` (one line a mark) and ``counts.json``, and prints the tables.

Usage: python -m training.experiments.hare.mark_finds --game NAME=MARKS.csv=FINDS.json,FINDS.json [...] --every 4 --ways release
       release-beside --of release-beside --out FOLDER
"""

import argparse
import csv
import json
import math
from pathlib import Path

NEAR_PX = 60.0
TOP = 12  # clip_path.TOP
GAP_S = 5.0
WHERE = ("on the field", "briefly outside", "stopped")
RANKS = ("surest", "2nd or 3rd", "4th to 12th", "beyond the 12th", "no find")


def read_finds(path) -> dict[int, list]:
    """``{frame: [[x, y, score]]}`` in source pixels, the surest first; the saved forms of ``clip_path.read_rows``."""
    d = json.loads(Path(path).read_bytes())
    if "balls" in d:
        w, h = d["width"], d["height"]
        rows = {t: [[b[0] * w, b[1] * h, b[2]] for b in found] for t, found in zip(d["frames"], d["balls"], strict=True)}  # fmt: skip
    elif "frames" in d:
        rows = {int(t): [f[:3] for f in found] for t, found in d["frames"].items()}
    else:
        raise SystemExit(f"refused: {path} is no file of saved finds")
    return {int(t): sorted(found, key=lambda f: -f[2]) for t, found in rows.items()}


def where(mark: dict) -> str:
    if mark["in_play"] != "1":
        return "stopped"
    return "briefly outside" if mark["outside_brief"] == "1" else "on the field"


def seen(mark: dict, finds: dict, every: int) -> dict | None:
    """What the finder had of the ball at the nearest look, or None if there was no look."""
    t, xy = int(mark["frame"]), (float(mark["ball_x"]), float(mark["ball_y"]))
    look = min(range(t - every // 2, t + every // 2 + 1), key=lambda s: (s not in finds, abs(s - t)))  # fmt: skip
    if look not in finds:
        return None
    found = finds[look]
    near = [i for i, f in enumerate(found) if math.dist(f[:2], xy) <= NEAR_PX]
    out = {"look": look, "finds": len(found), "rank": "", "score": "", "best_score": round(found[0][2], 3) if found else ""}  # fmt: skip
    if near:
        out |= {"rank": near[0] + 1, "score": round(found[near[0]][2], 3)}
    return out


def kind(rank) -> str:
    if rank == "":
        return "no find"
    n = int(rank)
    return RANKS[0 if n == 1 else 1 if n <= 3 else 2 if n <= TOP else 3]


def passages(rows: list[dict]) -> int:
    """Runs of these marks, a game each, with at most ``GAP_S`` between two."""
    n, last = 0, (None, 0.0)
    for r in sorted(rows, key=lambda r: (r["game"], float(r["at_s"]))):
        n += last[0] != r["game"] or float(r["at_s"]) - last[1] > GAP_S
        last = r["game"], float(r["at_s"])
    return n


def middle(values: list[float]):
    return sorted(values)[len(values) // 2] if values else None


def cells(rows: list[dict]):
    """Every split and the marks in it; with ``all`` for both sides."""
    for place in WHERE:
        for side in ("all", "near", "far"):
            yield place, side, [r for r in rows if r["where"] == place and side in ("all", r["side"])]  # fmt: skip


def counts(rows: list[dict], ways: list[str], of: str) -> dict:
    out = {}
    for place, side, some in cells(rows):
        part: dict = {"marks": len(some), "passages": passages(some)}
        part["right"] = {w: sum(r[f"{w}_state"] == "right" for r in some) for w in ways}
        for name, mine in (("right", True), ("not right", False)):
            here = [r for r in some if (r[f"{of}_state"] == "right") == mine]
            part[f"{of} {name}"] = {"marks": len(here), "passages": passages(here)}
            for k in RANKS:
                part[f"{of} {name}"][k] = sum(kind(r["rank"]) == k for r in here)
            part[f"{of} {name}"]["middle score of the ball"] = middle([float(r["score"]) for r in here if r["score"] != ""])  # fmt: skip
            part[f"{of} {name}"]["without a position"] = sum(r[f"{of}_state"] == "none" for r in here)  # fmt: skip
        out[f"{place}, {side}"] = part
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game", nargs="+", required=True, metavar="NAME=MARKS=FINDS,...")
    ap.add_argument("--every", type=int, required=True)
    ap.add_argument("--ways", nargs="+", required=True)
    ap.add_argument("--of", required=True, help="the path whose marks are split")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.of not in a.ways:
        raise SystemExit("refused: --of is one of --ways")
    rows = []
    for text in a.game:
        name, marks, files = text.split("=")
        finds: dict[int, list] = {}
        for f in files.split(","):
            more = read_finds(f)
            if finds.keys() & more.keys():
                raise SystemExit(f"refused: {f} covers frames another file has")
            finds |= more
        with Path(marks).open(newline="", encoding="utf-8") as f:
            for m in csv.DictReader(f):
                had = seen(m, finds, a.every)
                if had is None:
                    raise SystemExit(f"refused: {name} has no look at the mark in frame {m['frame']}")  # fmt: skip
                row = {"game": name, "where": where(m)}
                row |= {k: m[k] for k in ("frame", "at_s", "ball_x", "ball_y", "side")}
                rows.append(row | had | {f"{w}_state": m[f"{w}_state"] for w in a.ways})
    a.out.mkdir(parents=True)
    with (a.out / "marks.csv").open("w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, rows[0].keys())
        table.writeheader()
        table.writerows(rows)
    games = [text.split("=")[0] for text in a.game]
    doc = {"all games": counts(rows, a.ways, a.of)}
    doc |= {g: counts([r for r in rows if r["game"] == g], a.ways, a.of) for g in games}
    (a.out / "counts.json").write_text(json.dumps(doc, indent=1))
    for game, parts in doc.items():
        print(f"\n{game}: marks (passages), right on each path")
        for name, p in parts.items():
            print(f"  {name:24s} {p['marks']:4d} ({p['passages']:3d})  " + "  ".join(f"{w} {n}" for w, n in p["right"].items()))  # fmt: skip
        for state in ("right", "not right"):
            print(f" {a.of} {state}: the ball among the finds, by rank")
            for name, p in parts.items():
                q = p[f"{a.of} {state}"]
                print(f"  {name:24s} {q['marks']:4d} ({q['passages']:3d})  " + "  ".join(f"{k} {q[k]}" for k in (*RANKS, "middle score of the ball", "without a position")))  # fmt: skip


if __name__ == "__main__":
    main()
