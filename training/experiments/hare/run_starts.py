"""Does the place where a thing's run of finds began tell the match ball from other things, once both are outside the outline?

Written 2026-12-25, before any run was counted. A ball that went over a line comes from the field; a spare ball, a bag or a head beside
the field was there from the start. The path chooser asks today only where a find is, not where it came from.

Runs: from look to look the finds of the saved search (the best ``TOP`` a look) are linked one to one, the nearest to where the thing
would be if it went on as before first. A link may bridge ``GAP_S`` and is at most 1.5 m and so many metres a second long, by the ball's
size there. Linking is a guess, so everything is counted with a tight and a wide limit (``LIMITS``), and nothing is tuned.

Counted at every mark in play, at the nearest look: the find within 60 px of the ball's place is the ball, all others are other things.
For finds that are outside the outline at that look: did their run begin inside it, and was it ever inside? A long run is met at
several marks, so distinct runs are counted beside the finds. Only what lies before the look is used.

What was fixed before the count: the sign speaks for itself if, with both limits, the share of the ball's finds outside whose run began
inside is at least ``APART`` points above that of the other finds outside, over the three games together, and above it on each game with
ten or more such finds of the ball.

No video is decoded and no model runs. Writes ``finds.csv`` (one line a find at a mark) and ``counts.json``.

Usage: python -m training.experiments.hare.run_starts --game NAME=MARKS.csv=OUTLINE.json=FINDS.json,FINDS.json [...] --every 4 --out FOLDER
"""

import argparse
import csv
import json
from collections import deque
from pathlib import Path

import numpy as np

from training.experiments.hare import run_version
from training.experiments.hare.field_score import edge_px
from training.experiments.hare.mark_finds import NEAR_PX, TOP, middle, read_finds, where
from training.experiments.hare.path_score import BALL_M, ball_diameter

SCHEMA = "hare_run_starts/1"
GAP_S = 0.6
SLACK_M = 1.5
LIMITS = {"tight": 10.0, "wide": 30.0}  # metres a second
APART = 40.0  # points
SURE = 0.3  # finds of this score or more are also counted alone


class Run:
    __slots__ = ("began", "began_inside", "finds", "inside_at", "last", "name", "speed", "xy")  # fmt: skip

    def __init__(self, name: int, t: float, xy, inside: bool):
        self.name, self.began, self.began_inside = name, t, inside
        self.xy, self.last, self.speed, self.finds = xy, t, np.zeros(2), 1
        self.inside_at = t if inside else None

    def add(self, t: float, xy, inside: bool) -> None:
        self.speed = (xy - self.xy) / (t - self.last)
        self.xy, self.last, self.finds = xy, t, self.finds + 1
        if inside:
            self.inside_at = t


def link(finds: dict, wanted: set, fps: float, diameter, outline, limit: float) -> dict:
    """``{look: [the state of each find's run then]}`` for the looks in ``wanted``."""
    live: deque[Run] = deque()
    out, made = {}, 0
    for t in sorted(finds):
        s, found = t / fps, finds[t][:TOP]
        live = deque(r for r in live if s - r.last <= GAP_S + 1e-6)
        xy = np.array([f[:2] for f in found], float).reshape(-1, 2)
        size = [diameter(p) for p in xy]
        inside = [edge_px(outline, p) >= 0 for p in xy]
        pairs = []
        for i, r in enumerate(live):
            dt = s - r.last
            size_r = diameter(r.xy)
            for j, p in enumerate(xy):
                metre = (size_r + size[j]) / 2 / BALL_M  # px
                if np.hypot(*(p - r.xy)) <= (SLACK_M + limit * dt) * metre:
                    pairs.append((float(np.hypot(*(p - r.xy - r.speed * dt))) / metre, i, j))  # fmt: skip
        runs: list = [None] * len(xy)
        used = set()
        for _, i, j in sorted(pairs):
            if i in used or runs[j] is not None:
                continue
            used.add(i)
            runs[j] = live[i]
            live[i].add(s, xy[j], inside[j])
        for j, p in enumerate(xy):
            if runs[j] is None:
                runs[j] = Run(made, s, p, inside[j])
                live.append(runs[j])
                made += 1
        if t in wanted:
            out[t] = [
                {"run": r.name, "age_s": round(s - r.began, 2), "began_inside": int(r.began_inside), "ever_inside": int(r.inside_at is not None)}
                | {"outside": int(not inside[j]), "x": round(float(xy[j][0])), "y": round(float(xy[j][1])), "score": round(found[j][2], 3)}
                | {"inside_s_ago": "" if r.inside_at is None else round(s - r.inside_at, 2)}
                for j, r in enumerate(runs)
            ]  # fmt: skip
    return out


def nearest_look(t: int, finds: dict, every: int) -> int:
    look = min(range(t - every // 2, t + every // 2 + 1), key=lambda s: (s not in finds, abs(s - t)))  # fmt: skip
    if look not in finds:
        raise SystemExit(f"refused: no look at the mark in frame {t}")
    return look


def share(rows: list[dict]) -> dict:
    n = len(rows)
    doc = {"finds": n, "runs": len({(r["game"], r["run"]) for r in rows})}
    for k in ("began_inside", "ever_inside"):
        some = [r for r in rows if r[k]]
        doc[k] = len(some)
        doc[f"{k}, %"] = round(100 * len(some) / n, 1) if n else None
        doc[f"{k}, runs"] = len({(r["game"], r["run"]) for r in some})
    doc["middle age_s"] = middle([r["age_s"] for r in rows])
    return doc


def counts(rows: list[dict]) -> dict:
    out = {}
    outside = [r for r in rows if r["outside"]]
    out["the ball, outside"] = share([r for r in outside if r["ball"]])
    for side in ("near", "far"):
        out[f"the ball, outside, {side}"] = share([r for r in outside if r["ball"] and r["side"] == side])  # fmt: skip
    others = [r for r in outside if not r["ball"]]
    out["other things, outside"] = share(others)
    out[f"other things, outside, score {SURE} or more"] = share([r for r in others if r["score"] >= SURE])  # fmt: skip
    out["other things, outside, at marks briefly outside"] = share([r for r in others if r["where"] == "briefly outside"])  # fmt: skip
    out["the ball, inside"] = share([r for r in rows if r["ball"] and not r["outside"]])
    out["other things, inside"] = share([r for r in rows if not r["ball"] and not r["outside"]])  # fmt: skip
    return out


def speaks(by_limit: dict) -> dict:
    """The rule of the docstring."""
    out = {}
    for limit, doc in by_limit.items():
        ok = {}
        for game, c in doc.items():
            ball, other = c["the ball, outside"], c["other things, outside"]
            if not ball["finds"] or not other["finds"]:
                continue
            gap = ball["began_inside, %"] - other["began_inside, %"]
            if game == "all games":
                ok[game] = gap >= APART
            elif ball["finds"] >= 10:
                ok[game] = gap > 0
        out[limit] = ok
    return {"by_limit": out, "speaks_for": all(d.get("all games") and all(d.values()) for d in out.values())}  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game", nargs="+", required=True, metavar="NAME=MARKS=OUTLINE=FINDS,...")  # fmt: skip
    ap.add_argument("--every", type=int, required=True)
    ap.add_argument("--size", type=int, nargs=2, default=(7680, 2160))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    rows = []
    for text in a.game:
        name, marks_file, outline_file, files = text.split("=")
        finds: dict[int, list] = {}
        for f in files.split(","):
            more = read_finds(f)
            if finds.keys() & more.keys():
                raise SystemExit(f"refused: {f} covers frames another file has")
            finds |= more
        doc = json.loads(Path(outline_file).read_bytes())
        outline = np.asarray(doc["polygon"], np.float32)
        diameter = ball_diameter(doc["polygon"], tuple(a.size))
        with Path(marks_file).open(newline="", encoding="utf-8") as f:
            marks = [m for m in csv.DictReader(f) if m["in_play"] == "1"]
        look = {m["frame"]: nearest_look(int(m["frame"]), finds, a.every) for m in marks}  # fmt: skip
        for limit, speed in LIMITS.items():
            run_version.progress(f"{name}, {limit}")
            got = link(finds, set(look.values()), doc["fps"], diameter, outline, speed)
            for m in marks:
                here = got[look[m["frame"]]]
                xy = float(m["ball_x"]), float(m["ball_y"])
                away = [np.hypot(f["x"] - xy[0], f["y"] - xy[1]) for f in here]
                ball = int(np.argmin(away)) if away and min(away) <= NEAR_PX else -1
                for j, f in enumerate(here):
                    if j != ball and away[j] <= NEAR_PX:
                        continue  # beside the ball: which of the two it is, nobody said
                    rows.append({"limit": limit, "game": name, "frame": m["frame"], "side": m["side"], "where": where(m), "ball": int(j == ball)} | f)  # fmt: skip
    if a.require_clean:
        run_version.check_unchanged(version)
    a.out.mkdir(parents=True)
    with (a.out / "finds.csv").open("w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, rows[0].keys())
        table.writeheader()
        table.writerows(rows)
    by_limit = {}
    for limit in LIMITS:
        mine = [r for r in rows if r["limit"] == limit]
        by_limit[limit] = {"all games": counts(mine)}
        for text in a.game:
            g = text.split("=")[0]
            by_limit[limit][g] = counts([r for r in mine if r["game"] == g])
    result = {"schema": SCHEMA, "version": version, "counts": by_limit} | speaks(by_limit)  # fmt: skip
    (a.out / "counts.json").write_text(json.dumps(result, indent=1))
    for limit, doc in by_limit.items():
        for game, parts in doc.items():
            print(f"\n{limit}, {game}")
            for k, c in parts.items():
                print(f"  {k:50s} {c['finds']:5d} finds of {c['runs']:5d} runs: began inside {c['began_inside, %']}% ({c['began_inside, runs']} runs), "
                      f"ever inside {c['ever_inside, %']}%, middle age {c['middle age_s']} s")  # fmt: skip
    print(json.dumps({k: result[k] for k in ("by_limit", "speaks_for")}))


if __name__ == "__main__":
    main()
