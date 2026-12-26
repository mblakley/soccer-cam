"""How much of what the Hare finds, and how many balls, lie how far beyond the outline: what a narrower search would throw away of each.

Counted by distance beyond the outline (``BANDS``), from saved finds of the whole field, best ``TOP`` of a look as the path chooser gets them:

- finds of ``FLOOR`` or more a look, over all looks of the two halves;
- the same at the looks beside a mark in play, those farther than ``SEEN_PX`` from the ball only (wrong finds), and how often the best find
  of such a look is wrong and lies there;
- the marks in play whose ball lies there, and at how many of them the Hare lists a find within ``SEEN_PX``.

With --right the marks in play whose ball lies beyond each limit (``LIMITS``), and how many of them every way of a finished table has right.

No video is decoded, no model runs and no path is chosen.

Usage: python -m training.experiments.hare.beyond_outline --game NAME=SEGMENTS=OUTLINE.json=MARKS.csv=FINDS.json,FINDS.json [...] --out FILE
       python -m training.experiments.hare.beyond_outline --right ROWS_DIR [...]
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

BANDS = (0.0, 25.0, 50.0, 100.0, 200.0)
NAMES = ("inside", "0 to 25 px", "25 to 50 px", "50 to 100 px", "100 to 200 px", "over 200 px")  # fmt: skip
FLOOR, SEEN_PX, TOP = 0.3, 60.0, 12
LIMITS = (50.0, 100.0, 150.0, 200.0)


def band(outline, xy) -> int:
    from training.experiments.hare.field_score import edge_px  # noqa: PLC0415

    return int(np.searchsorted(BANDS, -edge_px(outline, xy)))


def count(finds: dict, marks: list[dict], polygon, play, every: int = 8) -> dict:
    """The table of one game. ``marks``: rows of ``marks.csv`` in play."""
    outline = np.asarray(polygon, np.float32)
    looks = [t for t in sorted(finds) if t % every == 0 and any(p <= t < q for p, q in play)]  # fmt: skip
    top = {t: sorted(finds[t], key=lambda f: -f[2])[:TOP] for t in looks}
    out = {k: [0] * len(NAMES) for k in ("finds", "wrong finds", "best find wrong", "marks", "marks listed")}  # fmt: skip
    for rows in top.values():
        for f in rows:
            if f[2] >= FLOOR:
                out["finds"][band(outline, f)] += 1
    at, judged = np.array(looks), 0
    for m in marks:
        xy, t = (float(m["ball_x"]), float(m["ball_y"])), int(m["frame"])
        look = int(at[np.abs(at - t).argmin()])
        if abs(look - t) > every // 2:
            continue
        judged += 1
        here = band(outline, xy)
        off = [np.hypot(f[0] - xy[0], f[1] - xy[1]) > SEEN_PX for f in top[look]]
        out["marks"][here] += 1
        out["marks listed"][here] += not all(off)
        for f, wrong in zip(top[look], off, strict=True):
            out["wrong finds"][band(outline, f)] += wrong and f[2] >= FLOOR
        if off and off[0]:
            out["best find wrong"][band(outline, top[look][0])] += 1
    return {"looks": len(looks), "marks in play with a look": judged, "bands": dict(zip(NAMES, ({k: int(v[i]) for k, v in out.items()} for i in range(len(NAMES))), strict=True))}  # fmt: skip


def right_beyond(marks: list[dict], polygon) -> dict:
    """``{limit: {"marks": n, way: right}}`` for the marks in play of ``marks.csv`` whose ball lies farther beyond the outline."""
    from training.experiments.hare.field_score import edge_px  # noqa: PLC0415

    outline = np.asarray(polygon, np.float32)
    ways = [k.removesuffix("_state") for k in marks[0] if k.endswith("_state")]
    far = [-edge_px(outline, (float(m["ball_x"]), float(m["ball_y"]))) for m in marks]
    out = {}
    for limit in LIMITS:
        some = [m for m, d in zip(marks, far, strict=True) if d > limit]
        out[limit] = {"marks": len(some)} | {w: sum(m[f"{w}_state"] == "right" for m in some) for w in ways}  # fmt: skip
    return out


def report(name: str, d: dict) -> None:
    looks, marks = d["looks"], d["marks in play with a look"]
    print(f"\n{name}: {looks} looks of the halves, {marks} marks in play")
    print("| beyond the outline | finds of 0.3 or more a look | wrong ones a look, at the marks | the best find is wrong and lies there | marks | of them listed |\n|---|---|---|---|---|---|")  # fmt: skip
    for k, b in d["bands"].items():
        print(f"| {k} | {b['finds'] / looks:.2f} | {b['wrong finds'] / marks:.2f} | {b['best find wrong']} | {b['marks']} | {b['marks listed']} |")  # fmt: skip


def main(argv=None):
    from training.experiments.hare.two_stage_finds import join  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--game", nargs="+")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--right", type=Path, nargs="+", help="the rows folder of a finished table")  # fmt: skip
    a = ap.parse_args(argv)
    for folder in a.right or []:
        with (folder / "marks.csv").open(newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["in_play"] == "1"]
        polygon = json.loads((folder / "outline.json").read_bytes())["polygon"]
        print(f"\n{folder}: marks in play beyond a limit, and how many each way has right")  # fmt: skip
        for limit, c in right_beyond(rows, polygon).items():
            print(f"  beyond {limit:g} px: {c}")
    if a.right and not a.game:
        return
    if not a.game or not a.out:
        raise SystemExit("refused: give --game and --out, or --right")
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    doc = {}
    for text in a.game:
        name, segments, field, marks, finds = text.split("=")
        info = json.loads((Path(segments) / "game.json").read_bytes())
        offset = {s["seg"]: s["global_offset"] for s in info["segments"]}
        halves = [p for p in info["game_state"] if p["phase"].endswith("_half")]
        play = [tuple(offset[p[k][0]] + p[k][1] for k in ("start", "end")) for p in halves]  # fmt: skip
        with open(marks, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["in_play"] == "1"]
        polygon = json.loads(Path(field).read_bytes())["polygon"]
        doc[name] = count(join(finds.split(",")), rows, polygon, play)
        report(name, doc[name])
    a.out.write_text(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
