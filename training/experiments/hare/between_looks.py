"""A position at the frames between two looks, from one window of the hare or one tile of Detector B: does it bring the path to the ball?

The paths look at every 8th frame and fill in the frames between. Here the position a finished path has at a mark between two looks may be
replaced by a saved find of that very frame (rule: EXPERIMENTS.md, 2026-12-26, "a position at the frames between two looks"):

- ``+window``  the hare's surest find of ``SURE`` or more within ``WINDOW_PX`` sideways and up and down: one crop centred on the path;
- ``+tile``    Detector B's surest find of ``THERE`` or more within ``TILE_PX``: one tile centred on the path. Only where it has a saved look.

Without such a find the position stays; a missing one stays missing. At the looks nothing changes. No path is chosen and no camera planned,
so what is in the picture, gaps and the time on a wrong object are not judged here.

Usage: python -m training.experiments.hare.between_looks --rows WAY,WAY=ROWS_DIR [...] --hare GAME.json (field_score) --b rows.json [...]
           --out between.json [--require-clean]
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

EVERY, WIDTHS = 8, 3.0
WINDOW_PX, SURE, TILE_PX, THERE = 128.0, 0.3, 280.0, 0.2
GROUPS = ("at a look", "4 frames away", "other", "all marks")
FORMS = ("as it is", "+window", "+tile")
LOOKS = 90 * 60 * 20 / EVERY  # of 90 minutes, as in two_stage_finds


def group(t: int) -> str:
    return GROUPS[0] if t % EVERY == 0 else GROUPS[1] if t % 4 == 0 else GROUPS[2]


def snap(at, finds, reach: float, least: float):
    """The surest of ``finds`` of ``least`` or more within ``reach`` px of ``at`` both ways, else None."""
    near = [f for f in finds if f[2] >= least and max(abs(f[0] - at[0]), abs(f[1] - at[1])) <= reach]  # fmt: skip
    return tuple(max(near, key=lambda f: f[2])[:2]) if near else None


def moved(places: dict, form: str, hare: dict, b: dict) -> tuple[dict, set, set]:
    """The places after ``form``, the marks at which a find was taken, and those between looks that have no saved look."""
    out, taken, unseen = dict(places), set(), set()
    if form == FORMS[0]:
        return out, taken, unseen
    finds, reach, least = (hare, WINDOW_PX, SURE) if form == "+window" else (b, TILE_PX, THERE)  # fmt: skip
    for t, at in places.items():
        if t % EVERY == 0:
            continue
        if t not in finds:
            unseen.add(t)
        elif at is not None and (xy := snap(at, finds[t], reach, least)):
            out[t] = xy
            taken.add(t)
    return out, taken, unseen


def judge(places: dict, ball: dict, wide: dict, size) -> dict:
    """``{frame: (right, distance in ball widths)}``; the distance is nan without a position."""
    from training.experiments.hare.path_score import (  # noqa: PLC0415
        ROUGH_DEG,
        angle_distance,
        track_angles,
    )

    out = {}
    for t, at in places.items():
        if at is None:
            out[t] = (False, math.nan)
            continue
        here, there = track_angles(np.array([at, ball[t]], float), *size)
        off = float(angle_distance([here], [there], True)[0, 0])
        out[t] = (off <= ROUGH_DEG, math.dist(at, ball[t]) / wide[t])
    return out


def hours(form: str, hare_way: bool) -> float:
    """What ``form`` adds to 90 minutes, by the standing constants of two_stage_finds."""
    from training.experiments.hare.two_stage_finds import (  # noqa: PLC0415
        CROP_S,
        PASSED_S,
        TILE_S,
        USED_S,
    )

    if form == "+tile":
        return LOOKS * (TILE_S + USED_S - PASSED_S) / 3600
    # one crop at each of the 7 frames between looks; the hare already reads 3 of 8 frames in full, Detector B 1
    read = 5 if hare_way else 7
    return LOOKS * (7 * CROP_S + read * (USED_S - PASSED_S)) / 3600


def table(rows: list[dict], way: str, wide: dict, size, hare: dict, b: dict) -> dict:
    """One way in its three forms. ``rows``: the marks in play of ``marks.csv``, in time order."""
    from training.experiments.hare.lakefront_table import pair, passages  # noqa: PLC0415,I001  # fmt: skip

    ball = {int(r["frame"]): (float(r["ball_x"]), float(r["ball_y"])) for r in rows}
    places = {int(r["frame"]): (float(r[f"{way}_x"]), float(r[f"{way}_y"])) if r[f"{way}_x"] else None for r in rows}  # fmt: skip
    ids = passages(rows)
    before = judge(places, ball, wide, size)
    if other := [t for r in rows if before[t := int(r["frame"])][0] != (r[f"{way}_state"] == "right")]:  # fmt: skip
        raise SystemExit(f"refused: {way} is judged unlike the table at {other[:5]}")
    out = {}
    for form in FORMS:
        now, taken, unseen = moved(places, form, hare, b)
        after = judge(now, ball, wide, size)
        close = {t: d <= WIDTHS for t, (_, d) in after.items()}
        doc: dict = {"groups": {}}
        for g in GROUPS:
            some = [t for t in after if g in (group(t), GROUPS[-1])]
            far = [after[t][1] for t in some if not math.isnan(after[t][1])]
            doc["groups"][g] = {
                "marks": len(some),
                "within 3 widths": sum(close[t] for t in some),
                "right": sum(after[t][0] for t in some),
                "median distance, widths": round(float(np.median(far)), 2) if far else None,
                "a find taken": len(taken & set(some)),
                "no saved look": len(unseen & set(some)),
                "right became wrong": sum(before[t][0] and not after[t][0] for t in some),
                "wrong became right": sum(after[t][0] and not before[t][0] for t in some),
                "within 3 widths no longer": sum(before[t][1] <= WIDTHS and not close[t] for t in some),
                "within 3 widths now": sum(close[t] and not before[t][1] <= WIDTHS for t in some),
            }  # fmt: skip
        for name, was, now_is in (
            ("right", {t: v[0] for t, v in before.items()}, {t: v[0] for t, v in after.items()}),
            ("within 3 widths", {t: v[1] <= WIDTHS for t, v in before.items()}, close),
        ):  # fmt: skip
            both = [{"one_state": "right" if was[int(r["frame"])] else "", "two_state": "right" if now_is[int(r["frame"])] else ""} for r in rows]  # fmt: skip
            doc[f"against itself, {name}"] = pair(both, "one", "two", ids)
        doc["sides"] = {s: sum(after[int(r["frame"])][0] for r in rows if r["side"] == s) for s in ("near", "far")}  # fmt: skip
        doc["right at"] = {t: v[0] for t, v in after.items()}
        doc["hours more"] = round(hours(form, way.startswith("b-hare")), 2) if form != FORMS[0] else 0.0  # fmt: skip
        out[form] = doc
    return out


def rule(rows: list[dict], one: dict, two: dict) -> dict:
    """The closed rule: ``two`` against ``one`` (frame: right), in points."""
    from training.experiments.hare.lakefront_table import pair, passages  # noqa: PLC0415,I001  # fmt: skip

    both = [{"side": r["side"], "one_state": "right" if one[int(r["frame"])] else "", "two_state": "right" if two[int(r["frame"])] else ""} for r in rows]  # fmt: skip
    ids, out = passages(rows), {}
    for side in ("all", "near", "far"):
        p = pair(both, "one", "two", ids, lambda r, s=side: s in ("all", r["side"]))
        if p:
            out[side] = [round(100 * v / p["marks"], 1) for v in (p["net"], *p["interval"])]  # fmt: skip
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--rows", nargs="+", required=True, metavar="WAY,WAY=ROWS_DIR")
    ap.add_argument("--hare", type=Path, required=True)
    ap.add_argument("--b", type=Path, nargs="+", required=True)
    ap.add_argument("--against", default="b")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    from training.experiments.hare import run_version  # noqa: PLC0415
    from training.experiments.hare.scoreboard import widths_at  # noqa: PLC0415
    from training.experiments.hare.two_stage_finds import join  # noqa: PLC0415

    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    hare = {r["t"]: r["hare"] for r in json.loads(a.hare.read_bytes())["rows"]}
    b = join(a.b)
    ways, base, marks = {}, None, None
    for text in a.rows:
        names, folder = text.split("=", 1)
        with (Path(folder) / "marks.csv").open(newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["in_play"] == "1"]
        rows.sort(key=lambda r: float(r["at_s"]))
        outline = json.loads((Path(folder) / "outline.json").read_bytes())
        ball = [(r["frame"], r["ball_x"], r["ball_y"], r["side"]) for r in rows]
        if marks not in (None, ball):
            raise SystemExit(f"refused: {folder} has other marks")
        marks = ball
        if missing := [r["frame"] for r in rows if int(r["frame"]) not in hare]:
            raise SystemExit(f"refused: no finds of the hare at {len(missing)} marks")
        wide = widths_at([(float(x), float(y)) for _, x, y, _ in ball], outline["polygon"], outline["picture"])  # fmt: skip
        wide = dict(zip((int(t) for t, *_ in ball), wide.tolist(), strict=True))
        for way in names.split(","):
            ways[way] = table(rows, way, wide, outline["picture"], hare, b)
            if way == a.against:
                base = ways[way][FORMS[0]]["right at"]
    if base is None:
        raise SystemExit(f"refused: {a.against} is not among the ways")
    for way, forms in ways.items():
        for form, doc in forms.items():
            doc["rule"] = rule(rows, base, doc.pop("right at"))
            for g, c in doc["groups"].items():
                n = max(c["marks"], 1)
                print(f"| {way} {form} | {g} | {c['marks']} | {c['within 3 widths']} ({100 * c['within 3 widths'] / n:.0f}%) | {c['right']} ({100 * c['right'] / n:.0f}%) | {c['median distance, widths']} | "
                      f"{c['a find taken']} | {c['no saved look']} | {c['wrong became right']} / {c['right became wrong']} | {c['within 3 widths now']} / {c['within 3 widths no longer']} |")  # fmt: skip
            print(f"  {way} {form}: near {doc['sides']['near']}, far {doc['sides']['far']}; points against {a.against} (interval) {doc['rule']}; {doc['hours more']} h more; "
                  f"against itself right {doc['against itself, right']['net']} {doc['against itself, right']['interval']}, "
                  f"within 3 widths {doc['against itself, within 3 widths']['net']} {doc['against itself, within 3 widths']['interval']}")  # fmt: skip
    if a.require_clean:
        run_version.check_unchanged(version)
    a.out.write_text(json.dumps({"schema": "hare_between_looks/1", "version": version, "ways": ways}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
