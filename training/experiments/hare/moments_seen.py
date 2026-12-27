"""The times a way's camera is away from the ball, judged by places a person set.

``name_way --stretches`` lists the times at which the strong path's place, a stand-in for the ball, is out of a way's picture. A person was
shown one picture a second through these moments and set the ball. This reads those answers: whether each place lies in what the way's
camera shows at that very frame, and how many pictures in a row it does not. n in a row are at least n - 1 and less than n + 1 seconds.

    python -m training.experiments.hare.moments_seen --game NAME --list stretches-1.csv --answers labels.json \\
        --ways m/ways b b-hare1s-prev-keepc --ways m/aim b-hare1s-prev-keepc-line --tables name-all.json name-aim.json --out seen.json

``--ways``: a work folder of ``count_ways`` and ways in it. ``--tables``: the ``--out`` files of ``name_way`` that hold these ways' times by
the stand-in. A picture without an answer is not "no ball". The pictures were chosen where one of four ways was thought to be lost: no share
of them is a share of the game, and a loss elsewhere is not seen. Nothing here is a label of a game or names a way."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

SECOND, STEP_S = 1.0, 1.5  # a picture a second; a longer step ends a run
CONFIRMED, TOO_LONG, NEARLY = 6, 10, 5  # pictures in a row: 5 s, 8 s, and 4 to 6 s
SLIP_PX = 100.0  # no ball is as large: a slip of the hand, taken as not answered
WITH_PLACE, UNSEEN, STOPPED = ("ball", "obscured"), "not_visible", "out_of_play"
KINDS = "both references agree", "disputed"
SAID = "confirmed", "4 to 6 s", "refuted or shorter", "not yet answered"
WIDTHS = {"within 1": 1.0, "1 to 3": 3.0, "3 to 10": 10.0, "over 10": math.inf}
NEITHER = "no position", "no ball size there"


def answers(labels: list[dict]) -> tuple[dict, list[int]]:
    """{frame: place, or why there is none} and the frames of the slips."""
    out: dict = {}
    slips = []
    for r in labels:
        t = int(r["frame_idx"])
        if t in out or t in slips:
            raise SystemExit(f"refused: two answers for frame {t}")
        if r["action"] in WITH_PLACE:
            if r.get("d_px") and r["d_px"] > SLIP_PX:
                slips.append(t)
                continue
            out[t] = (float(r["x"]), float(r["y"]))
        elif r["action"] in (UNSEEN, STOPPED):
            out[t] = r["action"]
        else:
            raise SystemExit(f"refused: the answer {r['action']!r} is not known")
    return out, slips


def moments(rows: list[dict], game: str) -> dict[int, tuple[int, int]]:
    """{number: (first, last frame)} of the moments of the list."""
    out: dict[int, tuple[int, int]] = {}
    for r in rows:
        if r["game"] == game:
            n, a, b = int(r["moment"]), int(r["first"]), int(r["last"])
            was = out.get(n, (a, b))
            out[n] = min(was[0], a), max(was[1], b)
    return out


def longest_run(inside: dict, given: dict, fps: float) -> list[int]:
    """The longest run of pictures out of the view. ``given``: the answers of one moment; ``inside``: {frame: in view} of those with a place."""
    best: list[int] = []
    run: list[int] = []
    last = None
    for t in sorted(given):
        if last is not None and t - last > STEP_S * fps or given[t] == STOPPED:
            run = []
        last = t
        if t in inside:
            run = [] if inside[t] else [*run, t]
            best = max(best, run, key=len)
    return best


def said(run: list[int], places: int) -> str:
    """What the answers of a moment say of a way: one of ``SAID``."""
    if len(run) >= CONFIRMED:
        return SAID[0]
    if places < CONFIRMED:
        return SAID[3]
    return SAID[1] if len(run) == NEARLY else SAID[2]


def judge(seen: dict[int, dict], given: dict[int, dict], times: list[dict] | None, spans: dict[int, tuple[int, int]], fps: float) -> dict:  # fmt: skip
    """One way. ``seen`` and ``given``: {moment: {frame: ...}}; ``times``: its times by the stand-in, or None if not told."""
    by = {}
    for n in spans:
        run = longest_run(seen[n], given[n], fps)
        by[n] = {"said": said(run, len(seen[n])), "in a row": len(run), "from": run[0] if run else None, "with a place": len(seen[n]),
                 "out of view": sum(not v for v in seen[n].values()), "not visible": sum(v == UNSEEN for v in given[n].values())}  # fmt: skip
    sure = [r["in a row"] for r in by.values() if r["said"] == SAID[0]]
    out: dict = {"moments": by, "confirmed": len(sure), "confirmed over 8 s": sum(n >= TOO_LONG for n in sure),
                 "longest, pictures in a row": max((r["in a row"] for r in by.values()), default=0)}  # fmt: skip
    if times is not None:
        labels = {k: dict.fromkeys(SAID, 0) for k in KINDS}
        met = []
        for r in times:
            here = [
                n for n, (a, b) in spans.items() if r["first"] <= b and r["last"] >= a
            ]
            if here:
                n = max(here, key=lambda n: min(r["last"], spans[n][1]) - max(r["first"], spans[n][0]))  # fmt: skip
                labels[r["kind"]][by[n]["said"]] += 1
                met.append(r["seconds"])
        out |= {"by the stand-in": len(met), "by the stand-in, over 8 s": sum(s > 8.0 for s in met), "by the stand-in, longest": max(met, default=0.0),
                "by the stand-in, outside the list": len(times) - len(met), "labels": labels}  # fmt: skip
    return out


def distances(path, places: dict[int, tuple], wide: dict[int, float]) -> dict[str, int]:
    """How many pictures have the way's place so many widths of the ball from the person's."""
    out = dict.fromkeys([*WIDTHS, *NEITHER], 0)
    for t, ball in places.items():
        x, y = map(float, path[t])
        if math.isnan(x):
            out["no position"] += 1
            continue
        if math.isnan(wide[t]):
            out["no ball size there"] += 1
            continue
        far = math.dist((x, y), ball) / wide[t]
        out[next(k for k, most in WIDTHS.items() if far <= most)] += 1
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game", required=True)
    ap.add_argument("--list", type=Path, required=True)
    ap.add_argument("--answers", type=Path, required=True)
    ap.add_argument("--ways", nargs="+", action="append", required=True, metavar="WORK WAY")  # fmt: skip
    ap.add_argument("--tables", type=Path, nargs="+", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    from training.cli.cohort_measure import RenderedView  # noqa: PLC0415
    from training.data_prep.game_sidecars import read_set_answers  # noqa: PLC0415
    from training.experiments.hare.game_table import load  # noqa: PLC0415
    from training.experiments.hare.name_way import shown  # noqa: PLC0415
    from training.experiments.hare.scoreboard import widths_at  # noqa: PLC0415

    given, slips = answers(read_set_answers(a.answers))
    with a.list.open(newline="") as f:
        spans = moments(list(csv.DictReader(f)), a.game)
    told: dict[str, list[dict]] = {}
    for file in a.tables:
        for way, row in json.loads(file.read_bytes())["games"].get(a.game, {}).items():
            told[way] = row["out of view"]
    parts: dict[int, dict] = {n: {} for n in spans}
    view, wide, out = None, {}, {}
    for work, *ways in a.ways:
        for way in ways:
            path = load(Path(work) / "out" / way)
            if view is None:
                near = STEP_S * path["fps"]
                for t, v in given.items():
                    here = [n for n, (p, q) in spans.items() if p - near <= t <= q + near]  # fmt: skip
                    if len(here) != 1:
                        raise SystemExit(f"refused: the picture of frame {t} is in the moments {here}")  # fmt: skip
                    parts[here[0]][t] = v
                places = {t: v for t, v in given.items() if isinstance(v, tuple)}
                view = RenderedView(path["polygon"], *path["size"])
                wide = dict(zip(places, map(float, widths_at(list(places.values()), path["polygon"], path["size"])), strict=True))  # fmt: skip
            inside = shown(view, path["camera"], places)
            seen = {n: {t: inside[t] for t in part if t in inside} for n, part in parts.items()}  # fmt: skip
            row = judge(seen, parts, told.get(way), spans, path["fps"])
            out[way] = row | {"pictures with a place": len(places), "of them in view": sum(inside.values()),
                              "widths away": distances(path["path"], places, wide)}  # fmt: skip
    kinds = {k: sum(v == k for v in given.values()) for k in (UNSEEN, STOPPED)}
    print(f"{a.game}: {len(given)} answers in {sum(bool(p) for p in parts.values())} of {len(spans)} moments, {len(places)} with a place, {kinds}; "
          f"set aside as slips: {slips}")  # fmt: skip
    print("| way | confirmed 5 s | over 8 s | longest | 4 to 6 s | refuted or shorter | not yet answered | stand-in, same moments: times, over 8 s, longest | "
          "agree: confirmed, 4 to 6 s, refuted, open | disputed: the same | outside the list |")  # fmt: skip
    print("|" + "---|" * 11)
    for way, r in out.items():
        n = {s: sum(m["said"] == s for m in r["moments"].values()) for s in SAID}
        top = r["longest, pictures in a row"]
        cells = [way, r["confirmed"], r["confirmed over 8 s"], f"{top} in a row, {max(top - 1, 0)} s or more", n[SAID[1]], n[SAID[2]], n[SAID[3]]]  # fmt: skip
        if "labels" in r:
            cells += [
                f"{r['by the stand-in']}, {r['by the stand-in, over 8 s']}, {r['by the stand-in, longest']} s"
            ]
            cells += [", ".join(str(r["labels"][k][s]) for s in SAID) for k in KINDS]
            cells += [r["by the stand-in, outside the list"]]
        else:
            cells += ["-"] * 4
        print("| " + " | ".join(map(str, cells)) + " |")
    print("\n| moment | frames | answers: with a place, not visible, stopped | " + " | ".join(out) + " |")  # fmt: skip
    print("|" + "---|" * (3 + len(out)))
    for n, (p, q) in spans.items():
        have = [sum(isinstance(v, tuple) for v in parts[n].values()), *(sum(v == k for v in parts[n].values()) for k in (UNSEEN, STOPPED))]  # fmt: skip
        if parts[n]:
            print(f"| {n} | {p} to {q} | {', '.join(map(str, have))} | " + " | ".join(f"{r['moments'][n]['said']} ({r['moments'][n]['in a row']})" for r in out.values()) + " |")  # fmt: skip
    print("\nnot marks of the goal, harder than the marks in play, not to be pooled with them:")  # fmt: skip
    names = [*WIDTHS, *NEITHER]
    print("| way | in view | " + " | ".join(names) + " |\n|" + "---|" * (2 + len(names)))  # fmt: skip
    for way, r in out.items():
        m = r["pictures with a place"]
        print(f"| {way} | {r['of them in view']} of {m} | " + " | ".join(str(r["widths away"][k]) for k in names) + " |")  # fmt: skip
    a.out.write_text(json.dumps({"game": a.game, "answers": len(given), "slips": slips, "ways": out}))  # fmt: skip


if __name__ == "__main__":
    main()
