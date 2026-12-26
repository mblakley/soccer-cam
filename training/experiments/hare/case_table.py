"""A growing list of test cases: what does a version of the path chooser do in each, and is it better than the release?

A case is a stretch of a whole game in which something must be right. The list is a CSV file outside the repository, one
row a case (lines that start with ``#`` are notes): ``id``, ``game``, ``kind``, ``start_s``, ``end_s``, ``truth``, and any other
column, such as what a person would see there, which is passed on. ``truth`` starts with "not confirmed" where nobody has said
what is right. Columns named ``way@commit`` hold results written before. Each kind has a result a version gets:

- ``marks``: a passage of a person's marks. ``r/n``: the path is right at r of its n marks in play. Right if r = n.
- ``marks-stopped``: the same for a passage while play is stopped, where the other counts leave the marks out: ``r/n`` over all
  its marks. Taken in by hand, for a place where a viewer would see the camera follow something else.
- ``no-position``: seconds in stretches of over 5 s without a position that touch the case. Right if 0.
- ``beside``: seconds in passages of 10 s or more beside the field that touch the case, while the marks put the ball
  elsewhere, or while the release is on the field (for the release: while any other version is). Right if 0.
- ``judged``, ``judged-by-players``: a place where the cameras of two versions pointed apart and a judge that had passed a test
  said which picture had the ball (``cameras_apart cases``). ``frame`` is the moment, ``picture`` the border of that picture in the
  recording. ``in`` if the middle of the version's own picture lies inside it, else ``out``; ``no camera`` for a path chosen
  without one. In the second kind the judge did not see the ball itself: it is shown and is no reason to stop a version.

Seconds are taken as the tables of ``game_table rows`` write them, to one decimal, overlaps counted once. The paths come from
whole games, chosen anew by ``run_cases.ps1`` from saved finds; nothing is chosen or searched here.

Writes into a new folder: ``table.csv`` (every case with each version's result, whether it is right, and better, same or worse
than the release), ``new.csv`` (stretches no case covers yet, to be added to the list) and ``summary.json``. ``--expect COMMIT``
compares with the list's columns of that commit and fails at any difference. Paths chosen by different code are refused
unless ``--mixed-code`` says that this is meant.

Usage: python -m training.experiments.hare.case_table --cases cases.csv --game NAME=OUT_DIRS=GAME_JSON [...] --ways release
       release-off --out FOLDER [--expect COMMIT] --require-clean
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from training.experiments.hare import run_version
from training.experiments.hare.charge_rule import beside_alone
from training.experiments.hare.common import active_ranges, sha256_bytes
from training.experiments.hare.field_score import edge_px
from training.experiments.hare.game_table import (
    beside_field,
    empty,
    in_play,
    load,
    marks_in,
)
from training.experiments.hare.path_score import judge

SCHEMA = "hare_case_table/1"
GAP_S = 5.0  # longer than this without a position
MARKS = ("marks", "marks-stopped")
JUDGED = ("judged", "judged-by-players")
KINDS = (*MARKS, "no-position", "beside", *JUDGED)
NEEDED = ("id", "game", "kind", "start_s", "end_s", "truth")


def read_cases(path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        cases = list(csv.DictReader(line for line in f if not line.startswith("#")))
    if not cases or any(k not in cases[0] for k in NEEDED):
        raise SystemExit(f"refused: {path} needs the columns {', '.join(NEEDED)}")
    twice = [k for k, n in Counter(c["id"] for c in cases).items() if n > 1]
    if twice:
        raise SystemExit(f"refused: more than one case is called {twice[0]}")
    for c in cases:
        if c["kind"] not in KINDS or not float(c["start_s"]) <= float(c["end_s"]):
            raise SystemExit(f"refused: {c['id']} has no known kind or no stretch")
        if c["kind"] in JUDGED and not (c.get("frame") and c.get("picture")):
            raise SystemExit(f"refused: {c['id']} has no moment or no picture")
    return cases


def covered(spans) -> float:
    """Seconds in the stretches, counted once where they overlap."""
    total, end = 0.0, float("-inf")
    for a, b in sorted(spans):
        total += max(0.0, b - max(a, end))
        end = max(end, b)
    return round(total, 1)


def touches(span, case) -> bool:
    return span[0] <= float(case["end_s"]) and span[1] >= float(case["start_s"])


def stretches(ways: dict, marks: dict, play, base: str) -> dict[str, dict[str, list]]:
    """``{kind: {way: [(from, to)]}}`` in seconds, everywhere in the game, as the finished tables write them."""
    fps = ways[base]["fps"]
    out: dict[str, dict[str, list]] = {"no-position": {}, "beside": {}}
    for w, way in ways.items():
        waits = [
            (round(p / fps, 1), round((q - p) / fps, 1))
            for p, q in empty(way["frames"], play)
        ]
        out["no-position"][w] = [(s, s + n) for s, n in waits if n > GAP_S]
        state = judge(way["path"], marks, way["size"], fps)
        beside = [
            (p["at_s"], p["at_s"] + round(p["seconds"], 1))
            for p in beside_field(way, state, marks)["passages"]
            if p["elsewhere"]
        ]
        for other in [o for o in ways if o != base] if w == base else [base]:
            found = beside_alone(way, ways[other])
            beside += [(p["at_s"], p["at_s"] + p["seconds"]) for p in found]
        out["beside"][w] = beside
    return out


def middle_in(way: dict, case: dict) -> str:
    """Whether the middle of the version's picture lies inside the picture that had the ball."""
    if way["ball_only"]:
        return "no camera"
    from training.cli.cohort_measure import RenderedView, clip_command  # noqa: PLC0415

    t = int(case["frame"])
    view = way.setdefault("view", RenderedView(way["polygon"], *way["size"]))
    _, _, xs, ys = view.maps(clip_command(way["camera"][t]), t)
    middle = xs[xs.shape[0] // 2, xs.shape[1] // 2], ys[ys.shape[0] // 2, ys.shape[1] // 2]  # fmt: skip
    return "in" if edge_px(np.asarray(json.loads(case["picture"]), np.float32), middle) >= 0 else "out"  # fmt: skip


def results(cases: list[dict], ways: dict, play, base: str) -> tuple[dict, list]:
    """``{case: {way: result}}`` for the cases of one game, and the stretches no case covers."""
    head = ways[base]
    marks = marks_in(head, play)
    on, _ = in_play(marks, marks, head["samples"], head["polygon"], head["fps"])
    state = {w: judge(v["path"], marks, v["size"], v["fps"]) for w, v in ways.items()}
    spans = stretches(ways, marks, play, base)
    out: dict[str, dict[str, str]] = {}
    for c in cases:
        if c["kind"] in MARKS:
            a, b = float(c["start_s"]), float(c["end_s"])
            counted = on if c["kind"] == "marks" else marks
            mine = [t for t in counted if a <= round(t / head["fps"], 2) <= b]
            out[c["id"]] = {
                w: f"{sum(state[w][t] == 'right' for t in mine)}/{len(mine)}"
                for w in ways
            }
        elif c["kind"] in JUDGED:
            out[c["id"]] = {w: middle_in(ways[w], c) for w in ways}
        else:
            out[c["id"]] = {
                w: f"{covered([s for s in spans[c['kind']][w] if touches(s, c)]):g} s"
                for w in ways
            }
    new = [
        [w, kind, round(s[0], 1), round(s[1], 1)]
        for kind, by in spans.items()
        for w, found in by.items()
        for s in found
        if not any(c["kind"] == kind and touches(s, c) for c in cases)
    ]
    return out, new


def verdict(case: dict, result: str) -> str:
    """``right``, ``wrong``, ``not confirmed``, or ``no verdict`` for a passage without a mark in play."""
    if case["kind"] in MARKS:
        right, of = map(int, result.split("/"))
        return "no verdict" if not of else "right" if right == of else "wrong"
    if case["kind"] in JUDGED:
        return {"in": "right", "out": "wrong"}.get(result, "no verdict")
    if case["truth"].startswith("not confirmed"):
        return "not confirmed"
    return "wrong" if float(result.split()[0]) else "right"


def against(case: dict, result: str, base: str) -> str:
    def good(r):
        if case["kind"] in MARKS:
            return int(r.split("/")[0])
        if case["kind"] in JUDGED:
            return int(r == "in")
        return -float(r.split()[0])

    a, b = good(result), good(base)
    return "better" if a > b else "worse" if a < b else "same"


def differences(cases, found: dict, commit: str) -> list[str]:
    """Where the results are not those the list has for this commit; every way must have been written before.
    A path chosen without a camera says nothing about a judged place."""
    out = []
    for c in cases:
        for w, r in found[c["id"]].items():
            was = c.get(f"{w}@{commit}")
            if was is None:
                raise SystemExit(f"refused: the list has no results of {w}@{commit}")
            if was != r and r != "no camera":
                out.append(f"{c['id']}: {w} was {was or 'blank'} and is {r}")
    return out


def count(cases, found: dict, ways, base: str) -> dict:
    """By game and kind: cases, and for each version how many are free of the fault, and better or worse."""
    out: dict = {}
    for c in cases:
        part = out.setdefault(c["game"], {}).setdefault(c["kind"], {"cases": 0})
        part["cases"] += 1
        part["confirmed"] = part.get("confirmed", 0) + (
            verdict(c, found[c["id"]][base]) in ("right", "wrong")
        )
        for w in ways:
            mine = part.setdefault(w, Counter())
            r = found[c["id"]][w]
            told = verdict(c, r)
            mine[told] += 1
            mine["without the fault"] += r == "0 s" or told == "right"
            mine[against(c, r, found[c["id"]][base])] += 1
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument(
        "--game", nargs="+", required=True, metavar="NAME=OUT_DIRS=GAME_JSON"
    )
    ap.add_argument("--ways", nargs="+", required=True)
    ap.add_argument("--base", default="release")
    ap.add_argument("--expect", metavar="COMMIT")
    ap.add_argument(
        "--mixed-code",
        action="store_true",
        help="the paths may come from different commits; summary.json names each",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    if a.base not in a.ways:
        raise SystemExit(f"refused: the cases are held against {a.base}")
    version = run_version.capture(a)
    listed = read_cases(a.cases)
    cases, found, new, commits = [], {}, [], {}
    for given in a.game:
        name, dirs, info = given.split("=")
        mine = [c for c in listed if c["game"] == name]
        if not mine:
            raise SystemExit(f"refused: the list has no case of {name}")
        ways = {w: load(Path(dirs) / w, ball_only=True) for w in a.ways}
        for w, way in ways.items():
            receipt = json.loads((Path(dirs) / w / "cpu-receipt.json").read_bytes())
            way["ball_only"] = bool(receipt.get("ball_only"))
        head = ways[a.base]
        for w, way in ways.items():
            if way["source"] != head["source"] or way["samples"] != head["samples"]:
                raise SystemExit(f"refused: {w} is of another game or other marks")
            receipt = json.loads((Path(dirs) / w / "cpu-receipt.json").read_bytes())
            commits[f"{name} {w}"] = receipt["version"]["code"]["commit"]
        play = active_ranges(json.loads(Path(info).read_bytes()))
        run_version.progress(f"{name}: {len(mine)} cases, {len(ways)} versions")
        got, more = results(mine, ways, play, a.base)
        cases += mine
        found |= got
        new += [[name, *row] for row in more]
    if len(set(commits.values())) != 1 and not a.mixed_code:
        raise SystemExit(f"refused: paths chosen by different code: {commits}")
    if a.require_clean:
        run_version.check_unchanged(version)
    other = differences(cases, found, a.expect) if a.expect else []
    totals = count(cases, found, a.ways, a.base)
    a.out.mkdir(parents=True)
    kept = [k for k in listed[0] if "@" not in k]
    rows = []
    for c in cases:
        row = {k: c[k] for k in kept}
        for w in a.ways:
            r = found[c["id"]][w]
            row |= {w: r, f"{w} is": verdict(c, r)}
            if w != a.base:
                row[f"{w} beside {a.base}"] = against(c, r, found[c["id"]][a.base])
        rows.append(row)
    with (a.out / "table.csv").open("w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, rows[0].keys())
        table.writeheader()
        table.writerows(rows)
    with (a.out / "new.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["game", "way", "kind", "start_s", "end_s"], *new])
    doc = {
        "schema": SCHEMA,
        "version": version,
        "paths_chosen_at": commits,
        "cases_sha256": sha256_bytes(a.cases.read_bytes()),
        "counts": totals,
        "stretches_no_case_covers": len(new),
        "expected": a.expect,
        "differences": other,
    }
    (a.out / "summary.json").write_text(json.dumps(doc, indent=1, allow_nan=False))
    for game, kinds in totals.items():
        for kind, part in kinds.items():
            print(f"{game}, {kind}: {part['cases']} cases, {part['confirmed']} with a verdict")  # fmt: skip
            for w in a.ways:
                n = part[w]
                print(f"  {w}: right {n['right']}, wrong {n['wrong']}, without the fault {n['without the fault']}, "
                      f"better {n['better']}, worse {n['worse']}")  # fmt: skip
    print(f"stretches no case covers: {len(new)}")
    if a.expect:
        print("\n".join(other) or f"every result is that of {a.expect}")
        if other:
            raise SystemExit(f"FAILED: {len(other)} results are not those of {a.expect}")  # fmt: skip


if __name__ == "__main__":
    main()
