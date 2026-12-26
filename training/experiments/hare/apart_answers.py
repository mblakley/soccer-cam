"""Who has the ball where two cameras are apart: the judges' test, the moments left to judge, and the count of the places.

Reads only the lists that ``cameras_apart draw`` wrote and the judges' answers; no video. The rule is in EXPERIMENTS.md, "the
cameras apart".

``rest``   puts the pictures of the next moments into new folders of ``BATCH``, no folder with two of one stretch: of every stretch
           of the new version the moment without a mark nearest its middle; with ``--long`` also the others of stretches of
           ``LONG_REST_S`` or more. ``private/rest.csv`` keeps which moment lies in which folder.
``score``  reads ``<answers>/<judge>/batch01.txt`` ..: a line a question, ``1a2b3c, A, yes, no, why``. The test counts the marked moments
           for each judge alone; "can't tell" is not right; a judge passes from ``RIGHT`` on. The moments without marks are answered
           by ``--by`` alone, which must have passed.
           A place is a stretch of the new version. ``marks``: those with a question at a mark, by that mark. ``judge``: those with a
           moment without a mark, by the judge's answer nearest the middle. ``all``: every one of them once, by its mark if it has
           one, else by the judge. Seconds: a part of a stretch with marks goes by them, the rest is shared evenly by the judge's
           answers in that stretch. ``places.csv`` has a line a stretch.

Usage: python -m training.experiments.hare.apart_answers score --panel <...>/test --answers <folder> --by <judge> --out <folder>
"""

import argparse
import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path

RIGHT = 0.9  # of the marked moments, for a judge alone
FEW = 15  # fewer marked moments than this are reported as few
BATCH, SEED = 5, 20261225
LONG_REST_S = 6.0
SAID = ("A", "B", "both", "neither", "can't tell")
SEEN = ("yes", "no")
STOPPED = ("yes", "no", "can't tell")


def batches(some: list[dict], rng: random.Random) -> list[dict]:
    """The questions with their batch: the test first, mixed with others, and never two of one stretch together."""
    marked = [q for q in some if q["set"] == "marked"]
    others = rng.sample(
        [q for q in some if q["set"] != "marked"], len(some) - len(marked)
    )
    n, out = min(len(others), len(marked) // 2), []
    for group in (marked + others[:n], others[n:]):
        filled: list[list[dict]] = []
        # the longest stretches first, so that their questions still find enough batches
        size = Counter((q["game"], q["first"]) for q in group)
        for q in sorted(rng.sample(group, len(group)), key=lambda q: -size[q["game"], q["first"]]):  # fmt: skip
            free = [b for b in filled if len(b) < BATCH and all((o["game"], o["first"]) != (q["game"], q["first"]) for o in b)]  # fmt: skip
            if len(filled) < -(-len(group) // BATCH) or not free:
                filled.append([q])
            else:
                min(free, key=len).append(q)
        for b in filled:
            number = 1 + (out[-1]["batch"] if out else 0)
            out += [q | {"batch": number} for q in rng.sample(b, len(b))]
    return out


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, list(rows[0]) if rows else ["none"])
        out.writeheader()
        out.writerows(rows)


def read_answers(text: str, names: set[str]) -> dict[str, tuple[str, str, str, str]]:
    """``{question: (where, seen, stopped, why)}`` of one judge's batch: every question once, nothing else."""
    out = {}
    for line in text.replace("\u2019", "'").strip().splitlines():
        got = [p.strip() for p in line.split(",", 4)]
        if len(got) != 5 or got[0] not in names or got[0] in out or any(v not in may for v, may in zip(got[1:4], (SAID, SEEN, STOPPED), strict=True)):  # fmt: skip
            raise SystemExit(f"refused: not an answer to this batch: {line!r}")
        out[got[0]] = tuple(got[1:])
    if out.keys() != names:
        raise SystemExit(f"refused: no answer to {sorted(names - out.keys())}")
    return out


def handed_out(private: Path) -> list[dict]:
    return read_csv(private / "rest.csv") if (private / "rest.csv").exists() else []


def read_judges(private: Path, answers: Path) -> dict[str, dict]:
    """``{judge: {question: answer}}``; a batch is answered whole and no question twice."""
    folders: dict[str, set] = {}
    for r in read_csv(private / "list.csv") + handed_out(private):
        folders.setdefault(f"batch{int(r['batch']):02d}", set()).add(r["id"])
    out: dict[str, dict] = {}
    for judge in sorted(p for p in answers.iterdir() if p.is_dir()):
        said = out.setdefault(judge.name, {})
        for file in sorted(judge.glob("batch*.txt")):
            got = read_answers(file.read_text(encoding="utf-8"), folders[file.stem])
            if said.keys() & got.keys():
                raise SystemExit(f"refused: {judge.name} answers a moment twice")
            said |= got
    return out


def stretch(q: dict) -> tuple[str, int, int]:
    return q["game"], int(q["first"]), int(q["last"])


def by_stretch(some: list[dict]) -> dict[tuple, list[dict]]:
    """The moments of each stretch, the one nearest its middle first."""
    out: dict[tuple, list[dict]] = {}
    for q in some:
        out.setdefault(stretch(q), []).append(q)
    for (_, first, last), here in out.items():
        here.sort(key=lambda q: (abs(int(q["at"]) - (first + last) / 2), int(q["at"])))
    return out


def next_moments(listed: list[dict], known: list[dict], answered, long: bool):
    """The moments without marks to be judged next."""
    out = []
    parts = by_stretch(known)
    for key, here in by_stretch([q for q in listed if q["set"] == "unmarked"]).items():
        length = sum(float(q["seconds"]) for q in here + parts.get(key, []))
        out += here if long and length >= LONG_REST_S else here[:1]
    return [q for q in out if q["id"] not in answered]


def rest(a) -> None:
    private = a.panel / "private"
    listed, old = read_csv(private / "list.csv"), handed_out(private)
    answered = read_judges(private, a.answers)[a.by].keys()
    if {r["id"] for r in old} - answered:
        raise SystemExit("refused: moments handed out before are not answered yet")
    todo = next_moments(listed, read_csv(private / "known.csv"), answered, a.long)
    last = max(int(r["batch"]) for r in listed + old)
    new = batches([q | {"was": int(q["batch"])} for q in todo], random.Random(SEED))
    for q in new:
        q["batch"] += last
        to = a.to / f"batch{q['batch']:02d}"
        to.mkdir(parents=True, exist_ok=True)
        pictures = sorted((a.panel / "pictures" / f"batch{q['was']:02d}").glob(f"{q['id']}-*.jpg"))  # fmt: skip
        if len(pictures) != 10:
            raise SystemExit(f"refused: {len(pictures)} pictures of {q['id']}")
        for path in pictures:
            shutil.copyfile(path, to / path.name)
    write_csv(private / "rest.csv", old + [{"id": q["id"], "batch": q["batch"]} for q in new])  # fmt: skip
    print(f"{len(new)} moments in batches {last + 1} to {max((q['batch'] for q in new), default=last)}")  # fmt: skip


def test_of(rows: list[dict], wanted: int) -> dict:
    """One judge at the marked moments."""

    def right(some):
        return [sum(r["answer"] == r["truth"] for r in some), len(some)]

    return (
        {
            "right": right(rows),
            "few": len(rows) < FEW,
            "passed": len(rows) == wanted > 0 and right(rows)[0] >= RIGHT * wanted,
        }
        | {side: right([r for r in rows if r["side"] == side]) for side in ("near", "far")}
        | {f"ball seen: {v}": right([r for r in rows if r["ball seen"] == v]) for v in SEEN}
    )  # fmt: skip


def places(listed: list[dict], key: dict, known: list[dict], judged: dict) -> list[dict]:  # fmt: skip
    """A line a stretch of the new version: what the mark says there, what the judge says, and the seconds by answer."""
    own = {stretch(q) for q in known} | {stretch(q) for q in listed if q["set"] == "unmarked"}  # fmt: skip
    marked = by_stretch([q for q in listed if q["set"] == "marked"])
    parts, free = by_stretch(known), by_stretch([q for q in listed if q["set"] == "unmarked"])  # fmt: skip
    out = []
    for where in sorted(own):
        line = {"game": where[0], "first": where[1], "last": where[2], "at": "", "by": ""}  # fmt: skip
        line |= {"answer": "", "ball seen": "", "stopped": "", "why": "", "question at a mark": 0, "judge": ""}  # fmt: skip
        seconds: Counter = Counter()
        for q in parts.get(where, []):
            seconds["stopped: no" if q["in_play"] == "1" else "stopped: yes", q["truth"], "mark"] += float(q["seconds"])  # fmt: skip
        answers = [(q, judged[q["id"]]) for q in free.get(where, []) if q["id"] in judged]  # fmt: skip
        left = sum(float(q["seconds"]) for q in free.get(where, []))
        for _, r in answers:
            seconds[f"stopped: {r['stopped']}", r["answer"], f"ball seen: {r['ball seen']}"] += left / len(answers)  # fmt: skip
        if answers:
            q, r = answers[0]
            line |= {"judge": r["answer"], "judge seen": r["ball seen"], "judge stopped": r["stopped"], "at": q["at"]}  # fmt: skip
            line |= {"by": "judge", "answer": r["answer"], "ball seen": r["ball seen"], "stopped": r["stopped"], "why": r["why"]}  # fmt: skip
        else:
            line |= {"judge seen": "", "judge stopped": ""}
        at_mark = [q | key[q["id"]] for q in marked.get(where, [])] or parts.get(where, [])  # fmt: skip
        if at_mark:
            q = at_mark[0]
            line |= {"by": "mark", "at": q["at"], "answer": q["truth"], "ball seen": "mark", "why": ""}  # fmt: skip
            line |= {"stopped": "no" if q["in_play"] == "1" else "yes", "question at a mark": int(where in marked)}  # fmt: skip
        out.append(line | {"seconds": seconds, "not judged": 0.0 if answers else left})
    return out


def tables(lines: list[dict], ours: str) -> dict:
    """The places and their seconds by who has the ball, for the three sets of places."""

    def count(some, answer, seen, stopped):
        doc: dict[str, dict] = {}
        for p in some:
            play = f"stopped: {p[stopped]}"
            how = "by a mark" if p[seen] == "mark" else f"ball seen: {p[seen]}"
            for name in ("total", play, how):
                doc.setdefault(name, Counter())[p[answer]] += 1
        return {"places": len(some)} | {k: dict(v) for k, v in doc.items()}

    seconds: dict[str, Counter] = {}
    for p in lines:
        for (play, answer, how), s in p["seconds"].items():
            for name in ("total", play, how):
                seconds.setdefault(name, Counter())[answer] += s
    judge = [p for p in lines if p["judge"]]
    return {
        "marks": count([p for p in lines if p["question at a mark"]], "answer", "ball seen", "stopped"),
        "judge": count(judge, "judge", "judge seen", "judge stopped"),
        "all": count([p for p in lines if p["by"]], "answer", "ball seen", "stopped"),
        "seconds": {k: {w: round(s, 1) for w, s in v.items()} for k, v in seconds.items()},
        "seconds not judged": round(sum(p["not judged"] for p in lines), 1),
        "mark and judge in one stretch": [
            sum(p["by"] == "mark" and p["answer"] == p["judge"] for p in judge),
            sum(p["by"] == "mark" for p in judge),
        ],
        "new version": ours,
    }  # fmt: skip


def score(a) -> None:
    private = a.panel / "private"
    listed = read_csv(private / "list.csv")
    by_id = {r["id"]: r for r in listed}
    key = {r["id"]: r for r in read_csv(private / "key.csv")}
    rows = []
    for judge, answers in read_judges(private, a.answers).items():
        for i, (where, seen, stopped, why) in answers.items():
            q, mark = by_id[i], key.get(i, {})
            rows.append(
                {"id": i, "judge": judge, "set": q["set"], "game": q["game"], "at": q["at"]}
                | {"answer": q[where] if where in ("A", "B") else where, "ball seen": seen, "stopped": stopped}
                | {"truth": mark.get("truth", ""), "side": mark.get("side", ""), "why": why}
            )  # fmt: skip
    test = {
        j: test_of([r for r in rows if r["judge"] == j and r["set"] == "marked"], len(key))
        for j in sorted({r["judge"] for r in rows})
    }  # fmt: skip
    if not test.get(a.by, {}).get("passed"):
        raise SystemExit(f"refused: {a.by} did not pass the test: {test}")
    judged = {r["id"]: r for r in rows if r["judge"] == a.by and r["set"] == "unmarked"}
    known = read_csv(private / "known.csv")
    lines = places(listed, key, known, judged)
    ours = next(q["ours"] for q in listed if q["set"] == "unmarked")
    doc = {"test": test, "by": a.by, "together": tables(lines, ours)}
    for game in sorted({p["game"] for p in lines}):
        doc[game] = tables([p for p in lines if p["game"] == game], ours)
    a.out.mkdir(parents=True, exist_ok=True)
    write_csv(a.out / "answers.csv", rows)
    write_csv(a.out / "places.csv", [p | {"seconds": round(sum(p["seconds"].values()), 1)} for p in lines])  # fmt: skip
    (a.out / "score.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="what", required=True)
    r, s = (sub.add_parser(w) for w in ("rest", "score"))
    for p in (r, s):
        p.add_argument("--panel", type=Path, required=True)
        p.add_argument("--answers", type=Path, required=True)
        p.add_argument("--by", required=True, help="the judge that passed the test")
    r.add_argument("--to", type=Path, required=True, help="the judges' folder")
    r.add_argument("--long", action="store_true", help="also the other moments of long stretches")  # fmt: skip
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    {"rest": rest, "score": score}[a.what](a)


if __name__ == "__main__":
    main()
