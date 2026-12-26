"""Can a panel of three assistants tell the match ball from what a finder takes for it? Material and answers.

The rule is in EXPERIMENTS.md ("the panel test") and was closed before any of them saw a picture. A person's marks say where the
ball is; the reference detector's saved finds say what else looks like it. Two kinds of moment, the same to the panel:

- ``pair``: the mark, and a find of ``SURE`` or more at least ``APART`` px away in the same frame;
- ``neither``: two such finds, that far from the mark and from each other.

A mark with a find just outside its ring and none inside is left out: the mark may lie beside the ball. A game is left out
whole when one of its sets of marks fits the finds far better some frames earlier or later: marks or finds have the wrong time.

``count``  says how many moments each game offers, all and at most two a passage, and for every set of marks how far the
           nearest find lies from the mark, also if the marks were some frames early or late. It draws nothing.
``draw``   draws the moments with a fixed seed, evenly over the games and at most two from one passage of marks, and cuts one
           picture each: rows A and B, five times 0.2 s apart, a ring in the middle one. It writes ``panel/batch01/m001.jpg`` ..,
           ten to a batch, and beside it ``private/list.csv``, ``private/key.csv`` and ``private/draw.json`` with every
           picture's digest. The list has the score of every find; the mark has none. Whoever judges gets a batch folder and ``QUESTION`` and nothing of ``private``.
           ``--dry`` draws ten moments of other passages instead, to see whether the pictures can be read.
``gather`` reads the judges' saved answers (``answers/<first, second or third>/batch01.txt``) into ``answers.csv``. With ``--third`` it writes
           batches of the moments where the first two judges differ, for the third.

Held-out games are refused, and so are held-out sets of marks in the others. The pictures show players: keep them out of the repository.
Usage: run_panel_test.ps1 runs ``count`` and ``draw`` as a job; ``gather`` needs no video.
"""

import argparse
import csv
import json
import math
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.game_sidecars import label_verdicts, seg_offsets
from training.data_prep.holdout_args import add_holdout_args
from training.experiments.hare import run_version
from training.experiments.hare.common import (
    active_ranges,
    keep_active,
    load_hare_holdout,
    refuse_role,
    sha256_bytes,
    verdict_tuples,
    without_doubtful,
)
from training.experiments.hare.field_score import staged_frames
from video_grouper.inference.world_geometry import build_field_geometry

SCHEMA = "hare_panel_test/1"
REFERENCE = "autocam_detections.jsonl"
NEAR_Y, WIDTH = 1000, 7680
SURE = 0.2  # with 0.4 the games offer too few moments (counted before the draw)
PASSAGE_S, FROM_ONE = 10.0, 2
TIMES = (-0.4, -0.2, 0.0, 0.2, 0.4)
WANTED = {("pair", "near"): 100, ("pair", "far"): 100, ("neither", "near"): 50, ("neither", "far"): 50}  # fmt: skip
DRY = {("pair", "near"): 2, ("pair", "far"): 6, ("neither", "far"): 2}
# source px: how far apart two spots are at least, the ring's radius (under half of that), the side of a cut
APART = {"near": 100, "far": 60}
RING = {"near": 40, "far": 24}
# a cut is this many balls wide, within these limits: a low camera has large balls beyond y 1000 too. The ball's size is the
# one expected at the spot's own place, for a mark and a find alike: the cut must not tell which is which
CUT_BALLS, CUT_PX = 16, (208, 624)
SHIFTS = range(-8, 9, 2)
SHOWN, STRIP = (
    312,
    24,
)  # px of a cut in the picture, and of the line with the row's name
BATCH, SEED = 10, 20261225
ANSWERS = ("A", "B", "neither", "can't tell")
QUESTION = """Each picture comes from a fixed camera filming a youth soccer game. It has two rows, A and B. Each row shows one small part of the field at five times, left to right, about 0.2 s apart. In the middle picture of each row a thin ring marks one spot.

For each picture, decide: at the time of the middle picture, is the match ball inside the ring of row A, inside the ring of row B, or in neither ring?

The match ball is the one ball being played in the game. A spare ball lying beside the field, a player's head, shoe or sock, a cone, a line on the field or a patch of light is not the match ball. Use the other four pictures of a row to see what moves and how. The ball may be partly hidden by a player; if you can still tell it is inside a ring, say so.

There need not be a ball in either ring. The rows are in random order, and no answer is more likely than another. Use only the pictures.

Answer with one line per picture: the picture's file name, a comma, and exactly one of: A, B, neither, can't tell. Say "can't tell" only if you cannot decide after looking at all five pictures of both rows. Write nothing else."""


def side(mark) -> str:
    return "near" if mark[1] >= NEAR_Y else "far"


def finds_at(path, offsets: dict, wanted, sure: float = SURE) -> dict[int, list]:
    """``{t: finds of ``sure`` or more, best first}`` of exactly these frames."""
    wanted, out = set(wanted), {}
    with Path(path).open(encoding="utf-8") as rows:
        for line in rows:
            r = json.loads(line)
            if "x" not in r or r.get("seg") not in offsets or r["conf"] < sure:
                continue
            t = offsets[r["seg"]] + int(r["f"])
            if t in wanted:
                out.setdefault(t, []).append((r["x"], r["y"], r["conf"]))
    return {t: sorted(v, key=lambda p: -p[2]) for t, v in out.items()}


def others(mark, finds) -> list[tuple]:
    """The finds that lie elsewhere, best first, and far enough from each other."""
    far = APART[side(mark)]
    keep: list[tuple] = []
    for p in finds:
        if all(math.dist(p[:2], q[:2]) >= far for q in [mark, *keep]):
            keep.append(tuple(map(float, p)))
    return keep


def doubtful(mark, finds) -> bool:
    """A find lies just outside the mark's ring and none inside it: perhaps the mark lies beside the ball."""
    where = side(mark)
    away = [math.dist(mark, p[:2]) for p in finds]
    return any(d < APART[where] for d in away) and min(away) > RING[where]


def cut_side(ball_px: float) -> int:
    low, high = CUT_PX
    return 2 * round(min(max(CUT_BALLS * ball_px, low), high) / 2)


def ring_of(a, b) -> int:
    """One ring for both rows, from the two places alone: the small one if either lies far away."""
    return min(RING[side(a)], RING[side(b)])


def clear_of(pool: list[dict], seen: list[tuple[str, int]]) -> list[dict]:
    """The pool without moments within ``PASSAGE_S`` of one that was looked at before."""
    return [
        m
        for m in pool
        if all(
            m["game"] != g or abs(m["t"] - t) > PASSAGE_S * m["fps"] for g, t in seen
        )
    ]


def passages(times, fps: float) -> dict[int, int]:
    """Marks at most ``PASSAGE_S`` apart are one passage."""
    out, n, last = {}, 0, None
    for t in sorted(times):
        n += last is not None and t - last > PASSAGE_S * fps
        out[t], last = n, t
    return out


def marks_of(folder: Path, gj: dict, held) -> tuple[dict, dict, dict]:
    """The usable verdicts of a game, its marks ``{t: spot}`` and the set each mark comes from."""
    offsets = seg_offsets(gj["segments"])
    rows = label_verdicts(folder / "ball_labels.jsonl", holdout=held, game_id=gj["game_id"])  # fmt: skip
    verdicts = verdict_tuples(rows)
    verdicts = without_doubtful(verdicts, gj["game_id"], offsets)
    verdicts = keep_active(verdicts, offsets, active_ranges(gj))
    marks = {offsets[s] + f: v[1] for (s, f), v in verdicts.items() if v[0] == "ball"}
    sets = {offsets[s] + f: str(v[2].get("set")) for (s, f), v in verdicts.items()}
    return verdicts, marks, sets


def offs(folder: Path, gj: dict, held) -> list[dict]:
    """How far the nearest find lies from the marks of each set, ``SHIFTS`` frames earlier or later."""
    _, marks, sets = marks_of(folder, gj, held)
    wanted = {t + k for t in marks for k in SHIFTS}
    seen = finds_at(folder / REFERENCE, seg_offsets(gj["segments"]), wanted)
    out = []
    for name in sorted({sets[t] for t in marks}):
        mine = {t: m for t, m in marks.items() if sets[t] == name}
        row: dict = {"game": gj["game_id"], "set": name, "marks": len(mine)}
        for k in SHIFTS:
            away = [
                min((math.dist(m, p[:2]) for p in seen.get(t + k, [])), default=999.0)
                for t, m in mine.items()
            ]
            close = [d for d in away if d < 150]
            if close:
                row[f"{k:+d}"] = [len(close), round(float(np.median(close)), 1)]
            if not k:
                row["outside the ring"] = sum(
                    doubtful(m, seen.get(t, [])) for t, m in mine.items()
                )
        out.append(row)
    return out


def mistimed(rows: list[dict]) -> bool:
    """One set of marks lies less than half as far from the finds at another time, with nearly as many finds."""
    for row in rows:
        n, off = row.get("+0", (0, 0.0))
        for k in SHIFTS:
            m, there = row.get(f"{k:+d}", (0, 999.0))
            if k and off > 10 and there < off / 2 and m >= max(10, 0.8 * n):
                return True
    return False


def moments(folder: Path, gj: dict, held, sure: float = SURE) -> list[dict]:
    """Every moment of a game that offers a question, with the kinds it can serve."""
    offsets = seg_offsets(gj["segments"])
    verdicts, marks, _ = marks_of(folder, gj, held)
    size = (int(gj["segments"][0]["w"]), int(gj["segments"][0]["h"]))
    field = build_field_geometry(
        np.asarray(gj["field_polygon"], float), image_size=size
    )
    by_name = {s["seg"]: s for s in gj["segments"]}
    fps = {offsets[s] + f: float(by_name[s]["fps"]) for s, f in verdicts}
    length = {offsets[s] + f: (f, int(by_name[s]["frames"])) for s, f in verdicts}
    part = passages(marks, float(np.median(list(fps.values()))) if fps else 20.0)
    seen = finds_at(folder / REFERENCE, offsets, marks, sure)
    out = []
    for t, mark in sorted(marks.items()):
        steps = [round(s * fps[t]) for s in TIMES]
        f, frames = length[t]
        if f + steps[0] < 0 or f + steps[-1] >= frames:
            continue  # all five pictures come from one recording
        if doubtful(mark, seen.get(t, [])):
            continue
        rest = others(mark, seen.get(t, []))
        spots = np.array([mark, *(p[:2] for p in rest[:2])], float)
        cuts = {tuple(map(float, xy)): cut_side(d)
                for xy, d in zip(spots, field.expected_ball_diameter_px(spots).tolist(), strict=True)}  # fmt: skip
        kinds = ["pair"] * (len(rest) > 0) + ["neither"] * (len(rest) > 1)
        if kinds:
            out.append({"game": gj["game_id"], "t": t, "steps": steps, "mark": mark, "rest": rest}
                       | {"side": side(mark), "kinds": kinds, "cuts": cuts, "fps": fps[t], "passage": f"{gj['game_id']}#{part[t]}"})  # fmt: skip
    return out


def choose(pool: list[dict], wanted: dict, rng) -> list[dict]:
    """The scarce kind first; the games take turns, each with its hardest moment left, the one whose wrong find has the
    highest score (of two, the weaker one counts); at most ``FROM_ONE`` moments from a passage, a frame only once."""
    used: Counter = Counter()
    taken, chosen = set(), []
    for kind, where in sorted(wanted, key=lambda k: k[0] != "neither"):
        turns: dict[str, list] = {}
        for m in pool:
            if kind in m["kinds"] and m["side"] == where:
                turns.setdefault(m["game"], []).append(m)
        for rows in turns.values():
            rng.shuffle(rows)
            rows.sort(
                key=lambda m: m["rest"][kind == "neither"][2]
            )  # taken from the end
        games, got = sorted(turns), 0
        rng.shuffle(games)
        while got < wanted[kind, where] and games:
            for game in list(games):
                if got == wanted[kind, where]:
                    break
                while turns[game]:
                    m = turns[game].pop()
                    if (game, m["t"]) not in taken and used[m["passage"]] < FROM_ONE:
                        break
                else:
                    games.remove(game)
                    continue
                taken.add((game, m["t"]))
                used[m["passage"]] += 1
                got += 1
                spots = (
                    [(*m["mark"], None), m["rest"][0]]
                    if kind == "pair"
                    else m["rest"][:2]
                )
                right = 0 if kind == "pair" else None
                if rng.random() < 0.5:
                    spots, right = spots[::-1], None if right is None else 1
                key = "neither" if right is None else "AB"[right]
                chosen.append(m | {"kind": kind, "a": spots[0], "b": spots[1], "key": key})  # fmt: skip
        if got < wanted[kind, where]:
            raise SystemExit(f"refused: only {got} moments of kind {kind}, {where}")
    rng.shuffle(chosen)
    return [m | {"id": f"m{n:03d}"} for n, m in enumerate(chosen, 1)]


def cut(img, xy, ring: int = 0, big: int = CUT_PX[0]) -> np.ndarray:
    """``big`` px of the frame around a spot; ``ring``: its radius in source px, 0 for none."""
    half = big // 2
    x, y = round(xy[0]), round(xy[1])
    img = img[max(0, y - half) : y + half, max(0, x - half) : x + half]
    top, left = max(0, half - y), max(0, half - x)
    img = cv2.copyMakeBorder(img, top, big - top - img.shape[0], left, big - left - img.shape[1], cv2.BORDER_CONSTANT)  # fmt: skip
    way = cv2.INTER_AREA if big > SHOWN else cv2.INTER_CUBIC
    out = cv2.resize(img, (SHOWN, SHOWN), interpolation=way)
    if ring:
        radius = round(ring * SHOWN / big)
        cv2.circle(out, (SHOWN // 2, SHOWN // 2), radius, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def picture(rows: dict[str, list]) -> np.ndarray:
    parts = []
    for name in "AB":
        strip = np.full((STRIP, SHOWN * len(TIMES), 3), 255, np.uint8)
        cv2.putText(strip, name, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        parts += [strip, np.hstack(rows[name])]
    return np.vstack(parts)


def games_of(a, held) -> list[tuple[Path, dict]]:
    out = []
    for folder in a.game_dir:
        gj = json.loads((folder / "game.json").read_bytes())
        if gj["game_id"] in held.games:
            raise SystemExit(f"refused: {gj['game_id']} is held out")
        refuse_role(gj["game_id"], "test")
        if int(gj["segments"][0]["w"]) != WIDTH:
            raise SystemExit(f"refused: {gj['game_id']} is not {WIDTH} px wide")
        out.append((folder, gj))
    return out


def count(a) -> None:
    pool, held = [], load_hare_holdout(a)
    for folder, gj in games_of(a, held):
        rows = offs(folder, gj, held)
        for row in rows:
            print(json.dumps(row), flush=True)
        if mistimed(rows):
            print(f"{gj['game_id']} is left out: marks or finds are mistimed")
            continue
        pool += moments(folder, gj, held)
        _, marks, _ = marks_of(folder, gj, held)
        seen = finds_at(folder / REFERENCE, seg_offsets(gj["segments"]), marks)
        beside = Counter(
            side(m) for t, m in marks.items() if doubtful(m, seen.get(t, []))
        )
        total = Counter(map(side, marks.values()))
        print(json.dumps({"game": gj["game_id"], "marks": total, "left out, a find beside": beside}))  # fmt: skip
        for sure in a.sure:
            got = moments(folder, gj, held, sure)
            row = {"game": gj["game_id"], "sure": sure}
            for kind, where in WANTED:
                mine = [m for m in got if kind in m["kinds"] and m["side"] == where]
                most = Counter(m["passage"] for m in mine)
                row[f"{kind} {where}"] = [len(mine), sum(min(n, FROM_ONE) for n in most.values())]  # fmt: skip
            print(json.dumps(row), flush=True)
    pool = clear_of(pool, looked_at(a.seen))
    got = Counter((m["kind"], m["side"]) for m in choose(pool, WANTED, random.Random(SEED)))  # fmt: skip
    print(f"the draw is full: {dict(got)}")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def looked_at(lists: list[Path]) -> list[tuple[str, int]]:
    out = []
    for path in lists:
        with path.open(newline="", encoding="utf-8") as f:
            out += [(r["game"], int(r["frame"])) for r in csv.DictReader(f)]
    return out


def draw(a) -> None:
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version, held = run_version.capture(a), load_hare_holdout(a)
    games = games_of(a, held)
    if len(games) < 4:
        raise SystemExit("refused: at least four games")
    games = [
        (folder, gj) for folder, gj in games if not mistimed(offs(folder, gj, held))
    ]
    pool = [m for folder, gj in games for m in moments(folder, gj, held)]
    pool = clear_of(pool, looked_at(a.seen))
    chosen = choose(pool, WANTED, random.Random(SEED))
    if a.dry:
        used = {m["passage"] for m in chosen}
        pool = [m for m in pool if m["passage"] not in used]
        chosen = choose(pool, DRY, random.Random(SEED))
        chosen = [m | {"id": m["id"].replace("m", "dry")} for m in chosen]
    a.stage.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True)
    digests = {}
    place = {m["id"]: n // BATCH + 1 for n, m in enumerate(chosen)}
    for folder, gj in games:
        at: dict[int, list] = {}
        mine = [m for m in chosen if m["game"] == gj["game_id"]]
        views = {m["id"]: {"A": [None] * 5, "B": [None] * 5} for m in mine}
        for m in mine:
            for k, step in enumerate(m["steps"]):
                at.setdefault(m["t"] + step, []).append((m, k))
        rotation = int(gj.get("video_rotation") or 0)
        for t, img in staged_frames(folder, gj["segments"], set(at), rotation, a.stage):
            for m, k in at[t]:
                for name, xy in (("A", m["a"]), ("B", m["b"])):
                    views[m["id"]][name][k] = cut(
                        img,
                        xy,
                        ring_of(m["a"], m["b"]) if k == 2 else 0,
                        m["cuts"][tuple(xy[:2])],
                    )
        for name, rows in views.items():
            if any(v is None for r in rows.values() for v in r):
                raise SystemExit(f"refused: not every frame of {name} was read")
            path = a.out / "panel" / f"batch{place[name]:02d}" / f"{name}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), picture(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
            digests[name] = sha256_bytes(path.read_bytes())
        run_version.progress(f"{gj['game_id']}: {len(mine)} moments")
    if a.require_clean:
        run_version.check_unchanged(version)
    private = a.out / "private"
    private.mkdir()
    write_csv(private / "list.csv", [
        {"id": m["id"], "game": m["game"], "frame": m["t"], "side": m["side"], "kind": m["kind"]}
        | {"a_score": m["a"][2], "b_score": m["b"][2], "a_x": m["a"][0], "a_y": m["a"][1], "b_x": m["b"][0], "b_y": m["b"][1]}
        | {"a_cut": m["cuts"][m["a"][:2]], "b_cut": m["cuts"][m["b"][:2]], "ring": ring_of(m["a"], m["b"])}
        | {"passage": m["passage"], "batch": place[m["id"]]}
        for m in chosen
    ])  # fmt: skip
    write_csv(private / "key.csv", [{"id": m["id"], "key": m["key"]} for m in chosen])
    (a.out / "question.txt").write_text(QUESTION, encoding="utf-8")
    doc = {
        "schema": SCHEMA,
        "version": version,
        "settings": {
            "seed": SEED,
            "sure": SURE,
            "apart": APART,
            "ring": RING,
            "cut": [CUT_BALLS, *CUT_PX],
            "shown": SHOWN,
        },  # fmt: skip
        "list_sha256": sha256_bytes((private / "list.csv").read_bytes()),
        "key_sha256": sha256_bytes((private / "key.csv").read_bytes()),
        "question_sha256": sha256_bytes(QUESTION.encode()),
        "pictures": dict(sorted(digests.items())),
        "games": dict(Counter(m["game"] for m in chosen)),
        "passages": len({m["passage"] for m in chosen}),
    }
    (private / "draw.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: doc[k] for k in ("list_sha256", "key_sha256", "games", "passages")}))  # fmt: skip


def read_answers(text: str, names: set[str]) -> dict[str, str]:
    """``{moment: answer}`` of one judge's batch: every picture once, nothing else."""
    out = {}
    for line in text.replace("\u2019", "'").strip().splitlines():
        name, _, said = line.partition(",")
        name, said = name.strip().removesuffix(".jpg"), said.strip()
        if name not in names or name in out or said not in ANSWERS:
            raise SystemExit(f"refused: not an answer to this batch: {line!r}")
        out[name] = said
    if out.keys() != names:
        raise SystemExit(f"refused: no answer to {sorted(names - out.keys())}")
    return out


def gather(a) -> None:
    rows, said = [], {}
    for judge in sorted(p for p in a.answers.iterdir() if p.is_dir()):
        for file in sorted(judge.glob("batch*.txt")):
            folder = a.third if judge.name == "third" else a.panel
            names = {p.stem for p in (folder / file.stem).glob("*.jpg")}
            got = read_answers(file.read_text(encoding="utf-8"), names)
            said.setdefault(judge.name, {}).update(got)
            rows += [{"id": n, "judge": judge.name, "batch": file.stem, "answer": v} for n, v in got.items()]  # fmt: skip
    write_csv(a.out, rows)
    if a.third and not a.third.exists():
        one, two = said["first"], said["second"]
        if one.keys() != two.keys():
            raise SystemExit("refused: the first two have not judged the same moments")
        differ = sorted(n for n in one if one[n] != two[n])
        random.Random(SEED).shuffle(differ)
        where = {p.stem: p for p in a.panel.glob("batch*/*.jpg")}
        for n, name in enumerate(differ):
            to = a.third / f"batch{n // BATCH + 1:02d}"
            to.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(where[name], to / f"{name}.jpg")
        print(f"{len(differ)} of {len(one)} moments go to the third judge")
    print(f"{len(rows)} answers: {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="what", required=True)
    c, d, g = (sub.add_parser(w) for w in ("count", "draw", "gather"))
    for p in (c, d):
        p.add_argument("--game-dir", type=Path, nargs="+", required=True)
        p.add_argument("--seen", type=Path, nargs="*", default=[], help="lists of trial pictures, not to be drawn")  # fmt: skip
        add_holdout_args(p)
    c.add_argument("--sure", type=float, nargs="+", default=[SURE])
    d.add_argument("--stage", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument(
        "--dry",
        action="store_true",
        help="ten moments outside the set, to look at the pictures",
    )
    d.add_argument("--require-clean", action="store_true")
    g.add_argument("--panel", type=Path, required=True)
    g.add_argument("--answers", type=Path, required=True)
    g.add_argument("--third", type=Path)
    g.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    {"count": count, "draw": draw, "gather": gather}[a.what](a)


if __name__ == "__main__":
    main()
