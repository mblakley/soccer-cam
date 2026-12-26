"""Where two versions' cameras point to different places, which of them has the match ball? Pictures for two judges.

Human marks cover about 2% of a game, so most places where a new version differs from the released one are never judged. This
takes them all. Two cameras are apart when the middle of one picture lies outside the other picture; a stretch of play counts
from ``LONG_S`` on, and stretches less than ``LONG_S`` apart are one. The rule and the question were committed before a judge saw
a picture (EXPERIMENTS.md, "the cameras apart").

- One question a stretch at a person's mark, the one nearest the stretch's middle of those that lie ``EDGE`` of a picture's width or more
  from both frames' edges: the test of the judges. It takes the stretches of the new version that have such marks, and, up to
  ``MOST`` stretches in all, those of the versions given with ``--also``, evenly by side and by what the mark says.
- Every stretch of the new version is cut into equal parts of about ``PART_S``. A part with marks is known from them; for each other
  part there is one question, at its middle.

``count``  prints the number and seconds of the stretches, also by a plain ``PAN_DEG`` between the pans, and draws nothing.
``draw``   writes ten pictures a question into ``<out>/pictures/batch01`` ..: a small overview with both cameras' frames, the field at
           the moment in three pieces of half size, and what A and B show ``AROUND_S`` before, at and after the moment, never below half
           size. Which camera is A is drawn once a stretch; colour, thickness and which frame lies on top go by the letter.
           Names are random; the first batches hold every question with a mark and half as many without, and no batch has two questions
           of one stretch. ``private/list.csv`` says which is which and how much each
           picture is shrunk, ``private/key.csv`` what the mark says; no judge gets a path to ``private``. More than ``MOST`` stretches or
           questions are refused.
The answers are counted by ``apart_answers.py``.
``cases``  writes the places that a judge decided for one of the two versions as test cases (``case_table.py``), with the border of the picture
           that had the ball. Places at a person's mark are cases already.

The pictures show players: keep them and the lists out of the repository. Held-out games are refused.

Usage: run_cameras_apart.ps1 runs ``count`` and ``draw`` as a job.
"""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.holdout_args import add_holdout_args
from training.experiments.hare import run_version
from training.experiments.hare.apart_answers import RIGHT, SEED, batches, write_csv
from training.experiments.hare.common import (
    load_hare_holdout,
    refuse_role,
    sha256_bytes,
)
from training.experiments.hare.field_score import staged_frames

SCHEMA = "hare_cameras_apart/1"
PAN_DEG, LONG_S, SHORT_S, PART_S, AROUND_S, FREE_S = 25.0, 2.0, 1.0, 3.0, 0.5, 5.0
STEP = 4  # frames between two looks at whether the cameras are apart
MOST = (60, 160)  # stretches, questions
EDGE = 0.05  # of a picture's width: a mark closer to a frame's edge tests eyesight, not judgement
WIDE, SHOWN, PIECE = (
    1560,
    1200,
    1400,
)  # px: the overview, a view (more if that is under half size), a piece of the field
HALF = 0.5
FRAME = {
    "A": ((0, 255, 255), 3),
    "B": ((255, 128, 0), 3),
}  # yellow, blue; B is drawn last
QUESTION = """A fixed camera films a whole youth soccer field. Two views of it, A and B, are compared. For every question there are ten pictures:

- `NAME-0-field.jpg`: the whole field at the moment, very small, only to show where the views lie. The yellow frame is view A, the blue frame is view B.
- `NAME-1-left.jpg`, `NAME-1-middle.jpg`, `NAME-1-right.jpg`: the field at the same moment, larger, in three pieces that overlap a little, with the same frames.
- `NAME-2-A1.jpg`, `NAME-2-A2.jpg`, `NAME-2-A3.jpg`: what view A shows 0.5 s before the moment, at the moment, and 0.5 s after it.
- `NAME-3-B1.jpg`, `NAME-3-B2.jpg`, `NAME-3-B3.jpg`: the same for view B.

Question 1: at the moment itself, where is the ball the game is played with: in A, in B, in both, in neither, or can't you tell?
There can be more than one ball. A ball that lies still away from the players, or that a child, a substitute or another team plays with, is not the one. The ball is often tiny or hidden. Then use the players of both teams: where they run, where they look, where they crowd. Say "can't tell" only if neither the ball nor the players tell you.
Question 2: did you see the ball itself, or did you go by the players? Yes if you saw it, otherwise no.
Question 3: is play stopped at that moment (ball out, foul, substitution, celebration): yes, no, or can't you tell?

Which view is A was drawn at random: A and B are equally likely to be either view. Use only the pictures.

Answer with one line per question, in this form and nothing else:
NAME, <A | B | both | neither | can't tell>, <ball seen: yes | no>, <play stopped: yes | no | can't tell>, <one sentence why>
"""


def runs(apart, fps: float, play, join: float = LONG_S, least: float = LONG_S):
    """``(first, last + 1)`` of every stretch of play in which ``apart`` holds; short gaps are closed first."""
    out = []
    for first, last in play:
        on = np.asarray(apart[first:last], bool)
        edges = np.flatnonzero(np.diff(np.r_[False, on, False].astype(int)))
        found: list[list[int]] = []
        for a, b in edges.reshape(-1, 2):
            if found and a - found[-1][1] < join * fps:
                found[-1][1] = int(b)
            else:
                found.append([int(a), int(b)])
        out += [(first + a, first + b) for a, b in found if b - a >= least * fps]
    return out


def middle_outside(rendered, ours, theirs, first: int, last: int) -> np.ndarray:
    """For every frame, whether the middle of one camera's picture lies outside the other's. Looked at every ``STEP`` frames."""
    from training.cli.cohort_measure import clip_command, output_border  # noqa: PLC0415

    small = rendered.cfg.model_copy(update={"render_output_width": 192, "render_output_height": 108})  # fmt: skip
    kept, rendered.cfg = rendered.cfg, small
    out = np.zeros(len(ours), bool)
    try:
        for t in range(first, last, STEP):
            a, b = clip_command(ours[t]), clip_command(theirs[t])
            if np.hypot(a[0] - b[0], a[1] - b[1]) < 50:
                continue  # px of the source: the same place
            _, _, ax, ay = rendered.maps(a, t)
            _, _, bx, by = rendered.maps(b, t)
            row, col = ax.shape[0] // 2, ax.shape[1] // 2
            out[t : t + STEP] = any(
                cv2.pointPolygonTest(output_border(mx, my).reshape(-1, 1, 2), (float(px[row, col]), float(py[row, col])), False) < 0
                for mx, my, px, py in ((ax, ay, bx, by), (bx, by, ax, ay))
            )  # fmt: skip
    finally:
        rendered.cfg = kept
    return out


def parts(first: int, last: int, fps: float) -> list[tuple[int, int]]:
    n = max(1, round((last - first) / fps / PART_S))
    edges = [first + round(k * (last - first) / n) for k in range(n + 1)]
    return list(zip(edges, edges[1:], strict=False))


def clear_of_edges(rendered, commands, xy, t: int) -> bool:
    """Whether the ball's place lies away from the edge of every one of these pictures, inside or outside."""
    from training.cli.cohort_measure import clip_command, output_border  # noqa: PLC0415

    for command in commands:
        border = output_border(*rendered.maps(clip_command(command), t)[2:])
        away = cv2.pointPolygonTest(border.reshape(-1, 1, 2), xy, True)
        if abs(away) < EDGE * np.ptp(border[:, 0]):
            return False
    return True


def evenly(some: list[dict], wanted: int, rng: random.Random) -> list[dict]:
    """``wanted`` of them, in turn from each side and each thing a mark can say."""
    kinds: dict[tuple, list] = {}
    for q in rng.sample(some, len(some)):
        says = "ours" if q["truth"] == q["ours"] else q["truth"]
        kinds.setdefault((q["side"], says), []).append(q)
    out = []
    while len(out) < wanted and any(kinds.values()):
        for kind in sorted(kinds):
            if kinds[kind] and len(out) < wanted:
                out.append(kinds[kind].pop())
    return out


def seen_by(mark: dict, ours: str, theirs: str) -> str:
    """Whose picture has the ball at this mark, by the rows of ``game_table``."""
    a, b = (mark[f"{w}_in_picture"] == "1" for w in (ours, theirs))
    return "both" if a and b else ours if a else theirs if b else "neither"


def questions(apart: dict, marks: list[dict], fps, play, ours, theirs, also):
    """``(marked, unmarked, known)``: the questions, and the parts the marks already answer."""
    marked, unmarked, known, taken = [], [], [], []
    for way in (ours, *also):
        for first, last in runs(apart[way], fps, play):
            if way != ours and any(first < b + FREE_S * fps and last > a - FREE_S * fps for a, b in taken):  # fmt: skip
                continue  # the same place as one that is asked already
            taken.append((first, last))
            here = [m for m in marks if first <= int(m["frame"]) < last]
            base = {"ours": way, "first": first, "last": last}
            clear = [m for m in here if m["clear"][way]]
            if clear:
                m = min(clear, key=lambda m: (abs(int(m["frame"]) - (first + last) / 2), int(m["frame"])))  # fmt: skip
                marked.append(base | {"at": int(m["frame"]), "seconds": (last - first) / fps, "truth": seen_by(m, way, theirs), "in_play": m["in_play"], "side": m["side"]})  # fmt: skip
            if way != ours:
                continue
            for a, b in parts(first, last, fps):
                inside = [m for m in here if a <= int(m["frame"]) < b]
                part = base | {"at": (a + b) // 2, "seconds": (b - a) / fps}
                if inside:
                    most = Counter(seen_by(m, way, theirs) for m in inside)
                    part["truth"] = most.most_common(1)[0][0]
                    part["in_play"] = str(int(any(m["in_play"] == "1" for m in inside)))
                    known.append(part | {"marks": len(inside)})
                else:
                    unmarked.append(part | {"truth": "", "in_play": "", "side": ""})
    return marked, unmarked, known


def field_rows(polygon, height: int) -> tuple[int, int]:
    """The rows of the recording that hold the field, with room for a high ball and for people beside it."""
    ys = [y for _, y in polygon]
    return max(0, int(min(ys)) - 200), min(height, int(max(ys)) + 100)


def field(img: np.ndarray, borders: dict, rows, scale: float) -> np.ndarray:
    """The field with both frames; colour, thickness and which one is on top go by the letter."""
    top, bottom = rows
    small = cv2.resize(img[top:bottom], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)  # fmt: skip
    for name, (colour, thick) in FRAME.items():
        line = np.round((borders[name] - (0, top)) * scale).astype(np.int32)
        cv2.polylines(small, [line.reshape(-1, 1, 2)], True, colour, thick, cv2.LINE_AA)
    return small


def pieces(half: np.ndarray) -> dict[str, np.ndarray]:
    """Left, middle and right of the field at half size; together they leave nothing out."""
    wide = max(PIECE, -(-half.shape[1] // 3))
    last = max(0, half.shape[1] - wide)
    starts = {"left": 0, "middle": last // 2, "right": last}
    return {k: half[:, x : x + wide] for k, x in starts.items()}


def view(img: np.ndarray, map_x, map_y) -> tuple[np.ndarray, float]:
    """What the camera shows, and pixels of it for one of the recording along its middle row."""
    row = map_x[map_x.shape[0] // 2]
    across = float(row.max() - row.min())
    wide = min(max(SHOWN, int(np.ceil(HALF * across))), map_x.shape[1])
    shown = cv2.remap(img, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR)  # fmt: skip
    height = round(wide * shown.shape[0] / shown.shape[1])
    if wide / across < HALF:
        raise SystemExit("refused: a view is wider than half size allows")
    return cv2.resize(shown, (wide, height), interpolation=cv2.INTER_AREA), wide / across  # fmt: skip


def opened(a, held) -> list[dict]:
    """Every game with its paths, marks and the frames in which the cameras are apart."""
    from training.cli.cohort_measure import RenderedView  # noqa: PLC0415
    from training.experiments.hare.game_table import load  # noqa: PLC0415

    games = []
    for text in a.game:
        name, folder, paths, table, rows = text.split("=")
        gj = json.loads((Path(folder) / "game.json").read_bytes())
        if gj["game_id"] in held.games:
            raise SystemExit(f"refused: {gj['game_id']} is held out")
        refuse_role(gj["game_id"], "test")
        got = {w: load(Path(paths) / w) for w in (a.theirs, a.ours, *a.also)}
        if len({(g["source"], g["size"], len(g["camera"])) for g in got.values()}) != 1:
            raise SystemExit(f"refused: the paths of {name} are of different videos")
        with (Path(rows) / "marks.csv").open(newline="", encoding="utf-8") as f:
            marks = list(csv.DictReader(f))
        play = [tuple(p) for p in json.loads(Path(table).read_bytes())["play"]]
        rendered = RenderedView(got[a.ours]["polygon"], *got[a.ours]["size"])
        apart = {}
        for w in (a.ours, *a.also):
            apart[w] = np.zeros(len(got[w]["camera"]), bool)
            for first, last in play:
                apart[w] |= middle_outside(rendered, got[w]["camera"], got[a.theirs]["camera"], first, last)  # fmt: skip
            run_version.progress(f"{name}: {w} is compared")
        for m in marks:
            t, xy = int(m["frame"]), (float(m["ball_x"]), float(m["ball_y"]))
            m["clear"] = {
                w: not apart[w][t] or clear_of_edges(rendered, [got[w]["camera"][t], got[a.theirs]["camera"][t]], xy, t)
                for w in apart
            }  # fmt: skip
        games.append({"name": name, "folder": Path(folder), "json": gj, "paths": got, "fps": got[a.ours]["fps"]}
                     | {"marks": marks, "play": play, "view": rendered, "apart": apart})  # fmt: skip
    return games


def asked(games: list[dict], a) -> tuple[list[dict], list[dict]]:
    """The questions of all games in random order with their names, and the parts the marks answer."""
    some, known = [], []
    for g in games:
        marked, unmarked, parts_ = questions(g["apart"], g["marks"], g["fps"], g["play"], a.ours, a.theirs, a.also)  # fmt: skip
        some += [{"game": g["name"], "set": "marked"} | q for q in marked]
        some += [{"game": g["name"], "set": "unmarked"} | q for q in unmarked]
        known += [{"game": g["name"]} | q for q in parts_]
    rng = random.Random(SEED)
    own = [q for q in some if q["ours"] == a.ours]
    room = MOST[0] - len({(q["game"], q["first"]) for q in own})
    some = own + evenly([q for q in some if q["ours"] != a.ours], max(0, room), rng)  # fmt: skip
    letters: dict[tuple, list] = {}
    for q in some:
        key = (q["game"], q["ours"], q["first"])
        if key not in letters:
            letters[key] = rng.sample([q["ours"], a.theirs], 2)
        q["A"], q["B"] = letters[key]
    some = batches(some, rng)
    for q, name in zip(some, rng.sample(range(16**5, 16**6), len(some)), strict=True):
        q["id"] = f"{name:06x}"
    return some, known


def count(a) -> None:
    games = opened(a, load_hare_holdout(a))
    for g in games:
        fps, pan = g["fps"], {w: p["yaw"] for w, p in g["paths"].items()}

        def said(found, fps=fps):
            return {"stretches": len(found), "seconds": round(sum(q - p for p, q in found) / fps)}  # fmt: skip

        for w in (a.ours, *a.also):
            long = runs(g["apart"][w], fps, g["play"])
            least = runs(g["apart"][w], fps, g["play"], least=SHORT_S)
            pans = np.abs(pan[w] - pan[a.theirs]) > PAN_DEG
            print(json.dumps({"game": g["name"], "way": w, "middle outside": said(long)}
                             | {"of 1 to 2 s": said([r for r in least if r not in long])}
                             | {f"pan over {PAN_DEG:g} degrees": said(runs(pans, fps, g["play"], join=0))}
                             | {"with marks": sum(any(p <= int(m["frame"]) < q for m in g["marks"]) for p, q in long)}))  # fmt: skip
    some, known = asked(games, a)
    test = [q for q in some if q["set"] == "marked"]
    print(json.dumps({"questions": dict(Counter(q["set"] for q in some)), "stretches": len({(q["game"], q["ours"], q["first"]) for q in some})}))  # fmt: skip
    print(json.dumps({"the test": {w: dict(Counter(f"{q['side']}, {'in play' if q['in_play'] == '1' else 'stopped'}, ball in {q['truth'].replace(q['ours'], 'the other version')}" for q in test if q["ours"] == w)) for w in (a.ours, *a.also)}}))  # fmt: skip
    print(json.dumps({"seconds the marks answer": round(sum(q["seconds"] for q in known), 1), "seconds asked": round(sum(q["seconds"] for q in some if q["set"] == "unmarked"), 1)}))  # fmt: skip


def draw(a) -> None:
    from training.cli.cohort_measure import (  # noqa: PLC0415
        clip_command,
        output_border,
    )

    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version, held = run_version.capture(a), load_hare_holdout(a)
    games = opened(a, held)
    some, known = asked(games, a)
    found = len({(q["game"], q["ours"], q["first"]) for q in some})
    if found > MOST[0] or len(some) > MOST[1]:
        raise SystemExit(f"refused: {found} stretches, {len(some)} questions are more than agreed")  # fmt: skip
    a.out.mkdir(parents=True)
    a.stage.mkdir(parents=True, exist_ok=True)
    digests = {}

    def save(q, what, image):
        to = a.out / "pictures" / f"batch{q['batch']:02d}" / f"{q['id']}-{what}.jpg"
        to.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(to), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        digests[to.name] = sha256_bytes(to.read_bytes())

    for g in games:
        mine = [q for q in some if q["game"] == g["name"]]
        around = round(AROUND_S * g["fps"])
        at: dict[int, list] = {}
        for q in mine:
            for k, t in enumerate((q["at"] - around, q["at"], q["at"] + around)):
                at.setdefault(t, []).append((q, k))
        read = Counter()
        rotation = int(g["json"].get("video_rotation") or 0)
        polygon, (width, height) = (g["paths"][a.ours][k] for k in ("polygon", "size"))
        rows = field_rows(polygon, height)
        for t, img in staged_frames(g["folder"], g["json"]["segments"], set(at), rotation, a.stage):  # fmt: skip
            for q, k in at[t]:
                maps = {x: g["view"].maps(clip_command(g["paths"][q[x]]["camera"][t]), t)[2:] for x in "AB"}  # fmt: skip
                read[q["id"]] += 1
                for i, x in enumerate("AB", 2):
                    image, shrunk = view(img, *maps[x])
                    save(q, f"{i}-{x}{k + 1}", image)
                    q[f"shrunk_{x}"] = min(q.get(f"shrunk_{x}", 9.0), round(shrunk, 2))
                if k == 1:
                    lines = {x: output_border(*m) for x, m in maps.items()}
                    save(q, "0-field", field(img, lines, rows, WIDE / width))
                    for name, piece in pieces(field(img, lines, rows, HALF)).items():
                        save(q, f"1-{name}", piece)
                    q["shrunk_overview"], q["shrunk_pieces"] = round(WIDE / width, 2), HALF  # fmt: skip
        if set(read.values()) != {3} or len(read) != len(mine):
            raise SystemExit(f"refused: not every frame of {g['name']} was read")
        run_version.progress(f"{g['name']}: {len(mine)} questions")
    if a.require_clean:
        run_version.check_unchanged(version)
    private = a.out / "private"
    private.mkdir()
    columns = ("id", "set", "game", "batch", "ours", "first", "last", "at", "seconds", "A", "B", "shrunk_overview", "shrunk_pieces", "shrunk_A", "shrunk_B")  # fmt: skip
    write_csv(private / "list.csv", [{k: q[k] for k in columns} for q in some])
    write_csv(private / "key.csv", [{k: q[k] for k in ("id", "truth", "in_play", "side")} for q in some if q["set"] == "marked"])  # fmt: skip
    if known:
        write_csv(private / "known.csv", known)
    (a.out / "question.txt").write_text(QUESTION, encoding="utf-8")
    doc = {
        "schema": SCHEMA,
        "version": version,
        "paths": {g["name"]: {w: p["settings"] for w, p in g["paths"].items()} for g in games},
        "rule": {"long_s": LONG_S, "part_s": PART_S, "around_s": AROUND_S, "free_s": FREE_S, "step": STEP, "edge": EDGE, "right": RIGHT, "seed": SEED},
        "list_sha256": sha256_bytes((private / "list.csv").read_bytes()),
        "key_sha256": sha256_bytes((private / "key.csv").read_bytes()),
        "question_sha256": sha256_bytes(QUESTION.encode()),
        "pictures": dict(sorted(digests.items())),
    }  # fmt: skip
    (private / "draw.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({"stretches": found, "questions": dict(Counter(q["set"] for q in some))}))  # fmt: skip


def cases(a) -> None:
    """One row a judged place, for the list of test cases."""
    from training.cli.cohort_measure import (  # noqa: PLC0415
        RenderedView,
        clip_command,
        output_border,
    )
    from training.experiments.hare.game_table import load  # noqa: PLC0415

    with a.places.open(newline="", encoding="utf-8") as f:
        places = list(csv.DictReader(f))
    out = []
    for text in a.paths:
        name, folder = text.split("=")
        got = {w: load(Path(folder) / w) for w in (a.theirs, a.ours)}
        view = RenderedView(got[a.ours]["polygon"], *got[a.ours]["size"])
        fps = got[a.ours]["fps"]
        for p in places:
            if p["game"] != name or p["by"] != "judge" or p["answer"] not in got:
                continue
            t = int(p["at"])
            border = output_border(*view.maps(clip_command(got[p["answer"]]["camera"][t]), t)[2:])  # fmt: skip
            kind = "judged" if p["ball seen"] == "yes" else "judged-by-players"
            start, end = round(int(p["first"]) / fps, 1), round(int(p["last"]) / fps, 1)
            out.append(
                {"id": "", "game": name, "kind": kind, "start_s": start, "end_s": end, "frame": t}
                | {"must": "the middle of the picture lies inside the picture that had the ball"}
                | {"truth": "judged by an assistant that passed the test, in one moment", "had the ball": p["answer"]}
                | {"play stopped": p["stopped"], "seen": p["why"]}
                | {"picture": json.dumps(cv2.approxPolyDP(border.reshape(-1, 1, 2), 2.0, True).reshape(-1, 2).round().astype(int).tolist())}
            )  # fmt: skip
    called = dict(text.split("=") for text in a.called)
    if {p["game"] for p in places} != {text.split("=")[0] for text in a.paths}:
        raise SystemExit("refused: the places are of other games")
    for r in out:
        r["game"] = called.get(r["game"], r["game"])
        r["id"] = f"{r['game']}-{r['kind']}-{r['start_s']:07.1f}"
    write_csv(a.out, out)
    print(f"{len(out)} cases, {sum(r['kind'] == 'judged' for r in out)} with the ball itself seen")  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="what", required=True)
    c, d, k = (sub.add_parser(w) for w in ("count", "draw", "cases"))
    for p in (c, d):
        p.add_argument("--game", nargs="+", required=True, metavar="NAME=GAME_DIR=PATHS=TABLE=ROWS")  # fmt: skip
        p.add_argument("--ours", required=True)
        p.add_argument("--theirs", default="release")
        p.add_argument("--also", nargs="*", default=[])
        add_holdout_args(p)
    d.add_argument("--stage", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--require-clean", action="store_true")
    k.add_argument("--places", type=Path, required=True, help="places.csv of apart_answers score")  # fmt: skip
    k.add_argument("--paths", nargs="+", required=True, metavar="NAME=PATHS")
    k.add_argument("--called", nargs="+", default=[], metavar="NAME=NAME IN THE LIST")
    k.add_argument("--ours", required=True)
    k.add_argument("--theirs", default="release")
    k.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    {"count": count, "draw": draw, "cases": cases}[a.what](a)


if __name__ == "__main__":
    main()
