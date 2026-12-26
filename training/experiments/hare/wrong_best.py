"""At the marks where a hare's best find is not the ball, what is it on? And how much of each kind does it see in a frame?

Reads the scores of ``field_score`` (one folder of a model, finds at every mark), the ``marks.csv`` of each game for "in play", and the saved
players of the look nearest to the mark. No video is decoded and no model runs. It says what a training should be shown as "not the ball".

A find is on the first of these that holds: ``close by`` (nearer to the ball than ``CLOSE_PX`` but not on it), a player's ``feet``, ``body`` or
``head`` (``loss_causes.on_player``: the upper 30%, down to 75%, below), ``on the outline`` (within ``LINE_PX`` of it), ``beside the field``,
``open field``. Players are saved at every 4th frame, so a box may be up to 2 frames old; without a look so near the mark counts as ``no players``.
"Open field" also holds players the saved search missed, other balls and marks on the grass; these cannot be told apart here.

``best``: the best find of the whole field. ``best in one window``: of the finds within half a crop of the ball, which is what one crop centred on
it shows. ``finds of 0.3 or more``: all of them off the ball, for each mark, best finds of up to 1 for each 60 px.

``a ball by the second finder``: at how many of the wrong best finds, and at what share of all finds off the ball, that finder's saved finds of
the same look have one of ``THERE`` or more within ``WIDTHS`` ball widths (never under 6 px a width). These may be real balls: spare ones, or of
the next field. They must not be taught as "not the ball".

Usage: python -m training.experiments.hare.wrong_best --scores DIR --marks GAME_ID=marks.csv ... --players GAME_ID=rows.json[,rows.json] ...
       --fields GAME_ID=field_polygon.json ... --out table.json --require-clean
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from training.experiments.hare.arms_at_marks import WINDOW_PX, named, read_play
from training.experiments.hare.field_score import edge_px
from training.experiments.hare.loss_causes import on_player

THERE, WIDTHS = 0.2, 3.0
BALL_PX, CLOSE_PX, LINE_PX, SURE, LATE = 30.0, 60.0, 25.0, 0.3, 2
KINDS = ("close by", "feet", "body", "head", "on the outline", "beside the field", "open field", "no players")  # fmt: skip


def lies_on(find, ball, boxes, polygon) -> str:
    if math.dist(find[:2], ball) <= CLOSE_PX:
        return "close by"
    if boxes is None:
        return "no players"
    if part := on_player(find, boxes):
        return part
    edge = edge_px(polygon, find[:2])
    return "on the outline" if abs(edge) <= LINE_PX else "beside the field" if edge < 0 else "open field"  # fmt: skip


def apart(finds) -> list:
    """The better of two finds within ``CLOSE_PX`` of one another stays."""
    kept: list = []
    for f in sorted(finds, key=lambda f: -f[2]):
        if all(math.dist(f[:2], k[:2]) > CLOSE_PX for k in kept):
            kept.append(f)
    return kept


def judge(rows, play: dict, people: dict, polygon, near_y: float, second: dict, width) -> list[dict]:  # fmt: skip
    looks = np.array(sorted(people))
    out = []
    for r in rows:
        if not play.get(r["t"]):
            continue
        ball, finds = tuple(r["xy"]), sorted(r["hare"], key=lambda f: -f[2])
        at = int(looks[np.abs(looks - r["t"]).argmin()])
        boxes = people[at] if abs(at - r["t"]) <= LATE else None
        theirs = [f for f in second.get(at, []) if f[2] >= THERE] if boxes is not None else []  # fmt: skip

        def real(find, theirs=theirs):
            near = WIDTHS * max(width(find[:2]), 6.0)
            return any(math.dist(find[:2], f[:2]) <= near for f in theirs)

        off = [f for f in finds if math.dist(f[:2], ball) > BALL_PX]
        window = [f for f in finds if max(abs(f[0] - ball[0]), abs(f[1] - ball[1])) <= WINDOW_PX]  # fmt: skip
        row = {"side": "near" if ball[1] >= near_y else "far"}
        for name, some in (("best", finds), ("best in one window", window)):
            row[name] = "nothing" if not some else "the ball" if math.dist(some[0][:2], ball) <= BALL_PX else lies_on(some[0], ball, boxes, polygon)  # fmt: skip
        row["score"] = finds[0][2] if finds else None
        row["real"] = bool(finds) and real(finds[0])
        each = [(lies_on(f, ball, boxes, polygon), real(f)) for f in apart(f for f in off if f[2] >= SURE)]  # fmt: skip
        row["many"] = Counter(kind for kind, _ in each)
        row["many real"] = Counter(kind for kind, r in each if r)
        out.append(row)
    return out


def table(rows: list[dict]) -> dict:
    out = {}
    for side in ("near", "far"):
        mine = [r for r in rows if r["side"] == side]
        wrong = [r["score"] for r in mine if r["best"] not in ("the ball", "nothing")]
        many = sum((r["many"] for r in mine), Counter())
        real = sum((r["many real"] for r in mine), Counter())
        out[side] = {
            "marks in play": len(mine),
            "best": dict(Counter(r["best"] for r in mine).most_common()),
            "of them a ball by the second finder": dict(Counter(r["best"] for r in mine if r["real"]).most_common()),
            "best in one window": dict(Counter(r["best in one window"] for r in mine).most_common()),
            "median score of a wrong best find": round(float(np.median(wrong)), 2) if wrong else None,
            f"finds of {SURE:g} or more off the ball, for each mark": {k: round(many[k] / max(len(mine), 1), 2) for k in KINDS if many[k]},
            "share of these that are a ball by the second finder": {k: round(real[k] / many[k], 3) for k in KINDS if many[k]},
        }  # fmt: skip
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--marks", type=named, nargs="+", required=True)
    ap.add_argument("--players", nargs="+", required=True)
    ap.add_argument("--fields", type=named, nargs="+", required=True)
    ap.add_argument("--size", type=int, nargs=2, default=(7680, 2160))
    ap.add_argument("--near-y", type=float, default=1000.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    from training.experiments.hare import run_version  # noqa: PLC0415
    from training.experiments.hare.clip_path import join  # noqa: PLC0415
    from training.experiments.hare.path_score import ball_diameter  # noqa: PLC0415

    version = run_version.capture(a)
    marks, players = dict(a.marks), dict(p.split("=", 1) for p in a.players)
    total = json.loads((a.scores / "total.json").read_bytes())
    fields = dict(a.fields)
    if not set(total["games"]) == marks.keys() == players.keys() == fields.keys():
        raise SystemExit("refused: the scores, marks, players and fields are of different games")  # fmt: skip
    out, together = {}, []
    for game in total["games"]:
        doc = json.loads((a.scores / f"{game}.json").read_bytes())
        polygon = np.asarray(json.loads(fields[game].read_bytes())["polygon"], np.float32)  # fmt: skip
        second, people = join([Path(p) for p in players[game].split(",")])
        width = ball_diameter(polygon.tolist(), tuple(a.size))
        rows = judge(doc["rows"], read_play(marks[game]), people, polygon, a.near_y, second, width)  # fmt: skip
        together += rows
        out[game] = table(rows)
    doc = {"all games": table(together), "games": out, "version": version}
    if a.require_clean:
        run_version.check_unchanged(version)
    a.out.write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: v for k, v in doc.items() if k != "version"}, indent=1))


if __name__ == "__main__":
    main()
