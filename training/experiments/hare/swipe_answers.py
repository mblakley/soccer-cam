"""Turn the answers given on the swipe page into what a training set and the practice scores read.

Reads every set under ``--root`` that has answers, except the one kept for judging (``judged_spots.py``), with one spot or two in a picture and any number of games in a set,
and each game's own marks. For every game with answers it writes

- ``<game>.answers.json`` for ``review_picks checked --answers``: frames to leave out, spare balls, places that are
  not a ball, and places a person could not judge (``unsure``, which only replaces what the assistant said);
- ``<game>.balls.jsonl``, rows in the form of ``ball_labels.jsonl``, for ``"answers"`` in ``build_clips``' spec: places a
  person called the game ball in a frame without a mark. The game's own file is never written.

What an answer means:

- *the game ball is here*: agrees with the frame's mark, or is a new ball if there is none. If the frame's mark says
  something else the two are in dispute, and the frame is left out;
- *the other spot*, or *not a ball* with no other ball in the picture: not a ball, unless both spots lie on one ball;
- *spare ball*, or *both are balls*: a spare, never taught as "not a ball";
- *can't tell* or *neither* of two spots: the frame is left out. *Can't tell* of one spot says nothing about the
  frame's mark, unless it is the marked place itself.

``--doubtful`` also rewrites the list of marks that scores leave out (``doubtful_marks.json``, read by
``common.without_doubtful``): the frames left out here that have a ball mark. A held-out game is refused, because these
answers go into training.

Usage: python -m training.experiments.hare.swipe_answers --root BALL_PICK_DIR --game-dir DIR [DIR ...] --out FOLDER
           [--doubtful training/experiments/hare/doubtful_marks.json] --holdout training/holdouts/hare.json
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from training.data_prep.game_sidecars import label_verdicts, seg_offsets
from training.data_prep.holdout_args import add_holdout_args
from training.experiments.hare.common import JUDGED, load_hare_holdout, refuse_role
from training.experiments.hare.path_score import ball_diameter

SAME_PX = 12.0  # a small ball is marked no more exactly than this


def read_sets(root: Path) -> list[dict]:
    """Every answer of every set, with its item's spots; ``[{set, answer, item}]``. The set kept for judging is left out."""
    out = []
    for folder in sorted(p.parent for p in root.glob("*/labels.json")):
        if folder.name == json.loads(JUDGED.read_bytes())["set"]:
            print(f"left out, kept for judging: {folder.name}")
            continue
        items = json.loads((folder / "manifest.json").read_bytes())["items"]
        known = {i["id"]: i for i in items}
        for row in json.loads((folder / "labels.json").read_bytes()):
            item = known.get(row["item"])
            if item is None or any(row[k] != item[k] for k in ("game_id", "seg", "f")):
                raise SystemExit(f"refused: {folder.name} has no item {row['item']}")
            out.append({"set": folder.name, "answer": row, "item": item})
    return out


def meaning(answer: dict, item: dict, mark, width) -> tuple[list[dict], str]:
    """``([{use, xy}], what it came to)`` of one answer. ``mark`` is the frame's own verdict or None, and
    ``width(xy)`` a ball's diameter there in px."""

    def on_mark(xy) -> bool:
        return (
            mark is not None
            and mark[0] == "ball"
            and math.dist(xy, mark[1]) <= max(SAME_PX, width(xy) / 2)
        )

    said, two = answer["answer"], "b" in item
    spots = {k: item[k]["xy"] for k in ("a", "b") if k in item}
    if two and said in ("skip", "neither"):
        return [{"use": "leave_out"}], "unclear"
    if two and said in spots:
        ball, other = spots[said], spots["b" if said == "a" else "a"]
        if math.dist(ball, other) <= width(ball):
            rest = []  # two finds on one ball
        elif answer.get("other_is_ball"):
            rest = [{"use": "spare", "xy": other}]
        else:
            rest = [{"use": "not_ball", "xy": other}]
    elif not two and said == "ball":
        ball, rest = spots["a"], []
    elif not two and said in ("spare", "not_ball", "skip"):
        if on_mark(spots["a"]):
            return [{"use": "leave_out"}], "disputes the mark"
        if said == "spare":
            return [{"use": "spare", "xy": spots["a"]}], "spare"
        if said == "not_ball" and not answer.get("another_ball"):
            return [{"use": "not_ball", "xy": spots["a"]}], "not a ball"
        return [{"use": "unsure", "xy": spots["a"]}], "says nothing to learn"
    else:
        raise SystemExit(f"refused: unknown answer {said!r} to {item['id']}")
    if on_mark(ball):
        return rest, "agrees with the mark"
    if mark is None:
        return [{"use": "ball", "xy": ball}, *rest], "a new ball"
    keep = [r for r in rest if r["use"] == "spare"]
    return [{"use": "leave_out"}, *keep], "disputes the mark"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--game-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--doubtful", type=Path)
    add_holdout_args(ap)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    holdout = load_hare_holdout(a)
    given = read_sets(a.root)
    games = {}
    for folder in a.game_dir:
        gj = json.loads((folder / "game.json").read_bytes())
        games[gj["game_id"]] = (folder, gj)
    named = {g["item"]["game_id"] for g in given}
    if named - games.keys():
        raise SystemExit(f"refused: no --game-dir for {sorted(named - games.keys())}")
    out, doubtful, total = {}, {}, {}
    for gid in sorted(named):
        refuse_role(gid, "train", holdout.games)
        folder, gj = games[gid]
        size = (gj["segments"][0]["w"], gj["segments"][0]["h"])
        width, offsets = (
            ball_diameter(gj["field_polygon"], size),
            seg_offsets(gj["segments"]),
        )
        path = folder / "ball_labels.jsonl"
        marks = {
            k: (r["a"], r.get("p"))
            for k, r in (label_verdicts(path) if path.exists() else {}).items()
        }
        uses, balls, came, unsure = [], [], Counter(), []
        for g in (g for g in given if g["item"]["game_id"] == gid):
            item = g["item"]
            key = (item["seg"], int(item["f"]))
            place = {"game_id": gid, "seg": key[0], "f": key[1]}
            means, what = meaning(g["answer"], item, marks.get(key), width)
            came[what] += 1
            for m in means:
                if m["use"] == "ball":
                    row = {"seg": key[0], "f": key[1], "a": "ball", "p": m["xy"]}
                    row |= {"src": "human", "set": g["set"]}
                    balls.append(row | {"ts": g["answer"]["submitted_at"]})
                else:
                    uses.append(place | m)
                if m["use"] == "leave_out" and marks.get(key, ("",))[0] == "ball":
                    unsure.append([*key, offsets[key[0]] + key[1]])
        out[gid] = (uses, balls)
        if unsure:
            doubtful[gid] = sorted(unsure, key=lambda r: r[2])
        total[gid] = {
            "answers": sum(came.values()),
            **dict(sorted(came.items())),
            "written": dict(Counter(u["use"] for u in uses) + Counter(ball=len(balls))),
        }
    a.out.mkdir(parents=True)
    for gid, (uses, balls) in out.items():
        (a.out / f"{gid}.answers.json").write_text(json.dumps(uses, indent=1))
        if balls:
            text = "".join(json.dumps(r) + "\n" for r in balls)
            (a.out / f"{gid}.balls.jsonl").write_text(text)
    (a.out / "summary.json").write_text(json.dumps(total, indent=1))
    if a.doubtful:
        a.doubtful.write_text(json.dumps(doubtful, indent=1) + "\n", newline="\n")
    print(json.dumps(total, indent=1))
    print(
        f"{len(given)} answers; {sum(map(len, doubtful.values()))} doubtful ball marks"
    )


if __name__ == "__main__":
    main()
