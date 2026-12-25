"""Pictures for a person to check before the hare trains on them.

``wrong`` cuts the hare's strongest wrong finds out of a ``field_score`` result, one per place, into
numbered contact sheets. ``swipe`` builds a set for the labelling server's ball-pick page from stored
training windows: the marked spot against another spot, unnamed. ``ask`` builds one for the same page
from a ``field_score`` result: each wrong find that outranked the ball, to be named one by one.
``moments`` builds the same kind of set from a finished track (a ``clip_path`` folder of a whole game with the
``sightings.json`` of ``path_score``): the places it jumped to although no ball can fly that fast, and the last
place before it lost the ball for more than a second, half of each, drawn by chance over the whole game.
``checked`` writes down what the person decided, in the form ``build_clips`` reads. All refuse held
games, because what a person checks here goes into training. The pictures show players: keep them out
of the repository.

Usage: python -m training.experiments.hare.review_picks wrong --score score.json --game-dir DIR
           --stage DIR --out DIR --holdout training/holdouts/hare.json
       python -m training.experiments.hare.review_picks swipe --rows rows.json --data DIR
           --out DIR --title TEXT --holdout training/holdouts/hare.json
       python -m training.experiments.hare.review_picks ask --score score.json --game-dir DIR
           --stage DIR --out DIR --title TEXT --holdout training/holdouts/hare.json
       python -m training.experiments.hare.review_picks moments --track DIR --game-dir DIR
           --stage DIR --out DIR --title TEXT [--count 50] --holdout training/holdouts/hare.json
       python -m training.experiments.hare.review_picks checked --game-dir DIR --out FILE
           [--places places.json --except w001 ...] [--answers answers.json] [--picks labels.json]
           [--asked manifest.json --screened k001 ...]
           --holdout training/holdouts/hare.json
"""

import argparse
import json
import math
import random
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.game_sidecars import seg_offsets
from training.data_prep.holdout_args import add_holdout_args
from training.experiments.hare.common import (
    load_hare_holdout,
    refuse_role,
    sha256_bytes,
)
from training.experiments.hare.field_score import SCHEMA, edge_px, staged_frames

SIDE = 192  # source px of one picture
TILE = 230
COLUMNS, LINES = 8, 5
MOTION = tuple(
    range(-8, 9, 2)
)  # frames shown around the asked one, so that it can be played
LOST_S, APART_S = (
    1.0,
    2.0,
)  # a longer wait is a loss; two asked places are this far apart


def wrong_places(rows, polygon, score: float, clear: float, same: float) -> list[dict]:
    """Finds at least ``clear`` px from the mark, one per place, those above the ball first."""
    finds = []
    for r in rows:
        ball = max(
            (p[2] for p in r["hare"] if math.dist(p[:2], r["xy"]) <= clear), default=0
        )
        for x, y, s in r["hare"]:
            if s >= score and math.dist((x, y), r["xy"]) > clear:
                finds.append(
                    {"t": r["t"], "xy": [x, y], "score": s, "above_ball": s > ball}
                )
    places: list[dict] = []
    for f in sorted(finds, key=lambda f: (-f["above_ball"], -f["score"], f["t"])):
        for p in places:
            if math.dist(p["xy"], f["xy"]) < same:
                p["also"].append(f["t"])
                break
        else:
            places.append(f | {"also": [], "edge": round(edge_px(polygon, f["xy"]))})
    for n, p in enumerate(places, 1):
        p["id"] = f"w{n:03d}"
    return places


def corner(xy, width, height, side=SIDE) -> tuple[int, int]:
    x, y = (
        int(np.clip(v - side / 2, 0, n - side))
        for v, n in zip(xy, (width, height), strict=True)
    )
    return x, y


def draw_sheets(places, pictures, size, out: Path) -> list[Path]:
    paths = []
    per = COLUMNS * LINES
    for first in range(0, len(places), per):
        sheet = np.zeros((LINES * (TILE + 22), COLUMNS * TILE, 3), np.uint8)
        for i, p in enumerate(places[first : first + per]):
            row, col = divmod(i, COLUMNS)
            top, left = row * (TILE + 22) + 22, col * TILE
            tile = cv2.resize(
                pictures[p["id"]], (TILE, TILE), interpolation=cv2.INTER_CUBIC
            )
            x0, y0 = corner(p["xy"], *size)
            x, y = (
                int((v - o) / SIDE * TILE)
                for v, o in zip(p["xy"], (x0, y0), strict=True)
            )
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                cv2.line(tile, (x + 18 * dx, y + 18 * dy), (x + 32 * dx, y + 32 * dy), (0, 235, 255), 2)  # fmt: skip
            sheet[top : top + TILE, left : left + TILE] = tile
            text = f"{p['id']} {p['score']:.2f}{' *' if p['above_ball'] else ''} +{len(p['also'])}"
            cv2.putText(sheet, text, (left + 3, top - 6), 0, 0.45, (255, 255, 255), 1)
        path = out / f"wrong-{first // per + 1}.jpg"
        cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths.append(path)
    return paths


def wrong_finds(a, holdout) -> tuple[dict, dict, list[dict]]:
    """The score file, its game and the wrong finds in it, refusing a held or another game."""
    doc = json.loads(a.score.read_bytes())
    gj = json.loads((a.game_dir / "game.json").read_bytes())
    if doc.get("schema") != SCHEMA or doc["game_id"] != gj["game_id"]:
        raise SystemExit("refused: the score file is not for this game")
    refuse_role(gj["game_id"], "train", holdout.games)
    polygon = np.asarray(gj["field_polygon"], np.float32)
    return doc, gj, wrong_places(doc["rows"], polygon, a.min_score, 60, 40)


def cut_pictures(a, gj, places, steps=(0,)) -> tuple[dict, tuple[int, int]]:
    """``{(place id, step): picture}`` around each place, for the steps inside its own clip, and the
    frame size."""
    segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    size = segments[0]["w"], segments[0]["h"]
    spans = [(int(s["global_offset"]), int(s["frames"])) for s in segments]
    wanted: dict[int, list] = {}
    for p in places:
        lo, n = next(s for s in spans if s[0] <= p["t"] < s[0] + s[1])
        for k in steps:
            if lo <= p["t"] + k < lo + n:
                wanted.setdefault(p["t"] + k, []).append((p, k))
    a.stage.mkdir(parents=True, exist_ok=True)
    rotation = int(gj.get("video_rotation", 0) or 0)
    pictures = {}
    for t, img in staged_frames(a.game_dir, segments, set(wanted), rotation, a.stage):
        for p, k in wanted[t]:
            x0, y0 = corner(p["xy"], *size)
            pictures[p["id"], k] = img[y0 : y0 + SIDE, x0 : x0 + SIDE].copy()
    if len(pictures) != sum(map(len, wanted.values())):
        raise SystemExit("refused: some frames could not be decoded")
    return pictures, size


def wrong(a, holdout):
    doc, gj, places = wrong_finds(a, holdout)
    a.out.mkdir(parents=True)
    cut, size = cut_pictures(a, gj, places)
    pictures = {name: picture for (name, _), picture in cut.items()}
    sheets = draw_sheets(places, pictures, size, a.out)
    record = {
        "game_id": gj["game_id"],
        "onnx_sha256": doc["onnx_sha256"],
        "side": SIDE,
        "places": places,
    }
    (a.out / "places.json").write_text(json.dumps(record, indent=1))
    print(f"{len(places)} places on {len(sheets)} sheets in {a.out}")


def swipe_item(n: int, r: dict, window: np.lib.npyio.NpzFile, images: Path) -> dict:
    """One ball-pick item: nine frames of the window cut around both spots."""
    wx, wy = r["window"]
    store = cv2.imdecode(window["f0"], cv2.IMREAD_COLOR).shape[0]
    (first, a), (second, b) = sorted(
        (("human", r["marked"]), ("detector", r["other"])), key=lambda s: s[1][0]
    )
    apart = max(abs(a[0] - b[0]), abs(a[1] - b[1]))
    side = int(min(store, max(SIDE, 2 * apart)))
    x0, y0 = (
        int(min(max((p + q) / 2 - side / 2, w), w + store - side))
        for p, q, w in zip(a, b, (wx, wy), strict=True)
    )

    def spot(origin, xy):
        at = [round((xy[0] - x0) / side, 4), round((xy[1] - y0) / side, 4)]
        if not all(0 <= v <= 1 for v in at):
            raise SystemExit(f"refused: {r['id']} has a spot outside its window")
        return {"at": at, "xy": [round(v, 1) for v in xy], "origin": origin}

    item = {
        "id": f"k{n:03d}",
        "caption": r["game_id"].split("__")[1].replace("_", " "),
        "images": [f"k{n:03d}-{k}.jpg" for k in range(9)],
        "center": 4,
        "a": spot(first, a),
        "b": spot(second, b),
        "case": r["id"],
        **{k: r[k] for k in ("game_id", "seg", "f", "npz_sha256")},
    }
    for k, name in enumerate(item["images"]):
        img = cv2.imdecode(window[f"f{k}"], cv2.IMREAD_COLOR)
        cut = img[y0 - wy : y0 - wy + side, x0 - wx : x0 - wx + side]
        cut = cv2.resize(cut, (768, 768), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(images / name), cut, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return item


def swipe(a, holdout):
    rows = json.loads(a.rows.read_bytes())
    for r in rows:
        refuse_role(r["game_id"], "train", holdout.games)
    random.Random(a.seed).shuffle(rows)
    images = a.out / "images"
    images.mkdir(parents=True)
    items = []
    for n, r in enumerate(rows, 1):
        path = a.data / f"{r['id']}.npz"
        if sha256_bytes(path.read_bytes()) != r["npz_sha256"]:
            raise SystemExit(f"refused: {path.name} changed since it was picked")
        with np.load(path, allow_pickle=False) as window:
            items.append(swipe_item(n, r, window, images))
    doc = {"title": a.title, "items": items}
    (a.out / "manifest.json").write_text(json.dumps(doc, indent=1))
    print(f"{len(items)} items in {a.out}")


def ask(a, holdout):
    """One item per wrong find that outranked the ball, strongest first."""
    doc, gj, places = wrong_finds(a, holdout)
    places = [p for p in places if p["above_ball"]]
    write_items(a, gj, places, {"onnx_sha256": doc["onnx_sha256"]})


def track_moments(seen, fps, diameter, count, seed) -> list[dict]:
    """Up to ``count`` places where a track went wrong, at least ``APART_S`` apart, in order of time."""
    from training.experiments.hare.path_score import reachable  # noqa: PLC0415

    jumps, losses = [], []
    for a, b in pairwise(sorted(seen, key=lambda s: s["frame"])):
        seconds = (b["frame"] - a["frame"]) / fps
        if seconds > LOST_S:
            losses.append({"t": a["frame"], "xy": a["xy"], "why": "lost after"})
        elif not reachable(a["xy"], b["xy"], seconds, diameter):
            jumps.append({"t": b["frame"], "xy": b["xy"], "why": "jumped to"})
    rng = random.Random(seed)
    rng.shuffle(jumps)
    rng.shuffle(losses)
    chosen: list[dict] = []

    def take(places, most):
        for p in places:
            if len(chosen) >= most:
                return
            if all(abs(p["t"] - o["t"]) >= APART_S * fps for o in chosen):
                chosen.append(p)

    take(jumps, count // 2)
    take(losses, count)
    take(jumps, count)  # when there are too few losses
    chosen.sort(key=lambda p: p["t"])
    return [p | {"id": f"m{i:03d}"} for i, p in enumerate(chosen, 1)]


def moments(a, holdout):
    """One item per place where the track jumped or was about to lose the ball."""
    from training.experiments.hare.path_score import ball_diameter  # noqa: PLC0415

    gj = json.loads((a.game_dir / "game.json").read_bytes())
    refuse_role(gj["game_id"], "train", holdout.games)
    receipt = json.loads((a.track / "cpu-receipt.json").read_bytes())
    if receipt["source_sha256"] != gj["game_id"]:
        raise SystemExit("refused: the track is not of this game")
    seen = json.loads((a.track / "sightings.json").read_bytes())
    size = receipt["source_width"], receipt["source_height"]
    fps = receipt["frame_count"] / receipt["source_seconds"]
    diameter = ball_diameter(gj["field_polygon"], size)
    places = track_moments(seen, fps, diameter, a.count, a.seed)
    if not places:
        raise SystemExit("refused: this track never jumps and never waits")
    write_items(a, gj, places, {"track": receipt["version"]})


def write_items(a, gj, places, source: dict):
    """The set's pictures and manifest: one spot to name per place."""
    pictures, size = cut_pictures(a, gj, places, MOTION)
    offsets = seg_offsets(gj["segments"])
    images = a.out / "images"
    images.mkdir(parents=True)
    items = []
    for n, p in enumerate(places, 1):
        seg = max((s for s in offsets if offsets[s] <= p["t"]), key=offsets.get)
        x0, y0 = corner(p["xy"], *size)
        steps = [k for k in MOTION if (p["id"], k) in pictures]
        item = {
            "id": f"k{n:03d}",
            "caption": gj["game_id"].split("__")[1].replace("_", " "),
            "images": [f"k{n:03d}-{i}.jpg" for i in range(len(steps))],
            "center": steps.index(0),
            "a": {
                "at": [
                    round((v - o) / SIDE, 4)
                    for v, o in zip(p["xy"], (x0, y0), strict=True)
                ],
                "xy": [round(v, 1) for v in p["xy"]],
                "origin": "detector",
            },
            "case": p["id"],
            "game_id": gj["game_id"],
            "seg": seg,
            "f": p["t"] - offsets[seg],
        } | ({"why": p["why"]} if "why" in p else {})
        for name, k in zip(item["images"], steps, strict=True):
            big = cv2.resize(
                pictures[p["id"], k], (768, 768), interpolation=cv2.INTER_CUBIC
            )
            cv2.imwrite(str(images / name), big, [cv2.IMWRITE_JPEG_QUALITY, 88])
        items.append(item)
    record = {"title": a.title, "side": SIDE} | source
    (a.out / "manifest.json").write_text(
        json.dumps(record | {"items": items}, indent=1)
    )
    print(f"{len(items)} items in {a.out}")


def checked(a, holdout):
    """Every place on the sheets is "not a ball" except the ones named; answers add skipped frames
    (``"use": "leave_out"``), spare balls (``"use": "spare"``, with ``xy``) and places that are not a ball
    (``"use": "not_ball"``) or could not be judged (``"unsure"``), as ``swipe_answers`` writes them. ``--picks`` is the
    ``labels.json`` of an ``ask`` set: "not a ball" counts when no other ball is in the picture, and
    "game ball" leaves the frame out, because its mark is somewhere else. ``--screened`` names items of
    an ``ask`` set (``--asked`` is its manifest) that an AI assistant, not a person, looked at and
    found plainly not a ball. They are written with ``"by": "assistant"``, become samples with their
    own label, and give way to any answer a person gave to the same item."""
    raw = (a.game_dir / "game.json").read_bytes()
    gj = json.loads(raw)
    gid = gj["game_id"]
    refuse_role(gid, "train", holdout.games)
    offsets = seg_offsets(gj["segments"])
    places, side = [], SIDE
    if a.places:
        doc = json.loads(a.places.read_bytes())
        if doc["game_id"] != gid:
            raise SystemExit("refused: the places are not from this game")
        places, side = doc["places"], doc["side"]
    unknown = set(a.keep_out) - {p["id"] for p in places}
    if unknown:
        raise SystemExit(f"refused: no such place: {sorted(unknown)}")
    leave_out, spare, named, answered = set(), [], [], set()
    for r in json.loads(a.answers.read_bytes()) if a.answers else []:
        if r["game_id"] != gid:
            continue
        t = offsets[r["seg"]] + int(r["f"])
        if r["use"] == "leave_out":
            leave_out.add(t)
        elif r["use"] == "spare":
            spare.append({"t": t, "x": r["xy"][0], "y": r["xy"][1]})
        elif r["use"] == "not_ball":
            named.append({"t": t, "x": r["xy"][0], "y": r["xy"][1]})
        elif r["use"] != "unsure":
            raise SystemExit(f"refused: unknown use {r['use']!r}")
        if "xy" in r:  # a person's answer replaces what the assistant said of the place
            answered.add((t, *r["xy"]))
    for r in json.loads(a.picks.read_bytes()) if a.picks else []:
        if r["game_id"] != gid or "spot" not in r:
            raise SystemExit(
                "refused: the picks are not one-spot answers for this game"
            )
        at = {"t": offsets[r["seg"]] + int(r["f"]), "x": r["spot"][0], "y": r["spot"][1]}  # fmt: skip
        answered.add((at["t"], at["x"], at["y"]))
        if r["answer"] == "not_ball" and not r["another_ball"]:
            named.append(at)
        elif r["answer"] == "spare":
            spare.append(at)
        elif r["answer"] == "ball":
            leave_out.add(at["t"])
    if bool(a.asked) != bool(a.screened):
        raise SystemExit("refused: --asked and --screened go together")
    if a.asked:
        asked = json.loads(a.asked.read_bytes())
        items = {i["id"]: i for i in asked["items"]}
        unknown = set(a.screened) - set(items)
        if unknown:
            raise SystemExit(f"refused: no such item: {sorted(unknown)}")
        if asked["side"] != side or {i["game_id"] for i in items.values()} != {gid}:
            raise SystemExit("refused: the asked set is not this game's")
        for i in (items[k] for k in sorted(set(a.screened))):
            x, y = i["a"]["xy"]
            t = offsets[i["seg"]] + int(i["f"])
            if (t, x, y) not in answered:
                named.append({"t": t, "x": x, "y": y, "by": "assistant"})
    record = {
        "schema": "hare_checked/1",
        "game": gid,
        "game_json_sha256": sha256_bytes(raw),
        "side": side,
        "not_ball": [
            {"t": p["t"], "x": p["xy"][0], "y": p["xy"][1]}
            for p in places
            if p["id"] not in a.keep_out
        ]
        + named,
        "leave_out": sorted(leave_out),
        "spare": spare,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(record, indent=1))
    print(
        f"{gid}: {len(record['not_ball'])} not a ball "
        f"({sum('by' in p for p in named)} by the assistant), {len(leave_out)} frames left out, "
        f"{len(spare)} spare balls"
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("wrong")
    w.add_argument("--score", type=Path, required=True)
    w.add_argument("--game-dir", type=Path, required=True)
    w.add_argument("--stage", type=Path, required=True)
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--min-score", type=float, default=0.5)
    add_holdout_args(w)
    s = sub.add_parser("swipe")
    s.add_argument("--rows", type=Path, required=True)
    s.add_argument("--data", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--title", required=True)
    s.add_argument("--seed", type=int, default=20261223)
    add_holdout_args(s)
    k = sub.add_parser("ask")
    k.add_argument("--score", type=Path, required=True)
    k.add_argument("--game-dir", type=Path, required=True)
    k.add_argument("--stage", type=Path, required=True)
    k.add_argument("--out", type=Path, required=True)
    k.add_argument("--title", required=True)
    k.add_argument("--min-score", type=float, default=0.5)
    add_holdout_args(k)
    m = sub.add_parser("moments")
    m.add_argument("--track", type=Path, required=True)
    m.add_argument("--game-dir", type=Path, required=True)
    m.add_argument("--stage", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--title", required=True)
    m.add_argument("--count", type=int, default=50)
    m.add_argument("--seed", type=int, default=20261224)
    add_holdout_args(m)
    c = sub.add_parser("checked")
    c.add_argument("--game-dir", type=Path, required=True)
    c.add_argument("--places", type=Path)
    c.add_argument("--except", dest="keep_out", nargs="*", default=[])
    c.add_argument("--answers", type=Path)
    c.add_argument("--picks", type=Path)
    c.add_argument("--asked", type=Path)
    c.add_argument("--screened", nargs="*", default=[])
    c.add_argument("--out", type=Path, required=True)
    add_holdout_args(c)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    steps = {"wrong": wrong, "swipe": swipe, "ask": ask, "checked": checked}
    steps["moments"] = moments
    steps[a.cmd](a, load_hare_holdout(a))


if __name__ == "__main__":
    main()
