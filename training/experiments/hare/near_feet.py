"""A swipe set of the ball at a player's feet near the camera, where the hare is wrong or unsure.

Marks people made are few, and the sets asked so far come from them. This looks at new moments of games the
hare may train on. A saved file of another finder (the reference detector) says where the ball probably is:
near the camera, on the field, at the feet of a player. There the hare searches the near part of the field.
A moment is asked when its best find is somewhere else, when it is weak (``WEAK``), or when another find
comes close to it (``RIVAL`` times its score). If both finders' spots fit in one picture, both are shown,
without saying whose they are, so that one swipe names a ball and something that looks like it. Otherwise
the reference's spot alone is asked. Nothing is taken as true before a person has answered.

Moments near a human mark are left out, and two moments are at least ``APART_S`` apart. The games are
drawn from in turn. Held games are refused, because the answers go into training. The pictures show
players: keep them out of the repository.

Usage: python -m training.experiments.hare.near_feet --game-dir DIR [DIR ...] --run RUN_DIR
       --person-model FILE --person-sha256 HEX --stage DIR --out DIR --title TEXT [--count 100]
       --holdout training/holdouts/hare.json --require-clean
"""

import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.game_sidecars import label_verdicts, seg_offsets
from training.data_prep.holdout_args import add_holdout_args
from training.experiments.hare import run_version
from training.experiments.hare.common import (
    active_ranges,
    load_hare_holdout,
    refuse_role,
    sha256_bytes,
)
from training.experiments.hare.field_score import (
    edge_px,
    load_model,
    ranked,
    search_grid,
    staged_frames,
)
from training.experiments.hare.follow import FrameStore, HareModel
from training.experiments.hare.review_picks import MOTION, SIDE

REFERENCE = "autocam_detections.jsonl"
NEAR_Y, SAME_PX = 1000, 30
LIKELY, WEAK, RIVAL = 0.4, 0.6, 0.75
APART_S, SHOWN = 3.0, 768
WIDEST = 640  # source px of the widest picture: two spots further apart are not shown together


def at_feet(xy, boxes) -> bool:
    """In the lowest third of a player's box, or up to a fifth of its height below or beside it."""
    for x1, y1, x2, y2 in boxes:
        high = y2 - y1
        if (
            x1 - high / 5 <= xy[0] <= x2 + high / 5
            and y2 - high / 3 <= xy[1] <= y2 + high / 5
        ):
            return True
    return False


def likely_moments(path, gj, taken, fps: float) -> list[dict]:
    """Frames of the halves whose best reference find is near the camera and on the field."""
    offsets, halves = seg_offsets(gj["segments"]), active_ranges(gj)
    outline = np.asarray(gj["field_polygon"], np.float32)
    best: dict[int, tuple] = {}
    with Path(path).open(encoding="utf-8") as rows:
        for line in rows:
            r = json.loads(line)
            if "x" not in r or r.get("seg") not in offsets:
                continue
            t = offsets[r["seg"]] + int(r["f"])
            if r["conf"] > best.get(t, (0, 0, 0))[2]:
                best[t] = (float(r["x"]), float(r["y"]), float(r["conf"]))
    taken = np.array(sorted(taken) or [-(10**9)])
    return [
        {"t": t, "ref": p}
        for t, p in sorted(best.items())
        if p[2] >= LIKELY
        and p[1] >= NEAR_Y
        and edge_px(outline, p) >= 0
        and any(a <= t < b for a, b in halves)
        and np.abs(taken - t).min() >= APART_S * fps
    ]


def spread(moments, gj, fps: float, segments: int, count: int, rng) -> list[dict]:
    """Up to ``count`` moments of ``segments`` recordings, ``APART_S`` apart, drawn by chance."""
    offsets = seg_offsets(gj["segments"])
    by_segment: dict[str, list] = {}
    for m in moments:
        seg = max((s for s in offsets if offsets[s] <= m["t"]), key=offsets.get)
        by_segment.setdefault(seg, []).append(m | {"seg": seg, "f": m["t"] - offsets[seg]})  # fmt: skip
    names = sorted(by_segment)
    names = rng.sample(names, min(segments, len(names)))
    pool = [m for s in names for m in by_segment[s]]
    rng.shuffle(pool)
    chosen: list[dict] = []
    for m in pool:
        if len(chosen) == count:
            break
        if all(abs(m["t"] - o["t"]) >= APART_S * fps for o in chosen):
            chosen.append(m)
    return sorted(chosen, key=lambda m: m["t"])


def question(ref, finds) -> dict | None:
    """The spots to ask about, or None when the hare is sure and agrees with the reference."""
    if not finds:
        return {"why": "nothing found", "spots": [("reference", ref)]}
    best, *others = finds
    if math.dist(best[:2], ref[:2]) > SAME_PX:
        wide = max(abs(best[0] - ref[0]), abs(best[1] - ref[1]))
        both = 2 * wide <= WIDEST
        spots = [("reference", ref)] + ([("hare", best)] if both else [])
        return {"why": "another place", "spots": spots}
    if best[2] < WEAK:
        return {"why": "weak", "spots": [("reference", ref)]}
    if others and others[0][2] >= RIVAL * best[2]:
        return {"why": "a rival", "spots": [("reference", ref)]}
    return None


def window(spots, width: int, height: int) -> tuple[int, int, int]:
    """Left, top and side of a square picture that holds the spots with room around them."""
    xs, ys = [s[1][0] for s in spots], [s[1][1] for s in spots]
    side = int(max(SIDE, 2 * max(max(xs) - min(xs), max(ys) - min(ys))))
    x0 = round((min(xs) + max(xs)) / 2 - side / 2)
    y0 = round((min(ys) + max(ys)) / 2 - side / 2)
    return min(max(x0, 0), width - side), min(max(y0, 0), height - side), side


def look(a, gj, folder, moments, model, players) -> list[dict]:
    """Ask the hare at each moment; keep those worth asking, with their pictures."""
    from video_grouper.inference.phase_detector import persons  # noqa: PLC0415

    segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    size = segments[0]["w"], segments[0]["h"]
    outline = np.asarray(gj["field_polygon"], np.float32)
    grid = [
        c
        for c in search_grid(*size, model.spec["crop"], outline, 100)
        if c[1] >= NEAR_Y - model.spec["crop"] // 2
    ]
    rotation = model.video_rotation = int(gj.get("video_rotation", 0) or 0)
    wanted = {m["t"] + k for m in moments for k in MOTION}
    todo, kept = {m["t"]: m for m in moments}, []
    for g, img in staged_frames(folder, segments, wanted, rotation, a.stage):
        model.add(g, img)
        m = todo.get(g - max(MOTION))
        if m is None or any(m["t"] + k not in model.frames for k in MOTION):
            continue  # too close to the end of what is held
        now = model.frames[m["t"]]
        if not at_feet(m["ref"], persons(now, players)):
            continue
        peaks = []
        for x, y, *_ in grid:
            model(m["t"], (x, y))
            peaks += [p for p in model.last_candidate_peaks if p[2] >= 0.2]
        finds = [f for f in ranked(peaks, outline, 100) if f[1] >= NEAR_Y and edge_px(outline, f) >= 0]  # fmt: skip
        ask = question(m["ref"], finds)
        run_version.progress(f"{gj['game_id']}: frame {g}, {len(kept)} kept")
        if ask is None:
            continue
        x0, y0, side = window(ask["spots"], *size)
        views = [
            cv2.resize(
                model.frames[m["t"] + k][y0 : y0 + side, x0 : x0 + side],
                (SHOWN, SHOWN),
                interpolation=cv2.INTER_CUBIC,
            )
            for k in MOTION
        ]
        spots = [
            {
                "at": [round((xy[0] - x0) / side, 4), round((xy[1] - y0) / side, 4)],
                "xy": [round(v, 1) for v in xy[:2]],
                "origin": who,
                "score": round(float(xy[2]), 3),
            }
            for who, xy in sorted(ask["spots"], key=lambda s: s[1][0])
        ]
        kept.append(
            {"game_id": gj["game_id"], "seg": m["seg"], "f": m["f"], "why": ask["why"]}
            | {"side": side, "spots": spots, "views": views}
        )
    return kept


def in_turn(games: list[list], count: int, rng) -> list:
    """Up to ``count`` rows, one from each game in turn, each game's two-spot rows first."""
    for rows in games:
        rng.shuffle(rows)
        rows.sort(key=lambda r: -len(r["spots"]))
    out = []
    while len(out) < count and any(games):
        out += [rows.pop(0) for rows in games if rows]
    out = out[:count]
    rng.shuffle(out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--person-model", type=Path, required=True)
    ap.add_argument("--person-sha256", required=True)
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--segments", type=int, default=5, help="recordings read of each game")  # fmt: skip
    ap.add_argument("--looks", type=int, default=100, help="moments tried in each game")
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--provider", default="CUDAExecutionProvider")
    ap.add_argument("--require-clean", action="store_true")
    add_holdout_args(ap)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    holdout, docs = load_hare_holdout(a), []
    for folder in a.game_dir:  # all of them before any work is done
        gj = json.loads((folder / "game.json").read_bytes())
        refuse_role(gj["game_id"], "train", holdout.games)
        if gj.get("video_rotation"):
            raise SystemExit("refused: reference finds of a rotated game are unchecked")
        docs.append((folder, gj))
    version = run_version.capture(a)
    if sha256_bytes(a.person_model.read_bytes()) != a.person_sha256.lower():
        raise SystemExit("refused: another player model")
    import onnxruntime as ort  # noqa: PLC0415

    session, digest = load_model(a)
    players = ort.InferenceSession(str(a.person_model), providers=[a.provider])
    if players.get_providers()[0] != a.provider:
        raise SystemExit(f"refused: the player model did not load on {a.provider}")
    a.stage.mkdir(parents=True, exist_ok=True)
    rng, games = random.Random(a.seed), []
    for folder, gj in docs:
        offsets = seg_offsets(gj["segments"])
        marks = label_verdicts(folder / "ball_labels.jsonl")
        away = [*marks, *holdout.frames.get(gj["game_id"], ())]  # held frames too
        taken = {offsets[k[0]] + int(k[1]) for k in away if k[0] in offsets}
        fps = float(gj["segments"][0]["fps"])
        moments = likely_moments(folder / REFERENCE, gj, taken, fps)
        chosen = spread(moments, gj, fps, a.segments, a.looks, rng)
        keep = MOTION[-1] - MOTION[0] + 1
        model = HareModel(a.run, session, keep)
        model.frames = FrameStore(keep, raw=len(MOTION))
        games.append(look(a, gj, folder, chosen, model, players))
        print(f"{gj['game_id']}: {len(moments)} likely, {len(chosen)} tried, {len(games[-1])} worth asking", flush=True)  # fmt: skip
    rows = in_turn(games, a.count, rng)
    if not rows:
        raise SystemExit("refused: nothing worth asking")
    if a.require_clean:
        run_version.check_unchanged(version)
    images = a.out / "images"
    images.mkdir(parents=True)
    items = []
    for n, r in enumerate(rows, 1):
        name = f"k{n:03d}"
        item = {
            "id": name,
            "caption": r["game_id"].split("__")[1].replace("_", " "),
            "images": [f"{name}-{i}.jpg" for i in range(len(r["views"]))],
            "center": MOTION.index(0),
            **dict(zip("ab", r["spots"], strict=False)),
            "case": f"{r['seg']}-{r['f']}",
            **{k: r[k] for k in ("game_id", "seg", "f", "why", "side")},
        }
        for file, view in zip(item["images"], r["views"], strict=True):
            cv2.imwrite(str(images / file), view, [cv2.IMWRITE_JPEG_QUALITY, 88])
        items.append(item)
    doc = {"title": a.title, "onnx_sha256": digest, "version": version, "items": items}
    (a.out / "manifest.json").write_text(json.dumps(doc, indent=1))  # the page lists it now  # fmt: skip
    two = sum("b" in i for i in items)
    print(f"{len(items)} items in {a.out}, {two} with two spots")


if __name__ == "__main__":
    main()
