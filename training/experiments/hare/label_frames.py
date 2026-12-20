"""Which raw frame does each human ball label really belong to?

A label that came through a labeler set still has the image the person marked. This finds the raw
frame matching that image within ``--reach`` frames of the recorded one and writes the offset for
every label. It changes no label file.
"""

import argparse
import collections
import json
import os
from pathlib import Path

import numpy as np

SMALL = (960, 270)
MATCH = 3.0  # mean absolute difference of an image of the same frame (other frames: 6 and up)


def originals(rows, sets: Path):
    """``(traced, untraced count)``: each row with the path of the image it was marked on."""
    cache, traced, lost = {}, [], 0
    for o in rows:
        name = str(o.get("set", ""))
        if name not in cache:
            p = sets / name / "labels.json"
            v = json.loads(p.read_bytes()) if name and p.exists() else []
            cache[name] = v if isinstance(v, list) else list(v.values())
        hit = [
            x
            for x in cache[name]
            if x.get("x") is not None
            and abs(x["x"] - o["p"][0]) < 0.6
            and abs(x["y"] - o["p"][1]) < 0.6
        ]
        strips = [
            sets / name / "strips" / f"f{int(x['frame_idx']):06d}.jpg" for x in hit
        ]
        strips = [s for s in strips if s.exists()]
        if strips:
            traced.append((o, strips[0]))
        else:
            lost += 1
    return traced, lost


def check_game(game_dir: Path, sets: Path, reach: int) -> dict:
    import cv2  # noqa: PLC0415

    from training.data_prep.segment_decode import (
        iter_frames_from_segments,  # noqa: PLC0415
    )

    rows = {}
    for line in (
        (game_dir / "ball_labels.jsonl").read_text(encoding="utf-8").splitlines()
    ):
        if line.strip():
            o = json.loads(line)
            if o.get("src") == "human":
                rows[(o["seg"], int(o["f"]))] = o
    rows = [o for o in rows.values() if o.get("a") == "ball" and o.get("p")]
    traced, lost = originals(rows, sets)
    gj = json.loads((game_dir / "game.json").read_bytes())
    segs = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    off = {s["seg"]: int(s["global_offset"]) for s in segs}
    total = max(int(s["global_offset"]) + int(s["frames"]) for s in segs)

    items = []  # (t, row, small image)
    for o, strip in traced:
        img = cv2.imread(str(strip))
        if img is None or o["seg"] not in off:
            lost += 1
            continue
        items.append(
            (off[o["seg"]] + int(o["f"]), o, cv2.resize(img, SMALL).astype(np.int16))
        )
    near = collections.defaultdict(list)
    for k, (t, _, _) in enumerate(items):
        for g in range(max(0, t - reach), min(total, t + reach + 1)):
            near[g].append(k)
    best = {}
    for g, img in iter_frames_from_segments(
        game_dir, segs, sorted(near), int(gj.get("video_rotation", 0) or 0)
    ):
        small = cv2.resize(img, SMALL).astype(np.int16)
        for k in near[g]:
            d = float(np.abs(small - items[k][2]).mean())
            if k not in best or d < best[k][0]:
                best[k] = (d, g - items[k][0])
    out = []
    for k, (t, o, _) in enumerate(items):
        d, step = best.get(k, (None, None))
        out.append(
            {
                "seg": o["seg"],
                "f": int(o["f"]),
                "t": t,
                "set": o.get("set"),
                "offset": step if d is not None and d < MATCH else None,
                "diff": None if d is None else round(d, 2),
            }
        )
    return {"labels": len(rows), "untraced": lost, "checked": out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", required=True, help='JSON [{"game_id", "game_dir"}]')
    ap.add_argument("--sets", required=True)
    ap.add_argument("--out", required=True, help="folder, one JSON per game")
    ap.add_argument("--reach", type=int, default=150)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for g in json.loads(Path(a.games).read_bytes()):
        path = out / f"{g['game_id']}.json"
        if path.exists():
            continue
        try:
            doc = check_game(Path(g["game_dir"]), Path(a.sets), a.reach)
        except Exception as exc:  # noqa: BLE001 - report it and go on to the next game
            failed += 1
            print(f"{g['game_id']}: failed ({type(exc).__name__}: {exc})", flush=True)
            continue
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(doc))
        os.replace(tmp, path)
        steps = [c["offset"] for c in doc["checked"]]
        print(
            f"{g['game_id']}: {doc['labels']} balls, {len(steps)} checked, "
            f"{doc['untraced']} without an image; on their frame {steps.count(0)}, "
            f"moved {sum(s not in (0, None) for s in steps)}, not found {steps.count(None)}",
            flush=True,
        )
    if failed:
        raise SystemExit(f"{failed} games failed")


if __name__ == "__main__":
    main()
