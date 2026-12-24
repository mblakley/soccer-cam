"""Search the whole field of a short clip with the hare, every few frames, and keep every find.

The finds go to ``clip_path``, which chooses the ball's path from them. Everything the hare scored
``--floor`` or more is kept, best first, so nothing is decided here. The seconds per look are recorded
too: they are the price of looking everywhere. Decoding is timed apart.

``--watch K`` searches only around the K best candidates (``watch.py``), and the whole field when they
fade. ``--players`` with ``--head-weight`` then lets finds on a player's head count for less as candidates.

The clip is copied to ``--stage`` before it is decoded, then deleted. Marks are not read.

Usage: python -m training.experiments.hare.clip_finds --clip CLIP.mp4 --case CASE.json --frame-map MAP.json
       --run RUN_DIR --stage DIR --out FILE [--every 4]
       [--watch K [--players FILE --head-weight W]] --require-clean
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from training.experiments.hare import run_version
from training.experiments.hare.clip_path import doubt_heads, read_case, read_rows
from training.experiments.hare.common import refuse_role
from training.experiments.hare.field_score import load_model, search
from training.experiments.hare.watch import Watch

SCHEMA = "hare_clip_finds/1"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clip", type=Path, required=True)
    ap.add_argument("--case", type=Path, required=True)
    ap.add_argument("--frame-map", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--first", type=int, help="only this many looks, for a trial")
    ap.add_argument("--margin", type=float, default=100)
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--strips", action="store_true")
    ap.add_argument("--watch", type=int, help="search only around this many candidates")
    ap.add_argument("--players", type=Path)
    ap.add_argument("--head-weight", type=float)
    ap.add_argument("--provider", default="CPUExecutionProvider")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    if a.watch and a.strips or bool(a.players) != (a.head_weight is not None):
        raise SystemExit(
            "refused: --watch needs crops; --players and --head-weight go together"
        )
    version = run_version.capture(a)
    clip, _ = read_case(a.case, a.frame_map)
    refuse_role(clip["game_id"], "test")
    with a.clip.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != clip["source_sha256"]:
        raise SystemExit("refused: the clip is not the one the frame map describes")
    case = json.loads(a.case.read_bytes())
    session, onnx = load_model(a)
    a.stage.mkdir(parents=True, exist_ok=True)
    w, h = clip["size"]
    segments = [
        {"seg": a.clip.stem, "global_offset": 0, "frames": clip["n"], "w": w, "h": h}
    ]
    gj = {"video_rotation": case.get("video_rotation", 0)}
    todo = list(range(0, clip["n"], a.every))[: a.first]
    polygon = np.asarray(case["field_polygon"], np.float32)
    start, busy, frames = time.time(), 0.0, {str(t): [] for t in todo}
    people = read_rows(a.players)[1] if a.players else {}
    watch, crops, whole = None, 0, 0

    def pick(grid, t):
        nonlocal watch, crops, whole
        if watch is None:
            watch = Watch(grid, clip["fps"], a.watch)
        chosen = watch.crops(t)
        crops, whole = crops + int(chosen.sum()), whole + watch.whole
        return [g for g, c in zip(grid, chosen, strict=True) if c]

    grid, found = search(
        a,
        a.clip.parent,
        gj,
        segments,
        session,
        todo,
        polygon,
        pick if a.watch else None,
    )
    looked = 0
    for t, finds, seconds in found:
        frames[str(t)] = finds
        if watch:  # before the next look is searched
            tick = time.time()
            weight = 1.0 if a.head_weight is None else a.head_weight
            watch.update(t, doubt_heads({t: finds}, people, weight)[0][t])
            seconds += time.time() - tick
        busy, looked = busy + seconds, looked + 1
        if looked % 50 == 0:
            print(f"{looked}/{len(todo)} {time.time() - start:.0f}s", flush=True)
    # the first and last look need a frame before or after the clip
    if looked < len(todo) - 2:
        raise SystemExit(f"refused: only {looked} of {len(todo)} looks were made")
    if a.require_clean:
        run_version.check_unchanged(version)
    doc = {
        "schema": SCHEMA,
        "version": version,
        "source_sha256": digest,
        "onnx_sha256": onnx,
        "crops_per_look": crops / looked if watch else len(grid),
        "crops_whole_field": len(grid),
        "whole_field_share": whole / looked if watch else 1.0,
        "candidates": a.watch,
        "looks": looked,
        "seconds_per_look": busy / looked,
        "seconds": time.time() - start,
        "frames": frames,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, allow_nan=False))
    print(json.dumps({k: v for k, v in doc.items() if k not in ("frames", "version")}))


if __name__ == "__main__":
    main()
