"""Search the whole field of a short clip with the hare, every few frames, and keep every find.

The finds go to ``clip_path``, which chooses the ball's path from them. Everything the hare scored
``--floor`` or more is kept, best first, so nothing is decided here. The seconds per look are recorded
too: they are the price of looking everywhere. Decoding is timed apart.

``--watch K`` searches only around the K best candidates (``watch.py``), and the whole field when they
fade. ``--players`` with ``--head-weight`` then lets finds on a player's head count for less as candidates.

``--game-dir`` searches a recorded game instead: a folder with its ``game.json`` and segments. Frames are
counted over all of them, and only the two halves are searched, or the part ``--play FIRST:LAST`` names.

``--batch N`` runs the model on N crops at once; ``look_speed.py`` compares its finds and time with crops taken
one by one.

The clip is copied to ``--stage`` before it is decoded, then deleted. Marks are not read.

Usage: python -m training.experiments.hare.clip_finds --clip CLIP.mp4 --case CASE.json --frame-map MAP.json
       --run RUN_DIR --stage DIR --out FILE [--every 4]
       [--watch K [--players FILE --head-weight W]] --require-clean
   or: ... clip_finds --game-dir DIR [--play FIRST:LAST] --run RUN_DIR --stage DIR --out FILE ...
"""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from training.experiments.hare import run_version
from training.experiments.hare.clip_path import (
    doubt_heads,
    read_case,
    read_game,
    read_rows,
)
from training.experiments.hare.common import active_ranges, refuse_role
from training.experiments.hare.field_score import load_model, search
from training.experiments.hare.watch import Watch

SCHEMA = "hare_clip_finds/1"


def gpu_memory_mb() -> int | None:
    """What is in use on the graphics chip now, by everything on the machine."""
    ask = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    try:
        got = subprocess.run(ask, capture_output=True, text=True, timeout=30)
        return int(got.stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clip", type=Path)
    ap.add_argument("--case", type=Path)
    ap.add_argument("--frame-map", type=Path)
    ap.add_argument("--game-dir", type=Path)
    ap.add_argument("--play", help="first:last frame of a part of the game")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--first", type=int, help="only this many looks, for a trial")
    ap.add_argument("--margin", type=float, default=100)
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--strips", action="store_true")
    ap.add_argument("--batch", type=int, help="run the model on this many crops at once")  # fmt: skip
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
    if bool(a.game_dir) == bool(a.clip and a.case and a.frame_map) or (
        a.play and not a.game_dir
    ):
        raise SystemExit("refused: --game-dir, or --clip with --case and --frame-map")
    version = run_version.capture(a)
    clip, _ = (
        read_game(a.game_dir, with_marks=False)
        if a.game_dir
        else read_case(a.case, a.frame_map)
    )
    refuse_role(clip["game_id"], "test")
    w, h = clip["size"]
    if a.game_dir:
        gj = json.loads((a.game_dir / "game.json").read_bytes())
        folder, digest, outline = a.game_dir, clip["game_id"], gj["field_polygon"]
        segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
        parts = active_ranges(gj)
        if a.play:
            first, last = map(int, a.play.split(":"))
            if not 0 <= first < last <= clip["n"]:
                raise SystemExit("refused: --play leaves the game")
            parts = [(first, last)]
    else:
        with a.clip.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != clip["source_sha256"]:
            raise SystemExit("refused: the clip is not the one the frame map describes")
        case = json.loads(a.case.read_bytes())
        folder, outline, parts = a.clip.parent, case["field_polygon"], [(0, clip["n"])]
        gj = {"video_rotation": case.get("video_rotation", 0)}
        segments = [{"seg": a.clip.stem, "global_offset": 0, "frames": clip["n"]}]
        segments[0] |= {"w": w, "h": h}
    session, onnx = load_model(a)
    a.stage.mkdir(parents=True, exist_ok=True)
    todo = [
        t for lo, hi in parts for t in range(-(-lo // a.every) * a.every, hi, a.every)
    ]
    todo = todo[: a.first]
    polygon = np.asarray(outline, np.float32)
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
        folder,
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
        "ball_px": json.loads((a.run / "manifest.json").read_bytes())["input"].get(
            "ball_px"
        ),  # fmt: skip
        "margin": a.margin,  # px beyond the outline up to which finds are kept
        "looks": looked,
        "batch": a.batch,
        "seconds_per_look": busy / looked,
        "seconds_per_look_by_part": {
            k: v / looked for k, v in getattr(a, "parts", {}).items()
        },
        "gpu_memory_mb": gpu_memory_mb() if "CUDA" in a.provider else None,
        "seconds": time.time() - start,
        "frames": frames,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, allow_nan=False))
    print(json.dumps({k: v for k, v in doc.items() if k not in ("frames", "version")}))


if __name__ == "__main__":
    main()
