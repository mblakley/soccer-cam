"""Search the whole field of a short clip with the hare, every few frames, and keep every find.

The finds go to ``clip_path``, which chooses the ball's path from them. Everything the hare scored
``--floor`` or more is kept, best first, so nothing is decided here. The seconds per look are recorded
too: they are the price of looking everywhere. Decoding is timed apart.

``--watch K`` searches only around the K best candidates (``watch.py``), and the whole field when they
fade. ``--players`` with ``--head-weight`` then lets finds on a player's head count for less as candidates.
``--whole-from`` takes another finder's saved finds in place of a whole-field look, as the replay's ways do
(``two_stage_finds.py --watch``): the hare searches nothing there, and where that finder has no look the watch waits
for the next one it has (``--whole-every 8``: only those at every 8th frame). ``--one-window`` searches a candidate seen at the look before in one crop, laid
where it should be now, and in the crops around it only when that look missed it.

``--game-dir`` searches a recorded game instead: a folder with its ``game.json`` and segments. Frames are
counted over all of them, and only the two halves are searched, or the part ``--play FIRST:LAST`` names.

``--batch N`` runs the model on N crops at once; ``look_speed.py`` compares its finds and time with crops taken
one by one.

A search over the whole field that is stopped goes on where it was when the same command runs again: every 50 looks it writes what it has to
``<out>.part``, which only the same code, model and settings take up. With ``--watch`` a look rests on those before it, so it starts anew.

The clip is copied to ``--stage`` before it is decoded, then deleted. Marks are not read.

Usage: python -m training.experiments.hare.clip_finds --clip CLIP.mp4 --case CASE.json --frame-map MAP.json
       --run RUN_DIR --stage DIR --out FILE [--every 4]
       [--watch K [--players FILE --head-weight W] [--whole-from FILE ...] [--one-window]] --require-clean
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
    join,
    read_case,
    read_game,
    read_rows,
)
from training.experiments.hare.common import active_ranges, refuse_role
from training.experiments.hare.field_score import load_model, search
from training.experiments.hare.watch import CROP, Watch, around

SCHEMA = "hare_clip_finds/1"


def gpu_memory_mb() -> int | None:
    """What is in use on the graphics chip now, by everything on the machine."""
    ask = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    try:
        got = subprocess.run(ask, capture_output=True, text=True, timeout=30)
        return int(got.stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def finished_looks(file: Path, made_with: dict) -> dict[int, tuple[list, float]]:
    """The looks a stopped search left in ``file``, and their seconds. Written by other code, another model or with other settings
    they are refused. A search over the whole field takes every look by itself, so it goes on where it stopped."""
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(made_with) + "\n", newline="\n")
        return {}
    whole = file.read_text().rpartition("\n")[0].split("\n")
    if whole[0] != json.dumps(made_with):
        raise SystemExit(f"refused: {file} was made otherwise; put it aside to start anew")  # fmt: skip
    file.write_text("\n".join(whole) + "\n", newline="\n")  # without a line cut short
    return {t: (finds, s) for t, finds, s in map(json.loads, whole[1:])}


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
    ap.add_argument("--strip-high", type=int, default=384)
    ap.add_argument("--strip-overlap", type=int, default=64)
    ap.add_argument("--batch", type=int, help="run the model on this many crops at once")  # fmt: skip
    ap.add_argument("--watch", type=int, help="search only around this many candidates")
    ap.add_argument("--players", type=Path)
    ap.add_argument("--head-weight", type=float)
    ap.add_argument("--whole-from", type=Path, nargs="+", default=[])
    ap.add_argument("--whole-every", type=int, default=1, help="take only its looks at every so many frames")  # fmt: skip
    ap.add_argument("--worth-frames", type=float, help="fade a candidate's worth over so many frames, not over a look (watch.py)")  # fmt: skip
    ap.add_argument("--one-window", action="store_true")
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
    if (a.whole_from or a.one_window) and not a.watch:
        raise SystemExit("refused: --whole-from and --one-window need --watch")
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
    times: list[float] = []  # seconds of each look
    people = read_rows(a.players)[1] if a.players else {}
    watch, crops, whole, waited, before = None, 0, 0, 0, None
    lone = 0  # crops searched as the only window of a candidate
    theirs = None
    if a.whole_from:
        rows = join(a.whole_from)[0].items()
        theirs = {t: f for t, f in rows if t % a.whole_every == 0}
    why: dict[str, int] = {}
    taken: list[int] = []  # the looks the other finder answered
    # the crops and the best candidate, at the other finder's step
    searched: dict[str, list] = {}
    best: dict[str, list] = {}

    def pick(grid, t):
        nonlocal watch, crops, whole, lone
        if watch is None:
            if a.one_window and any(len(g) > 2 for g in grid):
                raise SystemExit("refused: --one-window is for crops of one size")
            watch = Watch(grid, clip["fps"], a.watch, worth_frames=a.worth_frames)  # fmt: skip
        chosen, windows = watch.crops(t), []
        if watch.whole and theirs is not None:
            if t in theirs:
                whole += 1
                taken.append(t)
                for reason in watch.why:
                    why[reason] = why.get(reason, 0) + 1
            if t % a.whole_every == 0:
                searched[str(t)] = []
            return []
        if a.one_window and not watch.whole:
            just = [c for c in watch.candidates if c["t"] == before]
            windows = [tuple(map(float, watch.expected(c, t))) for c in just]
            lost = [watch.expected(c, t) for c in watch.candidates if c["t"] != before]
            chosen = around(watch.grid, lost)
        crops, whole = crops + int(chosen.sum()) + len(windows), whole + watch.whole
        lone += len(windows)
        if theirs is not None and t % a.whole_every == 0:
            rows = [(*xy, CROP) for xy in windows] + watch.grid[chosen].tolist()
            searched[str(t)] = [list(map(float, r)) for r in rows]
        return windows + [g for g, c in zip(grid, chosen, strict=True) if c]

    looked, made = 0, 0
    part, unsaved = a.out.with_name(a.out.name + ".part"), []
    if not a.watch:
        asked = {k: str(v) for k, v in vars(a).items() if k not in ("out", "stage")}
        code = (version.get("code") or {}).get("commit")
        done = finished_looks(part, {"commit": code, "onnx": onnx, "source": digest} | asked)  # fmt: skip
        for t, (finds, seconds) in done.items():
            frames[str(t)], busy = finds, busy + seconds
            times.append(seconds)
        todo, looked = [t for t in todo if t not in done], len(done)
        if done:
            print(f"goes on after {looked} looks that were made before", flush=True)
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
    for t, finds, seconds in found:
        if watch and watch.whole and theirs is not None:
            finds = theirs.get(t)
            if finds is None:  # the watch still wants the whole field at the next look
                waited, finds, looked = waited + 1, [], looked + 1
                continue
        frames[str(t)] = finds
        if watch:  # before the next look is searched
            before = t
            tick = time.time()
            weight = 1.0 if a.head_weight is None else a.head_weight
            watch.update(t, doubt_heads({t: finds}, people, weight)[0][t])
            first = watch.candidates[0] if watch.candidates else None
            if (
                theirs is not None
                and t % a.whole_every == 0
                and first
                and first["t"] == t
            ):
                best[str(t)] = first["at"].tolist()
            seconds += time.time() - tick
        busy, looked, made = busy + seconds, looked + 1, made + 1
        times.append(seconds)
        unsaved.append(json.dumps([t, finds, seconds], allow_nan=False) + "\n")
        if looked % 50 == 0:
            if not a.watch:
                with part.open("a", newline="\n") as f:
                    f.writelines(unsaved)
            unsaved = []
            print(f"{looked}/{len(frames)} {time.time() - start:.0f}s", flush=True)
    # the first and last look need a frame before or after the clip
    if looked < len(frames) - 2:
        raise SystemExit(f"refused: only {looked} of {len(frames)} looks were made")
    if a.require_clean:
        run_version.check_unchanged(version)
    doc = {
        "schema": SCHEMA,
        "version": version,
        "source_sha256": digest,
        "onnx_sha256": onnx,
        "crops_per_look": crops / looked if watch else len(grid),
        "windows_per_look": lone / looked if watch else 0.0,  # of these crops
        "crops_whole_field": len(grid),
        "whole_field_share": whole / looked if watch else 1.0,
        "candidates": a.watch,
        "worth_frames": a.worth_frames,
        "window_px": CROP if a.one_window else None,
        "best": best,  # with these two two_stage_finds.py --called judges it like a counted way
        "searched": searched,
        "whole": taken,  # clip_path --repair starts from these
        "asked_by": why,
        "looks_waited_for_it": waited,
        "margin": a.margin,  # px beyond the outline up to which finds are kept
        "looks": looked,
        "looks_made_before": looked - made if not a.watch else 0,
        "batch": a.batch,
        "seconds_per_look": busy / looked,
        "median_seconds_per_look": float(np.median(times)) if times else None,
        "seconds_per_look_by_part": {
            k: v / max(made, 1) for k, v in getattr(a, "parts", {}).items()
        },
        "gpu_memory_mb": gpu_memory_mb() if "CUDA" in a.provider else None,
        "seconds": time.time() - start,
        "frames": frames,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, allow_nan=False))
    part.unlink(missing_ok=True)
    print(
        json.dumps(
            {
                k: v
                for k, v in doc.items()
                if k not in ("frames", "version", "searched", "best", "whole")
            }
        )
    )


if __name__ == "__main__":
    main()
