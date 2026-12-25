"""Does today's way of measuring camera shake report a real movement as large as it is?

The film matches nine patches of each frame with the frame before (``cv2.phaseCorrelate``, full size, no fading at the
edges). On a made-up picture it reported a movement of 6 px as about 0.3 px. This asks real recordings, three ways:

- ``same``: a frame against itself, cut ``d`` px further along. The new content at the edge is real; noise is the same.
- ``next``: a frame against the next one, cut ``d`` px further along. Reported is the change against the same pair cut
  at the same place, so whatever the camera itself did falls out. Noise and compression are those of the recording.
- ``real``: neighbouring frames as they are, beside the middle movement of a few hundred tracked points in the same patch
  (``cv2.calcOpticalFlowPyrLK``, kept only if tracking back returns to the start). Nothing is moved by hand here.

The distances are 0.3 to 10 px, sideways and up or down. Whole pixels are cut exactly, parts of one are interpolated.
Patches are the film's own: the tree line, the field and the foreground. For each of these, and each distance, the
middle share of the movement that was reported is given (1 is right), and how often it was right.

**Rule, fixed 2026-12-25 before any run.** A report is right if it is within a tenth of the movement, or 0.1 px if that
is more. The method is sound if in the tree line (the patches that hold still while people play) at least 90% of the
reports for 1 px and more are right on every clip, in ``same`` and in ``next``, and if in ``real`` the slope against
the tracked points is 0.9 to 1.1 on every clip where they move 0.3 px or more in at least 30 pairs. Otherwise not.

Usage: python -m training.experiments.hare.shake_check --game-dir DIR [DIR ...] --stage DIR --out FILE --require-clean
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

from training.experiments.hare import run_version
from training.experiments.hare.common import refuse_role
from training.experiments.hare.shake_cost import Way, luma_of, pictures, tracked

SCHEMA = "hare_shake_check/1"
DISTANCES = (0.3, 0.5, 1, 2, 4, 6, 10)
ROWS = ("tree line", "field", "foreground")
RIGHT_SHARE, RIGHT_PX = 0.1, 0.1
ENOUGH_RIGHT, SLOPE = 0.9, (0.9, 1.1)
MOVES_PX, ENOUGH_PAIRS = 0.3, 30


def cut_at(luma, region, dx, dy) -> np.ndarray | None:
    """The patch with everything in it ``dx, dy`` further on; None where that leaves the picture."""
    y, x, h, w = region
    if float(dx).is_integer() and float(dy).is_integer():
        y0, x0 = y - int(dy), x - int(dx)
        if y0 < 0 or x0 < 0 or y0 + h > luma.shape[0] or x0 + w > luma.shape[1]:
            return None
        return luma[y0 : y0 + h, x0 : x0 + w].astype(np.float32)
    pad = 16
    y0, x0 = y - pad, x - pad
    if y0 < 0 or x0 < 0 or y + h + pad > luma.shape[0] or x + w + pad > luma.shape[1]:
        return None
    piece = luma[y0 : y + h + pad, x0 : x + w + pad].astype(np.float32)
    shift = np.array([[1, 0, pad - dx], [0, 1, pad - dy]], np.float64)
    how = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
    return cv2.warpAffine(piece, shift, (w, h), flags=how)


def reported(before, now) -> np.ndarray:
    return np.asarray(cv2.phaseCorrelate(before, now)[0])


def probe(luma, after, region) -> list[tuple]:
    """``(kind, distance, what was reported along the movement)`` for one patch of one pair of frames."""
    here, there = cut_at(luma, region, 0, 0), cut_at(after, region, 0, 0)
    base = {"same": np.zeros(2), "next": reported(here, there)}
    out = []
    for d in DISTANCES:
        for axis in (0, 1):
            way = [0, 0]
            way[axis] = d
            for kind, source in (("same", luma), ("next", after)):
                moved = cut_at(source, region, *way)
                if moved is not None:
                    got = reported(here, moved) - base[kind]
                    out.append((kind, d, float(got[axis])))
    return out


def told(values, d) -> dict:
    v = np.asarray(values)
    return {
        "patches": len(v),
        "share_reported": float(np.median(v) / d),
        "right": float((np.abs(v - d) <= max(RIGHT_PX, RIGHT_SHARE * d)).mean()),
    }


def against_points(pairs) -> dict:
    """Movement reported against movement tracked: the slope through zero, and the middle difference."""
    if not pairs:
        return {"pairs": 0, "pairs_that_move": 0, "slope": None}
    p = np.asarray(pairs, float)
    move = np.linalg.norm(p[:, 1], axis=1) >= MOVES_PX
    got, seen = p[move, 0].ravel(), p[move, 1].ravel()
    apart = np.linalg.norm(p[:, 0] - p[:, 1], axis=1)
    return {
        "pairs": len(p),
        "pairs_that_move": int(move.sum()),
        "slope": float(got @ seen / (seen @ seen)) if move.any() else None,
        "middle_difference_px": float(np.median(apart)),
    }


def measure(frames, polygon, step) -> dict:
    """``frames`` in order; every ``step``-th is moved by known amounts, every pair is tracked."""
    way = Way("1", polygon, 1)
    moved: dict = {row: {} for row in ROWS}
    real: dict = {row: [] for row in ROWS}
    before = None
    for i, frame in enumerate(frames):
        now = luma_of(frame).copy()
        if before is None:
            way._set_geometry(frame.width, frame.height, frame.time_base)
        else:
            for n, region in enumerate(way.regions):
                row = ROWS[n // 3]
                a, b = cut_at(before, region, 0, 0), cut_at(now, region, 0, 0)
                shift, share = tracked(a, b)
                if share > 0:
                    real[row].append((reported(a, b), shift))
                if i % step == 1:
                    for kind, d, got in probe(before, now, region):
                        moved[row].setdefault(kind, {}).setdefault(d, []).append(got)
        before = now
    way.close()
    return {
        row: {"real": against_points(real[row])}
        | {
            kind: {f"{d:g}": told(v, d) for d, v in sorted(by.items())}
            for kind, by in moved[row].items()
        }
        for row in ROWS
    }


def wrong(clip: dict) -> list[str]:
    """What of the rule a clip fails."""
    tree, out = clip["tree line"], []
    for kind in ("same", "next"):
        for d, v in tree[kind].items():
            if float(d) >= 1 and v["right"] < ENOUGH_RIGHT:
                share = f"middle share reported {v['share_reported']:.2f}"
                out.append(f"{kind} {d} px: right in {v['right']:.0%}, {share}")
    real = tree["real"]
    if real["pairs_that_move"] >= ENOUGH_PAIRS:
        if not SLOPE[0] <= real["slope"] <= SLOPE[1]:
            out.append(f"real: slope {real['slope']:.2f} against tracked points")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-dir", type=Path, required=True, nargs="+")
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--step", type=int, default=20)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    games = [(d, json.loads((d / "game.json").read_bytes())) for d in a.game_dir]
    for _, gj in games:
        refuse_role(gj["game_id"], "test")
    a.stage.mkdir(parents=True, exist_ok=True)
    out, bad = {}, {}
    for game_dir, gj in games:
        # the middle clip, as shake_cost takes it
        clips = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
        clip = Path(game_dir) / f"{clips[len(clips) // 2]['seg']}.mp4"
        with tempfile.TemporaryDirectory(dir=a.stage) as tmp:
            copy = shutil.copyfile(clip, Path(tmp) / clip.name)
            polygon = np.asarray(gj["field_polygon"], np.float32)
            result = measure(pictures(copy, a.frames), polygon, a.step)
        name = gj["game_id"]
        out[name], bad[name] = {"clip": clip.name} | result, wrong(result)
        print(json.dumps({"game": name, "wrong": bad[name], **result}), flush=True)
    if a.require_clean:
        run_version.check_unchanged(version)
    sound = not any(bad.values())
    doc = {"schema": SCHEMA, "version": version, "sound": sound, "wrong": bad}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc | {"games": out}, indent=1, allow_nan=False))
    print(f"today's method is {'sound' if sound else 'NOT sound'}")


if __name__ == "__main__":
    main()
