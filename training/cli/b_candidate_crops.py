"""Pixel crops around every stored detector-B candidate of one dense half, and around human-set balls.

Input is a dense acquisition half (``source.json``, ``result.json``, ``blocks/frames-NNNNNN.npz``:
on every ``stride``-th frame B's 12 best candidates as normalised ``[x, y, score, size, outside]``
rows) and the half clip it was made from (pinned by ``source_sha_expected``). Frame ``i`` of the
clip is global frame ``global_offset + i``. Writes into ``--output``:

- ``rows.npy``: one ``CROP`` x ``CROP`` BGR crop per candidate with a score above 0, centred on
  it, in block order (update, then slot); ``rows-index.npy``: ``[update, slot]`` per crop;
- ``labels.npy`` and ``labels.json``: a crop at each human-set visible ball in this half (the
  frame the label was set on), with its global frame, position and set;
- ``crops.json``: counts and the inputs' hashes.

Pixels outside the frame are grey (114). The clip is decoded once, in order, with the game's
display rotation applied.

    python -m training.cli.b_candidate_crops --dense-half <dir> --clip <half.mp4> \
        --game-json game.json --labels ball_labels.jsonl --output <dir>
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from training.data_prep.game_sidecars import label_verdicts
from training.data_prep.holdout_args import add_holdout_args, holdout_from_args
from training.data_prep.segment_decode import iter_frames_from_clip

CROP = 48
FILL = 114


def crop_at(frame, x, y, size=CROP):
    """``size`` x ``size`` crop centred on ``(x, y)``; outside the frame is ``FILL``."""
    h, w = frame.shape[:2]
    x0, y0 = int(round(x)) - size // 2, int(round(y)) - size // 2
    out = np.full((size, size, 3), FILL, np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + size), min(h, y0 + size)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = frame[sy0:sy1, sx0:sx1]
    return out


def read_blocks(half_dir):
    """All stored candidate rows of a dense half, ``(updates, 12, 5)``."""
    blocks = sorted((Path(half_dir) / "blocks").glob("frames-*.npz"))
    balls = []
    for i, block in enumerate(blocks):
        if block.name != f"frames-{512 * i:06d}.npz":
            raise SystemExit(f"blocks are not contiguous at {block.name}")
        with np.load(block) as data:
            balls.append(data["ball"])
    return np.concatenate(balls)


def human_balls(labels_path, game, lo, hi, holdout=None):
    """Human-set visible ball rows ``(global, x, y, set)`` with ``lo <= global < hi``."""
    offsets = {s["seg"]: int(s["global_offset"]) for s in game["segments"]}
    out = []
    verdicts = label_verdicts(labels_path, holdout=holdout, game_id=game.get("game_id"))
    for (seg, f), r in verdicts.items():
        if r.get("a") != "ball":
            continue
        g = offsets[seg] + f
        if lo <= g < hi:
            out.append((g, float(r["p"][0]), float(r["p"][1]), r.get("set", "")))
    return sorted(out)


def _sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dense-half", type=Path, required=True)
    p.add_argument("--clip", type=Path, required=True)
    p.add_argument("--game-json", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    add_holdout_args(p)
    args = p.parse_args()
    holdout = holdout_from_args(args)

    src = json.loads((args.dense_half / "source.json").read_bytes())
    res = json.loads((args.dense_half / "result.json").read_bytes())
    if res["verified_source_sha"] != src["source_sha_expected"]:
        raise SystemExit("dense receipt does not verify its source")
    width, height = src["dimensions"]
    stride, offset, n_frames = src["stride"], src["global_offset"], src["frames"]
    game_bytes = args.game_json.read_bytes()
    game = json.loads(game_bytes)
    vrot = int(game.get("video_rotation") or 0)
    balls = read_blocks(args.dense_half)
    if len(balls) != res["updates"]:
        raise SystemExit("blocks do not hold every update")
    labels = human_balls(args.labels, game, offset, offset + n_frames, holdout)
    args.output.mkdir(parents=True, exist_ok=False)

    index = np.argwhere(balls[:, :, 2] > 0).astype(
        np.int32
    )  # (update, slot) in block order
    rows = np.lib.format.open_memmap(
        args.output / "rows.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(len(index), CROP, CROP, 3),
    )
    label_crops = np.zeros((len(labels), CROP, CROP, 3), np.uint8)
    starts = np.searchsorted(index[:, 0], np.arange(len(balls) + 1))
    by_frame: dict[int, list[int]] = {}
    for k, (g, *_rest) in enumerate(labels):
        by_frame.setdefault(g - offset, []).append(k)
    wanted = {stride * u: offset + stride * u for u in range(len(balls))}
    wanted.update({f: offset + f for f in by_frame})

    started, seen = time.monotonic(), 0
    for g, frame in iter_frames_from_clip(args.clip, wanted, vrot):
        if frame.shape[:2] != (height, width):
            raise SystemExit(
                f"frame {g} is {frame.shape[:2]}, expected {(height, width)}"
            )
        local = g - offset
        if local % stride == 0 and local // stride < len(balls):
            u = local // stride
            for i in range(starts[u], starts[u + 1]):
                x, y = balls[u, index[i, 1], :2]
                rows[i] = crop_at(frame, x * width, y * height)
        for k in by_frame.get(local, []):
            label_crops[k] = crop_at(frame, labels[k][1], labels[k][2])
        seen += 1
        if seen % 2000 == 0:
            print(
                json.dumps(
                    {
                        "frame": g,
                        "decoded": seen,
                        "of": len(wanted),
                        "s": round(time.monotonic() - started),
                    }
                ),
                flush=True,
            )
    if seen != len(wanted):
        raise SystemExit(f"decoded {seen} of {len(wanted)} wanted frames")
    rows.flush()
    np.save(args.output / "rows-index.npy", index)
    np.save(args.output / "labels.npy", label_crops)
    (args.output / "labels.json").write_text(
        json.dumps([{"frame": g, "x": x, "y": y, "set": s} for g, x, y, s in labels])
    )
    receipt = {
        "schema": "b_candidate_crops/1",
        "crop": CROP,
        "rows": int(len(index)),
        "labels": len(labels),
        "updates": int(len(balls)),
        "decoded_frames": seen,
        "seconds": round(time.monotonic() - started, 1),
        "dense_source_sha": src["source_sha_expected"],
        "game_json_sha256": hashlib.sha256(game_bytes).hexdigest(),
        "labels_sha256": _sha256(args.labels),
        "video_rotation": vrot,
        "holdout": holdout.record(),
    }
    (args.output / "crops.json").write_text(json.dumps(receipt, indent=1))
    print("done", json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
