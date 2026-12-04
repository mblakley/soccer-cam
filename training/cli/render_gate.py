"""Release gate for the ball model: is the ball inside the rendered frame for >= 90% of active play?

The gate and how it is measured are recorded in ``training/docs/DECISIONS.md`` (2026-12-04).

``truth-set`` builds the truth: a time-uniform random sample of active-play frames (fixed seed),
written as a far-ball labeler set with whole-frame strips and NO hint, so a person places the
ball (or marks it not visible / out of play) on frames that nobody chose. Active play is the
human-set first and second halves from ``game.json`` (no kickoff guard: kickoff is play). A game
whose halves are not human-set is refused.

    python -m training.cli.render_gate truth-set \
      --game-dir "F:/Heat_2012s/2026.05.31 - vs Spencerport gold 2 (away)" --n 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from training.cli.clean_label_proposals import _write_strips, in_play_ranges, load_game

SET_TAG = "render_gate_truth"


def sample_frames(ranges: list[tuple[int, int]], n: int, seed: int) -> list[int]:
    """``n`` distinct frames drawn uniformly over the union of the inclusive ``ranges``."""
    sizes = np.asarray([hi - lo + 1 for lo, hi in ranges], dtype=np.int64)
    total = int(sizes.sum())
    if n > total:
        raise SystemExit(f"asked for {n} frames, active play has {total}")
    rng = np.random.default_rng(seed)
    picks = np.sort(rng.choice(total, size=n, replace=False))
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    out = []
    for p in picks:
        i = int(np.searchsorted(starts, p, side="right") - 1)
        out.append(int(ranges[i][0] + (p - starts[i])))
    return out


def cmd_truth_set(a) -> None:
    game_dir = Path(a.game_dir)
    gj = load_game(game_dir)
    segs = gj["segments"]
    ranges = in_play_ranges(gj, 0.0)
    frames = sample_frames(ranges, a.n, a.seed)
    inv = sorted((int(s["global_offset"]), s["seg"]) for s in segs)
    w, h = int(segs[0]["w"]), int(segs[0]["h"])
    set_id = f"{gj['game_id']}__{SET_TAG}"
    out = Path(a.out_root) / set_id
    if (out / "labels.json").exists():
        raise SystemExit(f"{out} already has labels; refusing to overwrite")
    recs = []
    for g in frames:
        i = max(k for k in range(len(inv)) if inv[k][0] <= g)
        recs.append(
            {
                "frame_idx": g,
                "file": f"f{g:06d}.jpg",
                "seg": inv[i][1],
                "f": g - inv[i][0],
                "seeded": False,
                "reason": "uniform",
                "crop_x0": 0,
                "crop_y0": 0,
                "crop_w": w,
                "crop_h": h,
                "context": [],
            }
        )
    _write_strips(game_dir, gj, out, recs, hwaccel=not a.gpu_decode)
    manifest = {
        "set": set_id,
        "game_id": gj["game_id"],
        "clip": str(game_dir),
        "frame_basis": "game.json segments global_offset + f",
        "fps": gj.get("fps"),
        "src_w": w,
        "src_h": h,
        "crop_w": w,
        "crop_h": h,
        "full_frame": True,
        "view_w": w,
        "review_all": True,
        "criteria": f"release-gate truth: {a.n} frames uniform over active play "
        f"(human halves {ranges}), seed {a.seed}; no hint",
        "hint_source": "none",
        "polygon": gj["field_polygon"],
        "polygon_source": gj.get("field_polygon_source"),
        "priority": a.priority,
        "n_frames": len(recs),
        "frames": recs,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(
        f"{set_id}: {len(recs)} frames over {sum(hi - lo + 1 for lo, hi in ranges)} active-play frames -> {out}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ts = sub.add_parser(
        "truth-set", help="time-uniform truth frames for a person to label"
    )
    ts.add_argument("--game-dir", required=True)
    ts.add_argument("--n", type=int, default=200)
    ts.add_argument("--seed", type=int, default=0)
    ts.add_argument("--out-root", default="D:/training_data/far_label")
    ts.add_argument("--priority", type=int, default=0)
    ts.add_argument(
        "--gpu-decode", action="store_true", help="hardware decode (default: CPU)"
    )
    ts.set_defaults(fn=cmd_truth_set)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
