"""Score the picture a clip's camera shows: is the ball in it, how close is it, and is any of it black?

Each ``--work`` is a folder ``clip_path`` left behind. For every human mark of a visible ball, the picture
at that frame is rebuilt from the camera path (and the clip's stabilization, if given) and the ball is
inside it or not. Over the whole clip it reports the share of black, how many recorded pixels fill the
width of the picture (fewer is softer), how tall the players near the ball are in it, and how fast the
camera turns. Reads no video.

Usage: python -m training.experiments.hare.clip_view --work DIR [DIR ...] --players PLAYERS.json [...]
       --out FILE [--marks FILE] [--motion render-motion.json] --require-clean
"""

import argparse
import json
from pathlib import Path

import numpy as np

from training.cli.cohort_measure import RenderedView, clip_command, motion_report
from training.experiments.hare import run_version
from training.experiments.hare.clip_path import join

SCHEMA = "hare_clip_view/1"
NEAR_BALL_DEG = 12.0


def spread(values) -> list[float] | None:
    """The lowest tenth, middle and highest tenth."""
    return np.percentile(values, [10, 50, 90]).tolist() if len(values) else None


def player_heights(track, people, frames, width, out_width=1920) -> list[dict]:
    """Median height in the finished picture of the players near the ball, at each look."""
    rows, px_per_deg = [], width / 180
    for t, (x, y, *_) in track.items():
        near = [
            b[3] - b[1]
            for b in people.get(int(t), [])
            if np.hypot((b[0] + b[2]) / 2 - x, b[3] - y) <= NEAR_BALL_DEG * px_per_deg
        ]
        if near:
            scale = out_width / (frames[int(t)][2] * px_per_deg)
            rows.append({"y": y, "height": float(np.median(near)) * scale})
    return rows


def score(work: Path, marks: list[dict], people: dict, motion=None, step=8) -> dict:
    receipt = json.loads((work / "cpu-receipt.json").read_bytes())
    cam = json.loads((work / "clip-framer-camera-path.json").read_bytes())
    track = json.loads((work / "hare-track-evidence.json").read_bytes())["final"]
    polygon = json.loads((work / "field_polygon.json").read_bytes())["polygon"]
    size, frames = (
        (cam["src_w"], cam["src_h"]),
        [clip_command(c) for c in cam["frames"]],
    )
    view = RenderedView(polygon, *size, motion=motion)
    shown = []
    for m in marks:
        inside, margin = view.contains(frames[m["frame"]], m["source_xy"], m["frame"])
        shown.append({"frame": m["frame"], "in_frame": inside, "edge_margin": margin})
    black = np.array(
        [view.measure(frames[t], t).blank_fraction for t in range(0, len(frames), step)]
    )
    by_place = sorted(
        player_heights(track, people, frames, size[0]), key=lambda r: r["y"]
    )
    third = len(by_place) // 3
    turning = motion_report(
        RenderedView(polygon, *size), frames[::step], cam["fps"] / step
    )
    return {
        "work": work.name,
        "framing": receipt.get("framing"),
        "marks": len(shown),
        "in_picture": sum(r["in_frame"] for r in shown),
        "black_mean": float(black.mean()),
        "black_most": float(black.max()),
        "looks_with_black": float((black > 0.001).mean()),
        "recorded_px_across": spread([f[2] * size[0] / 180 for f in frames]),
        "player_height": {
            "far": spread([r["height"] for r in by_place[:third]]),
            "near": spread([r["height"] for r in by_place[len(by_place) - third :]]),
        },
        "turning": {
            k: turning[k]
            for k in ("p95_deg_s", "p95_accel_deg_s2", "reversals_per_min")
        },
        "samples": shown,
    }


def main(argv=None):
    from training.experiments.hare.film_score import Steadied  # noqa: PLC0415
    from video_grouper.pipeline.steps.render_motion import RenderMotion  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, nargs="+", required=True)
    ap.add_argument("--players", type=Path, nargs="+", required=True)
    ap.add_argument("--marks", type=Path)
    ap.add_argument("--motion", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    sources = {
        json.loads((w / "cpu-receipt.json").read_bytes())["source_sha256"]
        for w in a.work
    }
    if len(sources) != 1:
        raise SystemExit("refused: these paths are of different videos")
    motion = None
    if a.motion:
        saved = RenderMotion.model_validate(json.loads(a.motion.read_bytes()))
        if saved.input_sha256 not in sources:
            raise SystemExit("refused: the stabilization is of another video")
        motion = Steadied(saved)
    people = join(a.players)[1]
    rows = []
    for i, work in enumerate(a.work):
        run_version.progress(f"path {i + 1} of {len(a.work)}")
        doc = json.loads((a.marks or work / "marks.json").read_bytes())
        marks = [
            m for m in doc["samples"] if m["state"] == "ball" and m.get("source_xy")
        ]
        rows.append(score(work, marks, people, motion))
        print(json.dumps({k: v for k, v in rows[-1].items() if k != "samples"}))
    if a.require_clean:
        run_version.check_unchanged(version)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"schema": SCHEMA, "version": version, "paths": rows}))


if __name__ == "__main__":
    main()
