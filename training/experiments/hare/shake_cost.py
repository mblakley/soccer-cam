"""What does it cost to measure camera shake at a smaller size, and is the picture still held steady?

The film measures wind shake on every frame from nine patches of the full-size picture. This
decodes the start of each clip once and gives the same frames to one estimator per ``--ways``: a size
(1 is full size, what the film does today), with ``f`` added to fade the patch edges before matching.
For each way it reports

- ``ms``: time per frame spent measuring, one way after another on the same frame;
- ``left``: how much the far patches (tree line) still differ from ``--gap`` frames earlier after the
  measured shake is taken out, in grey levels. ``none`` is the same with nothing taken out;
- ``off_px``: how far the correction it would apply lands from the full-size one, in source px, as
  the largest distance over the nine patch centres: median, 99th percentile and maximum.

Reads video only: no labels, no model, nothing written but the report.

Usage: python -m training.experiments.hare.shake_cost --game-dir DIR [DIR ...] --stage DIR
       --out FILE --require-clean
"""

import argparse
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from training.experiments.hare import run_version
from training.experiments.hare.common import refuse_role
from video_grouper.pipeline.steps.motion_analysis import (
    MOTION_WORKERS,
    MotionAnalysisConfig,
    MotionEstimator,
)
from video_grouper.utils.video_rotation import refuse_rotated

SCHEMA = "hare_shake_cost/1"


def luma_of(frame) -> np.ndarray:
    plane = frame.planes[0]
    rows = np.frombuffer(plane, np.uint8).reshape(plane.height, plane.line_size)
    return rows[: frame.height, : frame.width]


def moved(step) -> np.ndarray:
    """The 2x3 matrix that takes a point of the earlier frame to where it is now."""
    x, y, angle, log_scale = step
    a = math.exp(log_scale) * math.cos(angle)
    b = math.exp(log_scale) * math.sin(angle)
    return np.array([[a, -b, x], [b, a, y]])


def left_over(before, now, regions, step) -> float:
    """Mean grey-level difference of the patches once ``step`` is taken out."""
    m = moved(step)
    diffs = []
    for y, x, h, w in regions:
        local = m.copy()
        local[:, 2] += m[:, :2] @ (x, y)
        view = cv2.warpAffine(
            now, local, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        )
        inner = (slice(8, h - 8), slice(8, w - 8))
        old = before[y : y + h, x : x + w]
        diffs.append(cv2.absdiff(old[inner], view[inner]).mean())
    return float(np.mean(diffs))


def corrections(estimator) -> np.ndarray:
    """Per frame, where the applied correction puts each patch centre."""
    rows = estimator.finish("0" * 64).frames
    ones = np.column_stack([estimator.centers, np.ones(len(estimator.centers))])
    return np.stack([ones @ np.asarray(r.sampling_affine).T for r in rows])


def compare(frames, polygon, ways, gap, workers=MOTION_WORKERS) -> dict:
    """``frames``: decoded pictures in order. The first way is the one compared against."""
    config = MotionAnalysisConfig()
    tools = {
        s: MotionEstimator(
            polygon, config, "clip", phase_workers=workers, native_luma=True
        )
        for s in ways
    }
    busy, left, none = dict.fromkeys(ways, 0.0), {s: [] for s in ways}, []
    before = None
    try:
        for s, tool in tools.items():
            tool.scale = float(s.rstrip("f"))
            tool.fade_edges = s.endswith("f")
        for i, frame in enumerate(frames):
            # a different one goes first each time, so none always finds the picture in cache
            order = ways[i % len(ways) :] + ways[: i % len(ways)]
            for s in order:
                tick = time.perf_counter()
                tools[s].consume(frame, i)
                busy[s] += time.perf_counter() - tick
            if i % gap:
                continue
            now = luma_of(frame).copy()
            if before is not None:
                far = tools[ways[0]].regions[:3]
                none.append(left_over(before, now, far, (0, 0, 0, 0)))
                for s in ways:
                    step = np.sum(tools[s].deltas[-gap:], axis=0)
                    left[s].append(left_over(before, now, far, step))
            before = now
        count = len(tools[ways[0]].points)
        if count <= gap:
            raise SystemExit(f"refused: only {count} frames")
        want = corrections(tools[ways[0]])
        out = {}
        for s in ways:
            off = np.linalg.norm(corrections(tools[s]) - want, axis=2).max(axis=1)
            out[s] = {
                "ms": 1000 * busy[s] / count,
                "left": float(np.mean(left[s])),
                "off_px": [float(v) for v in (*np.percentile(off, (50, 99)), off.max())],
            }  # fmt: skip
        shake = np.linalg.norm(want - tools[ways[0]].centers, axis=2).max(axis=1)
        return {
            "frames": count,
            "none": float(np.mean(none)),
            "shake_px": [float(v) for v in (*np.percentile(shake, (50, 99)), shake.max())],
            "ways": out,
        }  # fmt: skip
    finally:
        for tool in tools.values():
            tool.close()


def pictures(path, count):
    import av  # noqa: PLC0415

    with av.open(str(path)) as source:
        video = source.streams.video[0]
        video.thread_type = "AUTO"
        for i, frame in enumerate(source.decode(video)):
            if i >= count:
                return
            refuse_rotated(frame, path)
            yield frame


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-dir", type=Path, required=True, nargs="+")
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ways", nargs="+", default=["1", "1f", "0.5f", "0.25", "0.25f"])
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--gap", type=int, default=20)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    version = run_version.capture(a)
    games = [(d, json.loads((d / "game.json").read_bytes())) for d in a.game_dir]
    for _, gj in games:
        refuse_role(gj["game_id"], "test")
    a.stage.mkdir(parents=True, exist_ok=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out = {}
    for game_dir, gj in games:
        # the middle clip: a game's first one is often the camera being set up
        clips = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
        clip = Path(game_dir) / f"{clips[len(clips) // 2]['seg']}.mp4"
        with tempfile.TemporaryDirectory(dir=a.stage) as tmp:
            copy = shutil.copyfile(clip, Path(tmp) / clip.name)
            polygon = np.asarray(gj["field_polygon"], np.float32)
            result = compare(pictures(copy, a.frames), polygon, a.ways, a.gap)
        out[gj["game_id"]] = {"clip": clip.name} | result
        print(json.dumps({"game": gj["game_id"], **result}), flush=True)
    if a.require_clean:
        run_version.check_unchanged(version)
    doc = {"schema": SCHEMA, "version": version, "games": out}
    a.out.write_text(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
