"""What does it cost to measure camera shake at a smaller size, and is the picture still held steady?

The film measures wind shake on every frame from nine patches of the full-size picture. This
decodes the start of each clip once and gives the same frames to one estimator per ``--ways``: a size
(1 is full size, what the film does today), with ``f`` added to fade the patch edges before matching,
``s4`` or ``s16`` to match only the middle quarter or sixteenth of each patch (smaller patches are
trimmed to sizes that match without a half-pixel error, see ``even_size``), and ``a`` to match every
frame with one earlier frame, the anchor, and not with the frame just before it. The camera is fixed,
so an anchor cannot drift. It is replaced when the picture has changed too much to match it well.
``r`` (as in ``1r``) is the same matching as today's, but keeps each frame's transform for the next pair
in place of computing it twice. ``k`` follows a few hundred points in each patch and takes their middle
movement, in place of matching the whole patch.
For each way it reports

- ``ms``: time per frame spent measuring, one way after another on the same frame;
- ``left``: how much the far patches (tree line) still differ from ``--gap`` frames earlier after the
  measured shake is taken out, in grey levels. ``none`` is the same with nothing taken out;
- ``seen``: how much the far patches differ between neighbouring frames of the corrected picture, which
  is the shake a viewer would see, in grey levels. ``seen_none`` is the same without correction;
- ``off_px``: how far the correction it would apply lands from the full-size one, in source px, as
  the largest distance over the nine patch centres: median, 99th percentile and maximum.

Reads video only: no labels, no model, nothing written but the report.

Usage: python -m training.experiments.hare.shake_cost --game-dir DIR [DIR ...] --stage DIR
       --out FILE --require-clean
"""

import argparse
import json
import math
import re
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import scipy.fft

from training.experiments.hare import run_version
from training.experiments.hare.common import refuse_role
from video_grouper.pipeline.steps.motion_analysis import (
    MOTION_WORKERS,
    MotionAnalysisConfig,
    MotionEstimator,
)
from video_grouper.utils.video_rotation import refuse_rotated

SCHEMA = "hare_shake_cost/1"


def even_size(length: int, scale: float) -> int:
    """The largest size up to ``length`` whose match at ``scale`` has no half-pixel error.

    ``cv2.phaseCorrelate`` pads a picture to a fast size. When that is an odd number, it reports a
    shift of half a pixel for a picture matched with itself (650 px becomes 675)."""
    side = int(length * scale) // 2 * 2
    while cv2.getOptimalDFTSize(side) != side:
        side -= 2
    return round(side / scale)


def spectrum(picture: np.ndarray) -> np.ndarray:
    size = [cv2.getOptimalDFTSize(v) for v in picture.shape]
    return scipy.fft.rfft2(picture, size)


def match_spectra(before, now, size) -> tuple[tuple[float, float], float]:
    """What ``cv2.phaseCorrelate`` returns for two pictures, from their ``spectrum``. ``size`` is the
    padded one and must be even."""
    cross = before * np.conj(now)
    cross /= np.abs(cross) + np.finfo(np.float32).eps
    surface = scipy.fft.irfft2(cross, size, overwrite_x=True)
    middle = np.asarray(size) // 2
    peak = (np.asarray(np.unravel_index(surface.argmax(), size)) + middle) % size
    # cv2 weighs the 5 x 5 values around the peak, inside the picture with zero shift in the middle
    rows, cols = (
        np.arange(max(0, p - 2), min(n, p + 3)) for p, n in zip(peak, size, strict=True)
    )
    near = surface[np.ix_((rows - middle[0]) % size[0], (cols - middle[1]) % size[1])]
    total = float(near.sum())
    y = float(near.sum(1) @ rows) / total
    x = float(near.sum(0) @ cols) / total
    return (float(middle[1] - x), float(middle[0] - y)), total


def tracked(before, now, most=300) -> tuple[tuple[float, float], float]:
    """The middle movement of points that can be followed to ``now`` and back, and the share that can."""
    a, b = (np.clip(p, 0, 255).astype(np.uint8) for p in (before, now))
    points = cv2.goodFeaturesToTrack(a, most, 0.01, 8)
    if points is None:
        return (0.0, 0.0), 0.0
    look = {"winSize": (21, 21), "maxLevel": 2}
    there, found, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, **look)
    back, again, _ = cv2.calcOpticalFlowPyrLK(b, a, there, None, **look)
    kept = (found.ravel() == 1) & (again.ravel() == 1)
    kept &= np.linalg.norm((back - points).reshape(-1, 2), axis=1) < 0.3
    if kept.sum() < 10:
        return (0.0, 0.0), 0.0
    x, y = np.median((there - points).reshape(-1, 2)[kept], axis=0)
    return (float(x), float(y)), float(kept.mean())


class Way(MotionEstimator):
    """One way to measure: ``0.5f`` is half size with faded edges, ``1as4`` full size, anchored,
    on the middle quarter of each patch."""

    def __init__(self, name, polygon, workers):
        super().__init__(
            polygon,
            MotionAnalysisConfig(),
            "clip",
            phase_workers=workers,
            native_luma=True,
        )
        self.follows = name == "k"
        name = "1" if self.follows else name
        parts = re.fullmatch(r"([\d.]+)(r?)(a?)(f?)(?:s(4|16))?", name)
        if not parts:
            raise SystemExit(f"refused: unknown way {name!r}")
        self.scale = float(parts[1])
        self.reuse, self.anchored = bool(parts[2]), bool(parts[3])
        if self.reuse and self.anchored:
            raise SystemExit("refused: r and a cannot be used together")
        self.fade_edges = bool(parts[4])
        self.shrink = int(math.sqrt(int(parts[5] or 1)))
        self.spectra: list[np.ndarray] = []
        self.anchor: list[np.ndarray] = []
        self.anchors = 0
        self.good = 0.0  # how well the anchor matched the frame right after it
        self.base = self.last = np.zeros(4)

    def _set_geometry(self, width, height, time_base):
        super()._set_geometry(width, height, time_base)
        k = self.shrink
        whole = self.regions
        self.regions = []
        for y, x, h, w in whole:
            sides = h // k, w // k
            if k > 1 or self.scale < 1:
                sides = tuple(even_size(v, self.scale) for v in sides)
            corner = y + (h - sides[0]) // 2, x + (w - sides[1]) // 2
            self.regions.append((*corner, *sides))
        self.centers = np.asarray(
            [(x + w / 2, y + h / 2) for y, x, h, w in self.regions], np.float32
        )

    def _matches(self, current):
        if self.follows:
            run = map if self._phase_pool is None else self._phase_pool.map
            return run(tracked, self.previous, current)
        if not self.reuse:
            return super()._matches(current)
        run = map if self._phase_pool is None else self._phase_pool.map
        before = self.spectra or list(run(spectrum, self.previous))

        def job(old, picture):
            new = spectrum(picture)
            size = [cv2.getOptimalDFTSize(v) for v in picture.shape]
            return new, match_spectra(old, new, size)

        done = list(run(job, before, current))
        self.spectra = [new for new, _ in done]
        return [found for _, found in done]

    def _delta(self, current):
        if not self.anchored:
            return super()._delta(current)
        if not self.anchor:
            self.anchor, self.anchors = current, 1
            return (0.0, 0.0, 0.0, 0.0)
        self.previous = self.anchor
        step = np.asarray(super()._delta(current))
        match = float(np.median(self.responses))
        self.good = self.good or match
        now = self.base + step if step.any() else self.last
        if not step.any() or match < self.good / 2:
            self.anchor, self.base, self.good = current, now, 0.0
            self.anchors += 1
        delta, self.last = now - self.last, now
        return tuple(float(v) for v in delta)


def luma_of(frame) -> np.ndarray:
    plane = frame.planes[0]
    rows = np.frombuffer(plane, np.uint8).reshape(plane.height, plane.line_size)
    return rows[: frame.height, : frame.width]


def cut(luma, regions, pad=40) -> list[tuple]:
    """Copies of the regions with room around them: ``(x0, y0, pixels)``."""
    out = []
    for y, x, h, w in regions:
        y0, x0 = max(0, y - pad), max(0, x - pad)
        out.append((x0, y0, luma[y0 : y + h + pad, x0 : x + w + pad].copy()))
    return out


def patch(luma, matrix, region, corner=(0, 0)) -> np.ndarray:
    """What ``region`` shows when each of its points is read at ``matrix`` of that point.
    ``corner``: where ``luma`` starts in the full picture."""
    y, x, h, w = region
    local = np.array(matrix, float)
    local[:, 2] += local[:, :2] @ (x, y) - np.asarray(corner)
    return cv2.warpAffine(
        luma,
        local,
        (w, h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def differ(a, b) -> float:
    return float(cv2.absdiff(a[8:-8, 8:-8], b[8:-8, 8:-8]).mean())


def moved(step) -> np.ndarray:
    """The 2x3 matrix that takes a point of the earlier frame to where it is now."""
    x, y, angle, log_scale = step
    a = math.exp(log_scale) * math.cos(angle)
    b = math.exp(log_scale) * math.sin(angle)
    return np.array([[a, -b, x], [b, a, y]])


def left_over(before, now, regions, step) -> float:
    """Mean grey-level difference of the patches once ``step`` is taken out."""
    still = moved((0, 0, 0, 0))
    return float(
        np.mean(
            [
                differ(patch(before, still, r), patch(now, moved(step), r))
                for r in regions
            ]
        )
    )


def seen_shake(pairs, matrices, regions) -> float:
    """Mean difference between neighbouring corrected frames; ``pairs`` is ``{i: (cuts of
    frame i, cuts of the next)}``."""
    return float(
        np.mean(
            [
                differ(
                    patch(a[2], matrices[i], r, a[:2]),
                    patch(b[2], matrices[i + 1], r, b[:2]),
                )
                for i, (now, then) in pairs.items()
                for a, b, r in zip(now, then, regions, strict=True)
            ]
        )
    )


def corrections(estimator) -> np.ndarray:
    """Per frame, the 2x3 matrix the film would apply."""
    return np.stack(
        [np.asarray(r.sampling_affine) for r in estimator.finish("0" * 64).frames]
    )


def lands(matrices, points) -> np.ndarray:
    """``[frame, point, xy]``: where each frame's matrix puts the points."""
    ones = np.column_stack([points, np.ones(len(points))])
    return np.einsum("pk,fxk->fpx", ones, matrices)


def compare(frames, polygon, ways, gap, workers=MOTION_WORKERS) -> dict:
    """``frames``: decoded pictures in order. The first way is the one compared against."""
    if ways[0] != "1":
        raise SystemExit("refused: the first way must be 1, today's method")
    tools = {s: Way(s, polygon, workers) for s in ways}
    pairs: dict[int, tuple] = {}
    held: dict[int, list] = {}
    far: list[tuple] = []
    busy, left, none = dict.fromkeys(ways, 0.0), {s: [] for s in ways}, []
    before = None
    try:
        for i, frame in enumerate(frames):
            # a different one goes first each time, so none always finds the picture in cache
            order = ways[i % len(ways) :] + ways[: i % len(ways)]
            for s in order:
                tick = time.perf_counter()
                tools[s].consume(frame, i)
                busy[s] += time.perf_counter() - tick
            if i % gap == 1:
                pairs[i - 1] = held.pop(i - 1), cut(luma_of(frame), far)
            if i % gap:
                continue
            now = luma_of(frame).copy()
            far = list(tools["1"].regions[:3])
            held[i] = cut(now, far)
            if before is not None:
                none.append(left_over(before, now, far, (0, 0, 0, 0)))
                for s in ways:
                    step = np.sum(tools[s].deltas[-gap:], axis=0)
                    left[s].append(left_over(before, now, far, step))
            before = now
        count = len(tools[ways[0]].points)
        if count <= gap:
            raise SystemExit(f"refused: only {count} frames")
        centers = tools["1"].centers
        made = {s: corrections(tools[s]) for s in ways}
        want = lands(made["1"], centers)
        still = np.repeat(moved((0, 0, 0, 0))[None], count, axis=0)
        out = {}
        for s in ways:
            off = np.linalg.norm(lands(made[s], centers) - want, axis=2).max(axis=1)
            out[s] = {
                "ms": 1000 * busy[s] / count,
                "left": float(np.mean(left[s])),
                "seen": seen_shake(pairs, made[s], far),
                "anchors": tools[s].anchors,
                "off_px": [float(v) for v in (*np.percentile(off, (50, 99)), off.max())],
            }  # fmt: skip
        shake = np.linalg.norm(want - centers, axis=2).max(axis=1)
        return {
            "frames": count,
            "none": float(np.mean(none)),
            "seen_none": seen_shake(pairs, still, far),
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
    ap.add_argument("--ways", nargs="+", default=["1", "1fs4", "0.5", "0.5f"])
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
