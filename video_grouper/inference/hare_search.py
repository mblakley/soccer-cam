"""The Hare: a small model that searches the whole field for the ball, 256 px crops at a time.

The model folder holds ``hare.onnx``, its ``manifest.json`` (the input it was trained on and its digest) and
``scorer.json`` (see :mod:`video_grouper.inference.hare_scorer`). Its input is the frame in colour, and two frames
beside it in grey with their difference from it; it answers a heat map and the offset within each heat cell.
"""

from __future__ import annotations

import json
import math
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MARGIN = (
    200.0  # px beyond the field outline that is searched and from which a find is kept
)
#: how far beyond the outline a crop must reach to be left out by ``skip_far``
FAR_CROPS_PX = 100.0
MODEL_FILES = ("hare.onnx", "manifest.json", "scorer.json")
BATCH = 8  # every run holds this many crops: a new input size makes a GPU runtime set itself up again
STEP = 192  # px between crop corners
SPACING = 30.0  # two finds closer than this are one object
FLOOR = 0.05  # weaker peaks are not finds
STRIDE = 4  # one heat cell per 4 crop px
_LEVELS = (np.arange(256, dtype=np.float32) / 255.0 - 0.5) * 4.0

Find = list[float]  # x, y, score


def _edge_px(polygon: np.ndarray, x: float, y: float) -> float:
    return cv2.pointPolygonTest(polygon, (float(x), float(y)), True)


def timestamp_region(
    width: int, height: int
) -> tuple[float, float, float, float] | None:
    """The band of the clock a Reolink Duo panorama burns into its picture, top right; no find is taken there."""
    if width < 1920 or width * 9 != height * 32:
        return None
    return width * 0.8, height * (24 / 2160), float(width), height * (152 / 2160)


def _in(x: float, y: float, box: tuple[float, float, float, float] | None) -> bool:
    return box is not None and box[0] <= x < box[2] and box[1] <= y < box[3]


def comes_near(x: int, y: int, crop: int, polygon: np.ndarray, reach: float) -> bool:
    """Whether any part of the crop centred on ``(x, y)`` lies within ``reach`` px of the field: inside its outline
    or that near to it."""
    x0, y0 = x - crop // 2, y - crop // 2
    x1, y1 = x0 + crop, y0 + crop
    if any(_edge_px(polygon, cx, cy) >= -reach for cx in (x0, x1) for cy in (y0, y1)):
        return True
    corners = [(float(px), float(py)) for px, py in polygon]
    if any(
        math.hypot(max(x0 - px, 0, px - x1), max(y0 - py, 0, py - y1)) <= reach
        for px, py in corners
    ):
        return True
    box = (x0, y0, crop + 1, crop + 1)
    return any(
        cv2.clipLine(box, (round(ax), round(ay)), (round(bx), round(by)))[0]
        for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1], strict=True)
    )


def search_grid(
    width: int, height: int, crop: int, polygon: np.ndarray, skip_far: bool = False
) -> list[tuple[int, int]]:
    """Crop centres that cover the field and ``MARGIN`` px around it; with ``skip_far``, without the crops that
    lie wholly more than ``FAR_CROPS_PX`` beyond the outline."""

    def centres(size: int) -> list[int]:
        return sorted(
            {
                min(v, size - crop) + crop // 2
                for v in range(0, size - crop + STEP, STEP)
            }
        )

    reach = MARGIN + crop * math.sqrt(0.5)
    return [
        (x, y)
        for y in centres(height)
        for x in centres(width)
        if _edge_px(polygon, x, y) >= -reach
        and (not skip_far or comes_near(x, y, crop, polygon, FAR_CROPS_PX))
    ]


def crop_input(
    views: dict[int, np.ndarray], offsets: list[int], out: np.ndarray
) -> None:
    """One crop's channels into ``out``: RGB of the frame, then for each other frame its grey and its difference."""
    for k in range(3):  # RGB from BGR
        cv2.LUT(cv2.extractChannel(views[0], 2 - k), _LEVELS, dst=out[k])
    now = cv2.LUT(cv2.cvtColor(views[0], cv2.COLOR_BGR2GRAY), _LEVELS)
    for i, offset in enumerate(o for o in offsets if o != 0):
        grey = out[3 + 2 * i]
        cv2.LUT(cv2.cvtColor(views[offset], cv2.COLOR_BGR2GRAY), _LEVELS, dst=grey)
        cv2.subtract(grey, now, dst=out[4 + 2 * i])


def peaks(heat: np.ndarray, offset: np.ndarray) -> list[tuple[float, float, float]]:
    """Every local maximum (3x3) of ``FLOOR`` or more, as ``(x, y, score)`` in crop px."""
    h = np.asarray(heat, np.float32)
    top = (h == cv2.dilate(h, np.ones((3, 3), np.uint8))) & (h >= FLOOR)
    ys, xs = np.nonzero(top)
    return [
        (
            float((xs[i] + 0.5 + offset[0, ys[i], xs[i]]) * STRIDE),
            float((ys[i] + 0.5 + offset[1, ys[i], xs[i]]) * STRIDE),
            float(h[ys[i], xs[i]]),
        )
        for i in np.argsort(-h[ys, xs])
    ]


def ranked(found: list[tuple], polygon: np.ndarray) -> list[Find]:
    """The finds on or near the field, best first, one per object."""
    keep: list[tuple] = []
    for p in sorted(found, key=lambda p: -p[2]):
        if _edge_px(polygon, p[0], p[1]) >= -MARGIN and all(
            math.dist(p[:2], q[:2]) > SPACING for q in keep
        ):
            keep.append(p)
    return [list(map(float, p[:3])) for p in keep]


def bundled_model() -> Path | None:
    """The folder of the small model that comes with Soccer-Cam, or None where it is missing."""
    roots = [Path(__file__).resolve().parents[1] / "models"]
    if bundle := getattr(sys, "_MEIPASS", None):  # the installed program
        roots.insert(0, Path(bundle) / "models")
    for root in roots:
        folder = root / "fast_search"
        if all((folder / name).is_file() for name in MODEL_FILES):
            return folder
    return None


def read_manifest(folder: Path) -> tuple[dict, str]:
    """The model's input description and digest; refuses a model this module cannot feed."""
    manifest = json.loads((folder / "manifest.json").read_bytes())
    spec = manifest["input"]
    unsupported = ("pos", "pre", "extra", "ball_px", "colour_all")
    if not spec.get("diff") or any(spec.get(name) for name in unsupported):
        raise ValueError("hare: this model's input is not supported")
    digest = manifest["onnx_sha256"]
    if sha256((folder / "hare.onnx").read_bytes()).hexdigest() != digest:
        raise ValueError("hare: hare.onnx does not match its manifest")
    return spec, digest


class HareSearch:
    """Whole-field search of one video. ``search`` needs the pictures at ``offsets`` around the frame."""

    def __init__(
        self,
        session: Any,
        spec: dict,
        polygon: np.ndarray,
        width: int,
        height: int,
        skip_far: bool = False,
        batch: int = BATCH,
        threads: int = 1,
    ):
        """``batch``: the crops the session takes a run. With several ``threads`` crops are cut on that many, and
        the next batch is cut while the session works on the last; the finds are the same."""
        self.session = session
        self.offsets: list[int] = list(spec["offsets"])
        self.crop: int = spec["crop"]
        self.polygon = np.asarray(polygon, np.float32)
        self.stamp = timestamp_region(width, height)
        self.size = width, height
        self.grid = search_grid(width, height, self.crop, self.polygon, skip_far)
        channels = 3 + 2 * sum(o != 0 for o in self.offsets)
        self._cutters = self._runner = None
        if threads > 1:
            self._cutters = ThreadPoolExecutor(threads, "cut")
            self._runner = ThreadPoolExecutor(1, "search")
        shape = (batch, channels, self.crop, self.crop)
        # One is filled while the session reads the other.
        self._batches = [
            np.empty(shape, np.float32) for _ in range(2 if self._runner else 1)
        ]

    def search(self, pictures: dict[int, np.ndarray]) -> list[Find]:
        """``pictures`` maps each of ``offsets`` to its BGR frame; finds of the whole field, best first."""
        width, height = self.size
        c = self.crop
        corners = [
            (
                int(np.clip(x - c // 2, 0, width - c)),
                int(np.clip(y - c // 2, 0, height - c)),
            )
            for x, y in self.grid
        ]
        found: list[tuple] = []
        size = len(self._batches[0])
        running: tuple[Future, list] | None = None
        for k, at in enumerate(range(0, len(corners), size)):
            part = corners[at : at + size]
            batch = self._batches[k % len(self._batches)]
            self._cut(pictures, part, batch)
            if self._runner is None:
                found += self._finds(part, *self._run(batch))
                continue
            if running is not None:
                found += self._finds(running[1], *running[0].result())
            running = self._runner.submit(self._run, batch), part
        if running is not None:
            found += self._finds(running[1], *running[0].result())
        return ranked(found, self.polygon)

    def _cut(self, pictures: dict[int, np.ndarray], part: list, batch: Any) -> None:
        c = self.crop

        def one(i: int) -> None:
            x0, y0 = part[i]
            views = {o: pictures[o][y0 : y0 + c, x0 : x0 + c] for o in self.offsets}
            crop_input(views, self.offsets, batch[i])

        list((self._cutters.map if self._cutters else map)(one, range(len(part))))
        batch[len(part) :] = batch[0]

    def _run(self, batch: np.ndarray) -> Any:
        return self.session.run(["heat", "offset"], {"crops": batch})

    def _finds(self, part: list, heat: Any, offset: Any) -> list[tuple]:
        return [
            (x0 + x, y0 + y, score)
            for i, (x0, y0) in enumerate(part)
            for x, y, score in peaks(heat[i, 0], offset[i])
            if not _in(x0 + x, y0 + y, self.stamp)
        ]

    def close(self) -> None:
        for pool in (self._cutters, self._runner):
            if pool is not None:
                pool.shutdown()
