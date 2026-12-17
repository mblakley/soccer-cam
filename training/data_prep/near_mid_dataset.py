"""Dataset for a near/mid ball detector: big, clear balls where the router expects 12 px or more.

The round-5 near detector (EXPERIMENTS EXP-HYB-01) trains on native rows 832-2048 at half scale and
is routed only where ``world_geometry`` expects a ball of 14 px or more. The near/mid model is a
cheap pass for close, big, clear balls; small and far balls stay with B. This builder keeps round
5's rows and adds the frames it lacked, on a canvas cut from geometry instead of fixed rows:

- **Canvas.** The product's own: ``NearCanvas.for_game(source_size, field_polygon)`` from
  ``video_grouper.inference.near_detector``, called, not reimplemented (``BandCanvas`` subclasses it
  and only adds training helpers), so training and inference cannot drift. Per game: the field
  polygon's rows with a 15% margin, full width, at most 3840 wide, padded right and bottom to a
  multiple of 32 with grey 114.
- **Near/mid band.** A game's band top is the highest field row at which
  ``build_field_geometry(polygon, image_size=...)`` (the path the router uses) expects a ball of
  ``THRESHOLD_PX`` or more. It picks the positive frames; it does not cut the canvas.
- **Positives.** Every known ball position on a frame whose position the builder can trust:
  human-set label rows moved to their judged frame (``frame_fix``) or written under the on-frame rule
  (DECISIONS 2026-12-09 (e), from that date on); round 5's training rows (those round 3/4
  registered against a B tile are registered again on the decoded frame); detector B's tile labels,
  each registered against its tile on the decoded frame; and labels from detector B's half runs
  (``machine_balls``), filtered and capped. A row whose only sources are B tiles or round 5 is
  dropped when its registration fails. A ball is a target when it lies on the canvas with an
  expected diameter of at least ``THRESHOLD_PX``; a frame with a target is a positive. Every other
  known ball on the stored crop (below ``THRESHOLD_PX``, or off the near/mid band) is an ignore
  region (``ignore_region``: the ball box grown generously), with no positive and no background
  loss, so no known ball is ever taught as background. A box whose ball EXP-HYB-07 could not measure
  because it merged with something or its estimates spread (occluded or ambiguous), and a machine
  label the frame measure could not confirm, get weight ``AMBIGUOUS_WEIGHT``; every other box
  weight 1.
- **Box size.** Side ``1.2 x d``: d is a size a person drew, else EXP-HYB-07's ball measure on the
  decoded frame, else EXP-HYB-07's measure on B's tile, else the router's expected diameter (which
  measures about 1.2x too small on the near field). The source is recorded per box.
- **Hard background.** On machine-label frames, B's other responses at least ``HARD_AWAY_PX`` from
  every box, by category (static spot, head, off field, on field other). A spot of any category
  (B's or Near's) that the image shows as a ball is an ignore region, never a negative: still and
  spare balls are real balls.
- **Negatives.** Round 4's background canvases, round 5's far scenes and trusted human label rows
  (at most ``NEGATIVES_PER_GAME`` per game, ``NEGATIVE_GAP_FRAMES`` from any positive): frames with
  no target. Their known balls are ignore regions.
- **Held out.** ``HELD_OUT`` games are dropped before any of their label files is opened, and every
  written row is checked again; any held-out frame in the output stops the build.

Crops are stored at native resolution, full width, from ``MARGIN_PX`` above the canvas rows to
``MARGIN_PX`` below them (clipped to the frame), so training can move the canvas origin by up to
``JITTER_CANVAS_PX`` canvas px either way, sub-pixel included, before resizing (``jittered_canvas``).
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from video_grouper.inference.near_detector import NearCanvas
from video_grouper.inference.world_geometry import build_field_geometry, polygon_sha256

SCHEMA = "near_mid_dataset/2"  # /2: crops stored at canvas scale (canvas_crop)
THRESHOLD_PX = 12.0
ALTERNATE_THRESHOLDS_PX = (10.0, 14.0)
MIN_DIAMETER_PX = 10.0
AMBIGUOUS_WEIGHT = 0.5
IGNORE_GROWTH = 2.0  # an ignore region's side over its ball box's
IGNORE_MIN_MARGIN_PX = (
    16.0  # native px an ignore region adds at least on each side of the ball box
)
IGNORE_FALLBACK_D_PX = 30.0  # diameter for an ignore region when no size is known
AMBIGUOUS_MEASURE = ("touches_window", "spread")
JITTER_CANVAS_PX = 32
BOX_FACTOR = 1.2
MARGIN_PX = 72  # native rows kept above and below the canvas rows for origin jitter (checked per game)
STRIDE = 32
GRID_PX = 8
SAME_BALL_PX = 6.0
NEGATIVE_GAP_FRAMES = 10
NEGATIVES_PER_GAME = 30
ON_FRAME_RULE_DATE = "2026-12-09"  # DECISIONS 2026-12-09 (e): rows written from then on sit on the judged frame
REGISTRATION_NCC = 0.70
REGISTRATION_SHIFT_PX = 2
MIN_FREE_RAM_BYTES = 4 * 1024**3
JPEG_QUALITY = 95
ROUND5_BAND_TOP = 832
ROUND5_BAND_SCALE = 0.5

# Games never read for training. Each entry is (date, opponent words): a game id matches when it has
# that date and those words, so variants of one recording (a ``_14.40`` suffix) are caught too.
HELD_OUT = {
    ("2026.06.08", "Hilton"): "frozen",
    ("2026.05.31", "Spencerport"): "gate game",
    ("2026.07.12", "Niagara"): "gate game",
    ("2026.07.06", "Chili"): "gate game; tuning",
    ("2026.06.10", "Lakefront"): "development window",
    ("2026.05.31", "West_Seneca"): "development window",
    (
        "2026.03.21",
        "Cuyahoga",
    ): "development window; in the round-5 checkpoint's training rows",
    ("2026.06.06", "Fairport"): "round-5 transfer game",
    ("2026.06.06", "Lakefront_SC_Sullivan"): "frozen",
    ("2026.05.09", "Cleveland"): "near-detector validation; tuning",
    ("2026.06.01", "Pittsford"): "near-detector validation",
    ("2026.05.07", "Pittsford"): "held out by the coordinator",
    ("2026.06.07", "BU15"): "round-5 never-train list",
    ("2026.06.15", "Irondequoit"): "tuning",
    ("2026.06.07", "Lakefront"): "tuning",
    ("2026.05.27", "Chili"): "tuning; spent transfer game",
}


class HeldOutGameError(ValueError):
    """A held-out game reached the training set."""


def held_out_reason(game_id: str) -> str | None:
    """Why ``game_id`` is held out, or ``None``."""
    for (date, words), reason in HELD_OUT.items():
        if f"__{date}" in game_id and f"_vs_{words}" in game_id:
            return reason
    return None


def assert_no_held_out(game_ids) -> None:
    """Stop the build if any id is a held-out game."""
    bad = sorted({g for g in game_ids if held_out_reason(g)})
    if bad:
        raise HeldOutGameError(f"held-out games in the training set: {bad}")


# ---- canvas ---------------------------------------------------------------------------------


def field_grid(polygon, source_size, step: int = GRID_PX) -> np.ndarray:
    """Pixel centres on a ``step`` grid inside the field polygon."""
    w, h = source_size
    poly = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    xs, ys = np.meshgrid(np.arange(step / 2, w, step), np.arange(step / 2, h, step))
    pts = np.c_[xs.ravel(), ys.ravel()]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.rint(poly).astype(np.int32)], 1)
    inside = mask[pts[:, 1].astype(int), pts[:, 0].astype(int)] > 0
    return pts[inside]


def game_geometry(polygon, source_size):
    """The router's geometry for one game (``ball_detect`` builds it the same way)."""
    return build_field_geometry(
        np.asarray(polygon, dtype=np.float64), image_size=tuple(source_size)
    )


def band_top(
    geometry, polygon, source_size, threshold: float
) -> tuple[int, float] | None:
    """``(top row, smallest expected diameter in the band)`` for one game, or ``None`` when the
    geometry is neutral or no field pixel reaches ``threshold``. The band is every field pixel the
    router would accept (expected diameter >= ``threshold``); its top is the highest such row."""
    if not geometry.valid:
        return None
    pts = field_grid(polygon, source_size)
    if not len(pts):
        return None
    d = geometry.expected_ball_diameter_px(pts)
    ok = np.isfinite(d) & (d >= threshold)
    if not ok.any():
        return None
    top = int(math.floor(pts[ok, 1].min() - GRID_PX / 2))
    return max(0, top), float(d[ok].min())


@dataclass(frozen=True)
class BandCanvas(NearCanvas):
    """The product's Near canvas (``NearCanvas``; build it with ``BandCanvas.for_game``, the
    product's own function) with the helpers training needs. Rows ``band_rows`` at full width,
    resized to ``content_size`` (``scale`` = (sx, sy)) and padded to ``size``."""

    @property
    def top(self) -> int:
        return self.band_rows[0]

    @property
    def bottom(self) -> int:
        return self.band_rows[1]

    def product(self) -> NearCanvas:
        """The same canvas as the product's class."""
        return NearCanvas(self.source_size, self.band_rows, self.content_size)

    def spec(self) -> dict:
        """The ``field_v1`` record ``NearCanvas.from_artifact`` reads, plus the padded size."""
        return {
            "mode": "field_v1",
            "source_size": list(self.source_size),
            "band_rows": list(self.band_rows),
            "content_size": list(self.content_size),
            "size": list(self.size),
        }

    def to_canvas(self, xy, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
        """Native points to canvas points, for a canvas origin moved by ``(dx, dy)`` canvas px."""
        sx, sy = self.scale
        p = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        return np.c_[p[:, 0] * sx - dx, (p[:, 1] - self.top) * sy - dy]


def jittered_canvas(
    crop: np.ndarray,
    crop_top: int,
    canvas: BandCanvas,
    dx: float = 0.0,
    dy: float = 0.0,
) -> np.ndarray:
    """The model input with its origin moved by ``(dx, dy)`` canvas px (any real values).

    The whole-source-pixel part of the move shifts a native window of the canvas rows' size; the
    window is resized as the product's ``band_canvas`` resizes; the remaining sub-pixel part is a
    linear resample on the canvas. ``dx = dy = 0`` gives ``band_canvas(frame, canvas)`` bit for bit.
    Area outside the frame is grey (114); the crop must hold every frame row the window needs."""
    w, h = canvas.source_size
    top, bottom = canvas.band_rows
    sx, sy = canvas.scale
    crop_bottom = crop_top + crop.shape[0]
    if crop.shape[1] != w or crop_top > top or crop_bottom < bottom or crop_bottom > h:
        raise ValueError("crop does not hold the canvas rows")
    ox, oy = dx / sx, top + dy / sy
    ix, iy = math.floor(ox), math.floor(oy)
    win_w, win_h = w, bottom - top
    y0, y1 = max(iy, 0), min(iy + win_h, h)
    if (y0 < crop_top and y0 < y1) or y1 > crop_bottom:
        raise ValueError("origin moved outside the stored crop")
    window = np.full((win_h, win_w, 3), 114, np.uint8)
    x0, x1 = max(ix, 0), min(ix + win_w, w)
    if x1 > x0 and y1 > y0:
        window[y0 - iy : y1 - iy, x0 - ix : x1 - ix] = crop[
            y0 - crop_top : y1 - crop_top, x0:x1
        ]
    content = (
        window
        if window.shape[:2] == canvas.content_size[::-1]
        else cv2.resize(window, canvas.content_size, interpolation=cv2.INTER_AREA)
    )
    image = np.full((canvas.size[1], canvas.size[0], 3), 114, np.uint8)
    image[: content.shape[0], : content.shape[1]] = content
    fx, fy = (ox - ix) * sx, (oy - iy) * sy
    if fx or fy:
        m = np.float32([[1, 0, -fx], [0, 1, -fy]])
        image = cv2.warpAffine(
            image,
            m,
            canvas.size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(114, 114, 114),
        )
    return image


def canvas_crop(image: np.ndarray, canvas: BandCanvas) -> tuple[np.ndarray, int]:
    """The stored crop of a frame: the product's ``band_canvas`` content (its first
    ``content_size`` rows and columns, from the product's own function, so bit for bit), then the
    native rows below the band, to ``MARGIN_PX`` past it (frame bottom at most), resized at the same
    scale, so the origin can move down by ``JITTER_CANVAS_PX``. Returns the crop and the native row
    its last row reaches (exclusive)."""
    from video_grouper.inference.near_detector import band_canvas  # noqa: PLC0415

    cw, ch = canvas.content_size
    crop = band_canvas(image, canvas.product())[:ch, :cw]
    end = min(canvas.source_size[1], canvas.bottom + MARGIN_PX)
    if end > canvas.bottom:
        rows = round((end - canvas.bottom) * canvas.scale[1])
        below = cv2.resize(
            image[canvas.bottom : end], (cw, rows), interpolation=cv2.INTER_AREA
        )
        crop = np.vstack([crop, below])
    return np.ascontiguousarray(crop), end


def canvas_crop_input(
    crop: np.ndarray,
    native_end: int,
    canvas: BandCanvas,
    dx: float = 0.0,
    dy: float = 0.0,
) -> np.ndarray:
    """The model input from a stored canvas-scale crop (``canvas_crop``) with the origin moved by
    ``(dx, dy)`` canvas px: the whole-pixel part shifts a window of the crop, the rest is a linear
    resample, as ``jittered_canvas`` does on native frames. ``dx = dy = 0`` is the stored content,
    padded as ``band_canvas`` pads. Area outside the frame is grey (114); asking for frame rows the
    crop does not hold is an error."""
    cw, ch = canvas.content_size
    if crop.shape[1] != cw or crop.shape[0] < ch:
        raise ValueError("crop is not a canvas crop of this canvas")
    ix, iy = math.floor(dx), math.floor(dy)
    if iy < 0 and canvas.top > 0:
        raise ValueError("origin moved above the stored crop")
    if iy + ch > crop.shape[0] and native_end < canvas.source_size[1]:
        raise ValueError("origin moved below the stored crop")
    window = np.full((ch, cw, 3), 114, np.uint8)
    y0, y1 = max(iy, 0), min(iy + ch, crop.shape[0])
    x0, x1 = max(ix, 0), min(ix + cw, cw)
    if x1 > x0 and y1 > y0:
        window[y0 - iy : y1 - iy, x0 - ix : x1 - ix] = crop[y0:y1, x0:x1]
    image = np.full((canvas.size[1], canvas.size[0], 3), 114, np.uint8)
    image[:ch, :cw] = window
    fx, fy = dx - ix, dy - iy
    if fx or fy:
        m = np.float32([[1, 0, -fx], [0, 1, -fy]])
        image = cv2.warpAffine(
            image,
            m,
            canvas.size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(114, 114, 114),
        )
    return image


SHIFT_OFFSETS = ((0, 0), (0.5, 0.5), (1, 1), (16, 16), (31, 31), (-16, -16), (-31, -31))


def shift_stability(
    detect, frames, offsets=SHIFT_OFFSETS, match_px: float = 6.0, score: float = 0.30
) -> dict:
    """Do label-matched detections survive moving the canvas origin?

    ``detect(frame, dx, dy)`` returns native ``(x, y, score)`` rows for one frame with the origin
    moved by ``(dx, dy)`` canvas px. ``frames`` holds ``{"key", "balls": [(x, y), ...],
    "canvas_xy": [(cx, cy), ...], "content": (w, h)}``: each ball's position on the zero-offset
    canvas and the canvas's content size. The first offset must be ``(0, 0)``.

    A ball counts when it stays inside the content at every offset (a ball pushed off the canvas
    is not instability) and its best matched score is at least ``score`` at ``(0, 0)``; it
    survives when it is at least ``score`` at every offset. Balls missed at ``(0, 0)`` but found
    elsewhere are reported apart (``found_only_shifted``)."""
    if tuple(offsets[0]) != (0, 0):
        raise ValueError("the first offset must be (0, 0)")
    counted = survived = only_shifted = edge = 0
    spreads = []
    for frame in frames:
        cw, ch = frame["content"]
        per_offset = []
        for dx, dy in offsets:
            rows = np.asarray(detect(frame, dx, dy), dtype=np.float64).reshape(-1, 3)
            best = []
            for bx, by in frame["balls"]:
                near = np.hypot(rows[:, 0] - bx, rows[:, 1] - by) <= match_px
                best.append(float(rows[near, 2].max(initial=0.0)))
            per_offset.append(best)
        table = np.asarray(per_offset)  # offsets x balls
        for j, (cx, cy) in enumerate(frame["canvas_xy"]):
            if not all(0 <= cx - dx < cw and 0 <= cy - dy < ch for dx, dy in offsets):
                edge += 1
                continue
            if table[0, j] < score:
                only_shifted += bool((table[1:, j] >= score).any())
                continue
            counted += 1
            survived += bool((table[:, j] >= score).all())
            spreads.append(float(table[:, j].max() - table[:, j].min()))
    return {
        "offsets": [list(o) for o in offsets],
        "score": score,
        "counted": counted,
        "survived": survived,
        "survive_share": survived / counted if counted else None,
        "spread_median": float(np.median(spreads)) if spreads else None,
        "spread_p90": float(np.percentile(spreads, 90)) if spreads else None,
        "found_only_shifted": only_shifted,
        "left_out_near_canvas_edge": edge,
    }


# ---- label sources --------------------------------------------------------------------------


def box_size(
    human_d: float | None,
    measured_d: float | None,
    expected_d: float,
    image_d: float | None = None,
) -> tuple[float, str]:
    """``(box side, size source)``: a size a person drew, else one measured on the decoded frame
    (``image``), else EXP-HYB-07's measure on B's tile (``measured``), else the router's expected
    diameter."""
    for d, source in (
        (human_d, "human"),
        (image_d, "image"),
        (measured_d, "measured"),
        (expected_d, "expected"),
    ):
        if d is not None and np.isfinite(d) and d > 0:
            return BOX_FACTOR * float(d), source
    raise ValueError("no ball size")


def trusted_label_row(row: dict) -> str | None:
    """Why a label-file row's frame can be trusted, or ``None``. Human-set ball rows only."""
    if row.get("a") != "ball" or row.get("p") is None or row.get("src") != "human":
        return None
    if "frame_fix" in row:
        return "moved to its judged frame"
    if str(row.get("ts", "")) >= ON_FRAME_RULE_DATE:
        return "written under the on-frame rule"
    return None


TILE_NAME = re.compile(r"^(?P<game>.+)_(?P<frame>\d+)_(?P<x>\d+)_(?P<y>\d+)\.jpg$")


def tile_origin(name: str) -> tuple[str, int, int, int]:
    m = TILE_NAME.match(name)
    if not m:
        raise ValueError(f"unexpected tile name {name}")
    return m["game"], int(m["frame"]), int(m["x"]), int(m["y"])


def sha256_file(path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def read_jsonl(path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


@dataclass
class Ball:
    game: str
    frame: int
    x: float
    y: float
    source: str  # human_label | round5 | b_tile
    detail: str
    human_d: float | None = None
    measured_d: float | None = None
    measure_reason: str | None = None
    register: dict | None = None  # b_tile: frame/tile/origin to register before use
    held: bool = (
        False  # machine label inside a person box above the feet: held or carried
    )


def label_file_balls(
    game: str, rows: list[dict], offsets: dict
) -> tuple[list[Ball], Counter, dict]:
    """Trusted human-set balls of one label file; counts by reason; and ``{(seg, f) old: global
    new}`` for rows moved by the frame fix."""
    balls, counts, moved = [], Counter(), {}
    for r in rows:
        if "_meta" in r or r.get("seg") not in offsets:
            continue
        if r.get("a") == "ball" and r.get("p") is not None and r.get("src") != "human":
            counts["not human-set"] += 1
            continue
        reason = trusted_label_row(r)
        g = offsets[r["seg"]] + int(r["f"])
        if "frame_fix" in r and r["frame_fix"].get("from", {}).get("seg") in offsets:
            old = r["frame_fix"]["from"]
            moved[offsets[old["seg"]] + int(old["f"])] = (
                g,
                tuple(r["p"]) if r.get("p") is not None else None,
            )
        if r.get("a") != "ball" or r.get("p") is None:
            continue
        if reason is None:
            counts["frame not verified"] += 1
            continue
        counts[reason] += 1
        kind = "hint a person confirmed" if r.get("hint") else "human-set"
        hd = (
            float(r["d_px"])
            if r.get("size_source") == "human" and r.get("d_px")
            else None
        )
        balls.append(
            Ball(
                game,
                g,
                float(r["p"][0]),
                float(r["p"][1]),
                "human_label",
                f"{kind}: {r.get('set')}",
                human_d=hd,
            )
        )
    return balls, counts, moved


def round5_register(row: dict) -> dict | None:
    """The B tile round 3/4 registered a row against, to check it again on the decoded frame.

    Round 3 registered some rows against the tile of the next frame (a static scene matches across
    one frame); those are checked the same way, against the row's own frame."""
    reg = row.get("registration")
    if not reg or not reg.get("reference") or not TILE_NAME.match(reg["reference"]):
        # no B tile to check against (round 3 matched some rows to its own stored image)
        return None
    game, tile_frame, tx, ty = tile_origin(reg["reference"])
    frame = int(row["frame"])
    if (
        game != row["game"]
        or tile_frame != int(reg["frame"])
        or abs(tile_frame - frame) > 1
    ):
        raise ValueError(
            f"round-5 row and its registration tile disagree: {row['game']} {row['frame']}"
        )
    return {
        "frame": frame,
        "tile": reg["reference"],
        "origin": (tx, ty),
        "tile_frame": tile_frame,
    }


def round5_balls(
    plan: dict, base: dict, mined: dict
) -> tuple[list[Ball], list[tuple[str, int, str]]]:
    """Round 5's training positions (native) and its background frames (game, frame, origin)."""
    balls, background = [], []

    def native(box):
        return box[0] / ROUND5_BAND_SCALE, box[1] / ROUND5_BAND_SCALE + ROUND5_BAND_TOP

    for r in plan["add_train"]:
        balls.append(
            Ball(
                r["game"],
                int(r["label_frame"]),
                *r["source_box"][:2],
                "round5",
                f"added: {r['label_set']}",
            )
        )
    for r in base["examples"]["train"]:
        balls.append(
            Ball(
                r["game"],
                int(r["frame"]),
                *r["source_box"][:2],
                "round5",
                f"base {r['role']}",
                register=round5_register(r),
            )
        )
        if r["role"] == "far":
            background.append((r["game"], int(r["frame"]), "round-5 far scene"))
    chosen = {(g, int(f)) for g, f in mined["chosen"]}
    for r in mined["scored"]:
        if (r["game"], int(r["frame"])) in chosen:
            x, y = native(r["box"])
            balls.append(
                Ball(
                    r["game"],
                    int(r["frame"]),
                    x,
                    y,
                    "round5",
                    "background canvas ball",
                    register=round5_register(r),
                )
            )
            background.append((r["game"], int(r["frame"]), "round-4 background canvas"))
    return balls, background


def tile_balls(
    measure: dict, moved: dict, unverified: dict
) -> tuple[list[Ball], Counter]:
    """Detector B's train-tile labels with their measured size, on their judged frame.

    ``moved[game]``: ``{old global: (new global, p)}`` from the frame fix. ``unverified[game]``:
    ``{global: [p, ...]}`` of human rows whose frame is not verified. A tile label at a moved row
    goes to the judged frame; one at an unverified human row is left out; any other is a position
    a person reviewed on the frame the tile was cut from."""
    out, counts = [], Counter()
    for r in measure["records"]:
        if r.get("split") != "train":
            continue
        game, frame, tx, ty = tile_origin(r["file"])
        if game != r["game"] or frame != int(r["frame"]):
            raise ValueError(f"tile record disagrees with its name: {r['file']}")
        x, y = tx + float(r["cx"]), ty + float(r["cy"])
        target = frame
        old = moved.get(game, {}).get(frame)
        if old is not None and old[1] is None:
            counts["left out: frame fixed to a row with no ball position"] += 1
            continue
        if old is not None and math.hypot(old[1][0] - x, old[1][1] - y) <= SAME_BALL_PX:
            target = old[0]
            counts["moved to judged frame"] += 1
        elif any(
            math.hypot(px - x, py - y) <= SAME_BALL_PX
            for px, py in unverified.get(game, {}).get(frame, [])
        ):
            counts["left out: human row frame not verified"] += 1
            continue
        else:
            counts["on its tile frame"] += 1
        out.append(
            Ball(
                game,
                target,
                x,
                y,
                "b_tile",
                "B tile label (human-set or a reference-model position a person reviewed)",
                measured_d=float(r["d"]) if r.get("d") else None,
                measure_reason=r.get("reason"),
                register={"frame": frame, "tile": r["file"], "origin": (tx, ty)},
            )
        )
    return out, counts


def registration(
    gray_frame: np.ndarray, tile: np.ndarray, origin
) -> tuple[float, list[int]]:
    """NCC peak and shift of a native tile against the decoded frame around its origin (round 3's
    check, at native scale)."""
    th, tw = tile.shape[:2]
    px, py = origin
    left, top = max(0, px - 4), max(0, py - 4)
    roi = gray_frame[top : py + th + 5, left : px + tw + 5]
    if roi.shape[0] < th or roi.shape[1] < tw:
        return 0.0, [99, 99]
    result = cv2.matchTemplate(roi, tile, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(result)
    return float(peak), [int(x + left - px), int(y + top - py)]


# ---- build ----------------------------------------------------------------------------------


def free_ram() -> int:
    """Available physical memory in bytes (psutil when present, else the Windows API)."""
    try:
        import psutil  # noqa: PLC0415
    except ImportError:
        import ctypes  # noqa: PLC0415

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong)
                for n in (
                    "total",
                    "avail",
                    "page_total",
                    "page_avail",
                    "virt_total",
                    "virt_avail",
                    "ext",
                )
            ]

        st = Status()
        st.length = ctypes.sizeof(Status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
            raise OSError("GlobalMemoryStatusEx failed") from None
        return int(st.avail)
    return int(psutil.virtual_memory().available)


def wait_for_ram(log) -> None:
    for _ in range(60):
        if free_ram() >= MIN_FREE_RAM_BYTES:
            return
        log(f"waiting: free RAM {free_ram() / 1024**3:.1f} GB < 4 GB")
        time.sleep(30)
    raise MemoryError("free RAM stayed under 4 GB for 30 minutes")


def dedupe(balls: list[Ball]) -> list[Ball]:
    """One ball per position per frame; sources merged, sizes kept (human, then measured)."""
    out: list[Ball] = []
    index: dict[tuple[str, int], list[Ball]] = defaultdict(list)
    for b in balls:
        same = next(
            (
                o
                for o in index[(b.game, b.frame)]
                if math.hypot(o.x - b.x, o.y - b.y) <= SAME_BALL_PX
            ),
            None,
        )
        if same is None:
            out.append(b)
            index[(b.game, b.frame)].append(b)
            continue
        if b.source not in same.source.split("+"):
            same.source += "+" + b.source
            same.detail += "; " + b.detail
        same.human_d = same.human_d or b.human_d
        same.measured_d = same.measured_d or b.measured_d
        same.measure_reason = same.measure_reason or b.measure_reason
        if b.register and not same.register:
            same.register = b.register
        same.held = same.held or b.held
    return out


MACHINE_MIN_SCORE = 0.6
MACHINE_MIN_RUN = 3
MACHINE_SPACING_FRAMES = (
    8  # every second sample of a stride-4 run (coordinator ruling 2026-12-17)
)

# Sampling weight per camera (source frame size): Reolink 7680x2160 is the primary camera, Dahua
# 4096x1800 a down-weighted minority. A camera not listed stops the build.
CAMERA_SAMPLE_WEIGHT = {(7680, 2160): 1.0, (4096, 1800): 0.25}
MACHINE_CAP_PER_GAME = 600
HARD_MIN_SCORE = 0.3
HARD_AWAY_PX = 64.0
# A machine box is sized from the image: kept only with a clean fit (``measure_on_frame``) of at
# least ``MACHINE_FIT_MIN_RATIO`` x the geometry's expected diameter (below it the fit has locked
# onto a dark patch of the ball) and at most ``MACHINE_FIT_MAX_RATIO`` x (the measure's own
# bound). No tighter upper bound: near the camera, at the panorama's sides, balls measure 2-4x the
# geometry's size (Fairport 05.30, 2026-12-17). Anything else becomes an ignore region.
MACHINE_FIT_MIN_RATIO = 0.6
MACHINE_FIT_MAX_RATIO = 4.0
HELD_FEET_SHARE = (
    0.25  # a ball inside a person box above its bottom quarter is held or carried
)
# Any hard-negative spot, whatever its category, may be a real ball (a spare ball, a still ball, a
# pile): it is an ignore region when the image shows a ball there (``image_looks_like_ball``), a
# negative otherwise (bags, cones, feet). Ruling 2026-12-17: still balls are never negatives.
HARD_IGNORE_SOURCES = ("b_hard", "near_hard")
SECOND_BALL_DROP = (
    "a spot on the frame has a ball-sized image fit: may be a second ball"
)
# Hard-negative spots reviewed by eye on the 2026-12-17 build's contact sheet (a Claude agent,
# canvas-scale crops; native frames where the crop was unclear) as balls or possible balls: never
# negatives. Keyed by (game, frame, round(x), round(y)) in source pixels.
_FAIRPORT_0530 = "heat__2026.05.30_vs_Fairport_away"
REVIEWED_NOT_NEGATIVE = {
    (_FAIRPORT_0530, f, x, y): why
    for f, x, y, why in (
        (16832, 7162, 1003, "dark spot beside spectators' feet, may be a ball"),
        (16900, 7162, 1002, "dark spot beside spectators' feet, may be a ball"),
        (16932, 7192, 989, "dark spot beside spectators' feet, may be a ball"),
        (16940, 4624, 1173, "a ball at a player's foot"),
        (19408, 1192, 828, "at a player's feet, may be a ball"),
        (19472, 1224, 836, "at a player's feet, may be a ball"),
        (21132, 159, 1205, "at a player's legs, may be a ball"),
        (29672, 347, 1203, "a ball at a player's foot on the line"),
        (29680, 368, 1206, "a ball at a player's foot on the line"),
        (32796, 1329, 851, "at a player's feet, may be a ball"),
        (32812, 1188, 868, "at a player's feet, may be a ball"),
        (32828, 1045, 910, "at a player's feet, may be a ball"),
        (35960, 1522, 828, "at a player's feet, may be a ball"),
        (53392, 1367, 783, "at a player's feet, may be a ball"),
        (53608, 7399, 1294, "a ball at the keeper's hands"),
        (70896, 7201, 1000, "dark spot beside a person, may be a ball"),
        (74648, 1055, 863, "at players' feet, may be a ball"),
    )
}
# The same review's spots that are clearly not balls: kept as negatives even from a half run
# without person boxes (``NO_PEOPLE_DROP``).
REVIEWED_NEGATIVE = {
    (_FAIRPORT_0530, f, x, y): what
    for f, x, y, what in (
        (15240, 6613, 1337, "a pile of bags and clothing"),
        (16840, 7234, 1354, "a folding chair's leg joint"),
        (16856, 7235, 1354, "a folding chair's leg joint"),
        (16900, 7231, 1357, "a folding chair's leg joint"),
        (19392, 7234, 1357, "a folding chair's leg joint"),
        (19400, 7233, 1356, "a folding chair's leg joint"),
        (21132, 7234, 1354, "a folding chair's leg joint"),
        (23748, 7238, 1350, "a folding chair's leg joint"),
        (23764, 7237, 1356, "a folding chair's leg joint"),
        (23780, 7238, 1351, "a folding chair's leg joint"),
        (33836, 4317, 1211, "a flat disc marker"),
        (36468, 255, 1131, "the corner flag's base"),
        (70880, 4630, 1180, "hands holding a red object"),
    )
}
NO_PEOPLE_DROP = (
    "the half run has no person boxes and the spot is not on the reviewed keep list"
)


def ball_sized_in_image(image_measure: dict, spot: dict) -> bool:
    """A spot whose image fit, light or dark, is ``MACHINE_FIT_MIN_RATIO`` to
    ``MACHINE_FIT_MAX_RATIO`` x its expected diameter: something ball-sized is there."""
    d, expected = image_measure.get("d"), spot.get("expected_d")
    return (
        d is not None
        and expected is not None
        and math.isfinite(expected)
        and expected > 0
        and MACHINE_FIT_MIN_RATIO <= d / expected <= MACHINE_FIT_MAX_RATIO
    )


HARD_FRAME_SHARE_MAX = (
    0.4  # rows carrying a hard negative, at most this share of all rows
)
HARD_HEAD_SHARE = 0.25
AT_PERSON_DROP = "at a person below the head: may be a ball at a foot or in hands"


def at_person(x: float, y: float, d, people, head_share: float) -> bool:
    """A spot inside a person box below its head zone (the top ``head_share``), or within one ball
    size ``d`` of the box's bottom edge (the feet): where a ball at a foot or in hands sits. Spots
    in the head zone are not at a person here: heads are a target category of hard negatives."""
    d = d if d is not None and math.isfinite(d) and d > 0 else 0.0
    for b in people:
        x1, y1, x2, y2 = (float(v) for v in b[:4])
        head = y1 + head_share * (y2 - y1)
        inside = x1 <= x <= x2 and head < y <= y2
        feet = x1 - d <= x <= x2 + d and y2 - d <= y <= y2 + d
        if inside or feet:
            return True
    return False


def hard_spots(
    cands, kept, ball_xy, polygon, people, geometry, people_known: bool = True
) -> list[dict]:
    """B's other responses on a frame whose ball is known: score >= ``HARD_MIN_SCORE``, at least
    ``HARD_AWAY_PX`` from the ball, expected diameter >= ``MIN_DIAMETER_PX``. Each gets a category:
    ``static spot`` (a fixed response the tracker removes), ``head`` (top quarter of a person box),
    ``off field`` (outside the polygon: below the near line or beside it, spare balls and benches)
    or ``on field other``. ``people_known`` is False when the half run has no person boxes: its
    spots cannot be checked for a ball at a foot (``NO_PEOPLE_DROP``)."""
    poly = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    kept_set = {
        (round(float(x), 2), round(float(y), 2))
        for x, y, _ in np.asarray(kept).reshape(-1, 3)
    }
    out = []
    for x, y, score in np.asarray(cands, dtype=float).reshape(-1, 3):
        if (
            score < HARD_MIN_SCORE
            or math.hypot(x - ball_xy[0], y - ball_xy[1]) < HARD_AWAY_PX
        ):
            continue
        d = float(geometry.expected_ball_diameter_px(np.array([[x, y]]))[0])
        if not np.isfinite(d) or d < MIN_DIAMETER_PX:
            continue
        if (round(x, 2), round(y, 2)) not in kept_set:
            cat = "static spot"
        elif any(
            p[0] <= x <= p[2] and p[1] <= y <= p[1] + HARD_HEAD_SHARE * (p[3] - p[1])
            for p in people
        ):
            cat = "head"
        elif cv2.pointPolygonTest(poly, (float(x), float(y)), False) < 0:
            cat = "off field"
        else:
            cat = "on field other"
        out.append(
            {
                "x": round(x, 2),
                "y": round(y, 2),
                "score": round(score, 3),
                "expected_d": round(d, 2),
                "category": cat,
                "source": "b",
                "at_person": at_person(x, y, d, people, HARD_HEAD_SHARE),
                "people_known": people_known,
            }
        )
    return out


# Hard negatives from the product's Near detector on half runs that carry its rows (``near_frames``)
# and person boxes (``people``): its responses away from every known ball.
NEAR_HARD_MIN_SCORE = 0.3
NEAR_HARD_AWAY_PX = 60.0
NEAR_HARD_NEIGHBOUR_SAMPLES = 2  # known balls and the tracked ball at +-2 samples count
NEAR_HARD_STATIC_MIN_S = 30.0  # fixed_response_rows: the same place for 30 s or more
NEAR_HARD_PERSON_SHARE = 1 / 3  # top third of a person box: a head or a player
NEAR_HARD_CAP_PER_GAME_GROUP = 25  # frames per game and group, spread over the game
NEAR_HARD_ORIGIN = "production Near response away from every known ball"
NEAR_HARD_GROUPS = (
    "head or player",
    "below field",
    "other",
)  # negatives; frames picked by these
NEAR_BALL_LIKE_PX = (
    6.0  # B within max(this, half the expected diameter): looks like a ball
)


def near_hard_negatives(
    detections: dict, polygon, geometry, active, known: dict, track: dict
) -> tuple[dict[int, list[dict]], dict]:
    """The product's Near responses on a half run that are not the ball, by frame.

    Kept where all hold: score >= ``NEAR_HARD_MIN_SCORE``; inside the active halves; the frame has
    a tracked ball (it becomes an ignore region, so the real ball is never taught as background);
    more than ``NEAR_HARD_AWAY_PX`` from every known ball (``known``: frame -> [(x, y)], human-set
    and reviewed positions) and from the tracked ball (``track``: frame -> (x, y)) on the samples
    within ``NEAR_HARD_NEIGHBOUR_SAMPLES``. Groups, first that applies: ``static spot`` (a fixed
    response for ``NEAR_HARD_STATIC_MIN_S`` or more, ``fixed_response_rows``), ``looks like a
    ball`` (B scores ``HARD_MIN_SCORE`` or more within ``max(NEAR_BALL_LIKE_PX, d / 2)``), ``head or
    player`` (top third of a person box), ``below field`` (outside the polygon), ``other``. The first
    two are likely real balls (spare balls, piles); ``cut`` makes any spot of any group an ignore
    region where the image shows a ball, a negative where it does not. Frames are picked by the negative groups, at most ``NEAR_HARD_CAP_PER_GAME_GROUP``
    per group, spread evenly over the run; each picked frame carries all its points."""
    from video_grouper.inference.fixed_responses import (  # noqa: PLC0415
        fixed_response_rows,
    )

    near = detections["near_frames"]
    people = detections["people"]
    keys = sorted(int(k) for k in near)
    if set(keys) != {int(k) for k in people}:
        raise ValueError("Near rows and person boxes cover different samples")
    fps = float(detections["fps"])
    h = int(detections["src_h"])
    rows = [np.asarray(near[str(k)], dtype=float).reshape(-1, 3) for k in keys]
    static = fixed_response_rows(
        np.array(keys, dtype=float) / fps, rows, h, min_run_s=NEAR_HARD_STATIC_MIN_S
    )
    poly = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    b_rows = detections.get("frames") or {}
    counts = Counter()
    by_group = defaultdict(list)
    for i, f in enumerate(keys):
        b_here = np.asarray(b_rows.get(str(f), []), dtype=float).reshape(-1, 4)
        b_here = b_here[b_here[:, 2] >= HARD_MIN_SCORE, :2]
        lo_k = keys[max(0, i - NEAR_HARD_NEIGHBOUR_SAMPLES)]
        hi_k = keys[min(len(keys) - 1, i + NEAR_HARD_NEIGHBOUR_SAMPLES)]
        near_known = [p for g in range(lo_k, hi_k + 1) for p in known.get(g, [])]
        near_known += [
            track[k]
            for k in keys[
                max(0, i - NEAR_HARD_NEIGHBOUR_SAMPLES) : i
                + NEAR_HARD_NEIGHBOUR_SAMPLES
                + 1
            ]
            if k in track
        ]
        in_play = not active or any(lo <= f <= hi for lo, hi in active)
        for j, (x, y, score) in enumerate(rows[i]):
            if score < NEAR_HARD_MIN_SCORE:
                continue
            counts["responses >= min score"] += 1
            if not in_play:
                counts["left out: outside active play"] += 1
                continue
            if f not in track:
                counts["left out: no tracked ball on the frame"] += 1
                continue
            if any(
                math.hypot(x - px, y - py) <= NEAR_HARD_AWAY_PX for px, py in near_known
            ):
                counts["left out: within reach of a known or tracked ball"] += 1
                continue
            d = float(geometry.expected_ball_diameter_px(np.array([[x, y]]))[0])
            reach = (
                max(NEAR_BALL_LIKE_PX, d / 2) if math.isfinite(d) else NEAR_BALL_LIKE_PX
            )
            if static[i][j]:
                group = "static spot"
            elif len(b_here) and np.hypot(*(b_here - [x, y]).T).min() <= reach:
                group = "looks like a ball"
            elif any(
                b[0] <= x <= b[2]
                and b[1] <= y <= b[1] + NEAR_HARD_PERSON_SHARE * (b[3] - b[1])
                for b in people[str(f)]
            ):
                group = "head or player"
            elif cv2.pointPolygonTest(poly, (float(x), float(y)), False) < 0:
                group = "below field"
            else:
                group = "other"
            counts[f"candidate: {group}"] += 1
            by_group[group].append(
                {
                    "frame": f,
                    "x": round(float(x), 2),
                    "y": round(float(y), 2),
                    "score": round(float(score), 3),
                    "expected_d": round(d, 2) if math.isfinite(d) else None,
                    "category": group,
                    "source": "near",
                    "at_person": at_person(
                        x, y, d, people[str(f)], NEAR_HARD_PERSON_SHARE
                    ),
                }
            )
    chosen: set[int] = set()
    for group in NEAR_HARD_GROUPS:
        frames = sorted({h_["frame"] for h_ in by_group.get(group, [])})
        if len(frames) > NEAR_HARD_CAP_PER_GAME_GROUP:
            idx = np.linspace(0, len(frames) - 1, NEAR_HARD_CAP_PER_GAME_GROUP)
            frames = sorted({frames[int(round(v))] for v in idx})
        chosen |= set(frames)
        counts[f"frames picked: {group}"] = len(frames)
    out: dict[int, list[dict]] = defaultdict(list)
    for group, items in by_group.items():
        for h_ in items:
            if h_["frame"] in chosen:
                out[h_["frame"]].append(h_)
                counts[f"kept: {group}"] += 1
    return dict(out), dict(counts)


# B runs refused as machine-label sources, with the evidence (kept in the manifest's notes).
EXCLUDED_MACHINE_RUNS = {
    "nyrush20250517": (
        "flash__2025.05.17_vs_NY_Rush_away production run (homegrown-service d0939f12): suspected "
        "frame-axis offset between this run's frames and game.json's global frames. On the "
        "2026-12-17 build, 13 of its 64 machine boxes had no ball blob at the labelled point and "
        "the rest measured a median 0.53x the expected size; the contact sheet shows the ball "
        "beside the box. Other uses of this run's frame axis should be checked."
    ),
    "buffaloempire20240615": (
        "flash__2024.06.15_vs_Buffalo_Empire_home production run (homegrown-service d0939f12): its "
        "detections cover 103907 frames against game.json's 129964, so its frame axis is the "
        "combined video's; on 2026-12-17 none of 9 sampled machine labels had a ball at the point "
        "(grass and line paint only)."
    ),
    "rnyfc20241004": (
        "flash__2024.10.04_vs_RNYFC_MLS_Next_away production run: its in-band selected balls on "
        "the 2026-12-17 build were held in hands (out of play)."
    ),
}


def machine_runs(good: np.ndarray, min_run: int = MACHINE_MIN_RUN) -> np.ndarray:
    """True where ``good`` is part of a run of at least ``min_run`` consecutive samples."""
    out = np.zeros(len(good), dtype=bool)
    start = None
    for k, g in enumerate(list(good) + [False]):
        if g and start is None:
            start = k
        elif not g and start is not None:
            if k - start >= min_run:
                out[start:k] = True
            start = None
    return out


def spaced(frames: list[int], spacing: int, cap: int) -> list[int]:
    """At most ``cap`` frames at least ``spacing`` apart, spread evenly over the list."""
    picked, last = [], None
    for f in sorted(frames):
        if last is None or f - last >= spacing:
            picked.append(f)
            last = f
    if len(picked) > cap:
        idx = np.linspace(0, len(picked) - 1, cap).round().astype(int)
        picked = [picked[i] for i in idx]
    return picked


def held_ball(xy, people) -> bool:
    """A ball inside a person box, above its bottom ``HELD_FEET_SHARE``: held, carried or in front of
    a player's body, not at the feet."""
    x, y = float(xy[0]), float(xy[1])
    return any(
        b[0] <= x <= b[2] and b[1] <= y < b[3] - HELD_FEET_SHARE * (b[3] - b[1])
        for b in people
    )


def machine_balls(
    game: str, detections: dict, polygon, geometry, active, threshold: float
) -> tuple[list[Ball], dict, dict, dict]:
    """Labels from detector B on a production run, kept only where all hold (human labels are
    exempt): B score >= ``MACHINE_MIN_SCORE``; inside the field polygon; expected diameter >=
    ``threshold``; the tracker's selected ball, linked to the previous one under its speed rules,
    in a run of at least ``MACHINE_MIN_RUN`` consecutive samples; not a fixed response; inside the
    active halves. At most ``MACHINE_CAP_PER_GAME`` frames, ``MACHINE_SPACING_FRAMES`` apart.

    Also returns the tracked ball on every sample that has one (``{frame: (x, y)}``)."""
    from video_grouper.inference.experiment_framer import (  # noqa: PLC0415
        remove_fixed,
        track_ball,
    )

    keys = sorted(int(k) for k in detections["frames"])
    fps = float(detections["fps"])
    w, h = int(detections["src_w"]), int(detections["src_h"])
    times = np.array(keys, dtype=float) / fps
    rows = [
        np.asarray(detections["frames"][str(k)], dtype=float).reshape(-1, 4)[:, :3]
        for k in keys
    ]
    kept, n_fixed = remove_fixed(times, rows, h)
    choice, is_link = track_ball(times, kept, geometry, image_size=(w, h))
    poly = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    n = len(keys)
    sel = np.full((n, 3), np.nan)
    for k in range(n):
        if choice[k] >= 0:
            sel[k] = kept[k][choice[k]]
    has = np.isfinite(sel[:, 0])
    d = np.full(n, np.nan)
    d[has] = geometry.expected_ball_diameter_px(sel[has, :2])
    inside = np.array(
        [
            has[k]
            and cv2.pointPolygonTest(poly, (float(sel[k, 0]), float(sel[k, 1])), False)
            >= 0
            for k in range(n)
        ]
    )
    in_play = (
        np.array([any(lo <= f <= hi for lo, hi in active) for f in keys])
        if active
        else np.ones(n, bool)
    )
    linked = np.asarray(is_link, dtype=bool)
    good = (
        has
        & (np.nan_to_num(sel[:, 2]) >= MACHINE_MIN_SCORE)
        & inside
        & (np.nan_to_num(d) >= threshold)
        & linked
        & in_play
    )
    run = machine_runs(good)
    run_frames = [keys[k] for k in np.flatnonzero(run)]
    after_spacing = len(spaced(run_frames, MACHINE_SPACING_FRAMES, len(run_frames) + 1))
    frames = spaced(run_frames, MACHINE_SPACING_FRAMES, MACHINE_CAP_PER_GAME)
    at = {keys[k]: k for k in range(n)}
    people = detections.get("people") or {}
    balls = [
        Ball(
            game,
            f,
            float(sel[at[f], 0]),
            float(sel[at[f], 1]),
            "machine_b",
            f"label from detector B (score {sel[at[f], 2]:.2f}), tracked and filtered",
            held=held_ball(sel[at[f], :2], people.get(str(f), [])),
        )
        for f in frames
    ]
    hard = {
        f: hard_spots(
            rows[at[f]],
            kept[at[f]],
            sel[at[f], :2],
            polygon,
            people.get(str(f), []) if people else [],
            geometry,
            people_known=bool(people),
        )
        for f in frames
    }
    stats = {
        "people_boxes": bool(people),
        "detected_frames": n,
        "fixed_rows_removed": n_fixed,
        "selected": int(has.sum()),
        "score_ok": int((has & (np.nan_to_num(sel[:, 2]) >= MACHINE_MIN_SCORE)).sum()),
        "selected_inside_polygon": int(inside.sum()),
        "selected_in_band": int((has & (np.nan_to_num(d) >= threshold)).sum()),
        "selected_linked": int((has & linked).sum()),
        "selected_in_play": int((has & in_play).sum()),
        "in_band_score_ok_inside": int(
            (
                has
                & (np.nan_to_num(d) >= threshold)
                & (np.nan_to_num(sel[:, 2]) >= MACHINE_MIN_SCORE)
                & inside
            ).sum()
        ),
        "in_band_and_score_ok": int(
            (
                has
                & (np.nan_to_num(d) >= threshold)
                & (np.nan_to_num(sel[:, 2]) >= MACHINE_MIN_SCORE)
            ).sum()
        ),
        "selected_d_px_p50_p90_p99": [
            round(float(v), 2) for v in np.percentile(d[has], [50, 90, 99])
        ]
        if has.any()
        else None,
        "all_filters": int(good.sum()),
        "in_runs": int(run.sum()),
        "after_spacing": after_spacing,
        "kept_after_cap": len(balls),
        "held_by_person_box": sum(b.held for b in balls),
    }
    track = {keys[k]: (float(sel[k, 0]), float(sel[k, 1])) for k in np.flatnonzero(has)}
    return balls, stats, hard, track


def machine_run(run_dir: Path, pin) -> tuple[str, int, list, dict, dict]:
    """Read one half run of detector B (``produced_on.json``: the half clip's frames counted from
    ``grid.g_offset`` on game.json's global axis). Production runs (``spec.json``) are refused:
    their frame axis is their own combined video's.

    Returns ``(game id, frame offset, active ranges, run facts, detections)``."""
    if run_dir.name in EXCLUDED_MACHINE_RUNS:
        raise ValueError(
            f"B run {run_dir} is excluded: {EXCLUDED_MACHINE_RUNS[run_dir.name]}"
        )
    det_path = run_dir / "detections.json"
    poly_path = run_dir / "field_polygon.json"
    poly_sha = None
    if poly_path.exists():
        poly = json.loads(
            Path(pin(f"run_polygon:{run_dir.name}", poly_path)).read_bytes()
        )
        pts = poly.get("polygon", poly) if isinstance(poly, dict) else poly
        poly_sha = polygon_sha256(np.asarray(pts, dtype=np.float64))
    if (run_dir / "spec.json").exists():
        # A production run numbers frames on its own combined video; nothing ties that axis to
        # game.json's global frames (NY Rush 2025.05.17's run was off), so it cannot be used.
        raise ValueError(
            f"B run {run_dir}: production runs have no verified tie to game.json's frame axis"
        )
    if (run_dir / "produced_on.json").exists():
        info = json.loads(
            Path(
                pin(f"run_produced_on:{run_dir.name}", run_dir / "produced_on.json")
            ).read_bytes()
        )
        if info.get("partial"):
            raise ValueError(
                f"B run {run_dir}: a partial (timing) run, not a whole half"
            )
        gid = run_dir.name.rsplit("__h", 1)[0]
        grid = info["grid"]
        offset = int(grid["g_offset"])
        active = [(int(grid["play"][0]), int(grid["play"][1]))]
        rotation = int(info.get("video_rotation", 0))
        det = json.loads(Path(pin(f"detections:{run_dir.name}", det_path)).read_bytes())
        if int(det.get("n_frames", -1)) != int(grid["n_frames"]) or int(
            det["stride"]
        ) != int(grid["stride"]):
            raise ValueError(
                f"B run {run_dir}: detections disagree with produced_on.json's grid"
            )
        name = Path(str((det.get("model") or {}).get("path", ""))).name
        if name != "B.onnx":
            raise ValueError(f"B run {run_dir}: model {name!r} is not detector B")
    else:
        raise ValueError(f"{run_dir}: neither spec.json nor produced_on.json")
    model = det.get("model")
    facts = {
        "rotation": rotation,
        "polygon_sha256": poly_sha,
        "model": model if isinstance(model, str | dict) else None,
    }
    return gid, offset, active, facts, det


def git_revision(root: Path) -> str:
    """The checked-out commit; refuses a working tree with changes to tracked files."""

    def git(*a):
        return subprocess.run(
            ["git", "-C", str(root), *a], capture_output=True, text=True, check=True
        ).stdout.strip()

    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("the code checkout has uncommitted changes")
    head = git("rev-parse", "HEAD")
    rev = root / "REVISION"
    if rev.exists() and rev.read_text().strip() != head:
        raise RuntimeError("REVISION disagrees with the checked-out commit")
    return head


def build(args) -> None:
    from training.data_prep.segment_decode import (
        iter_frames_from_segments,  # noqa: PLC0415
    )

    cv2.setNumThreads(1)
    started = time.time()
    out = Path(args.out)
    (out / "crops").mkdir(parents=True, exist_ok=False)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    log_fh = open(out / "build.log", "a", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log_fh.write(line + "\n")
        log_fh.flush()

    repo = Path(__file__).resolve().parents[2]
    # Resolved first: a missing git or a dirty checkout fails the build before any work.
    code_commit = git_revision(repo)
    inputs = {}

    def pin(name, path):
        inputs[name] = {"path": str(path), "sha256": sha256_file(path)}
        return path

    registry = json.loads(Path(pin("registry", args.registry)).read_bytes())
    plan = json.loads(Path(pin("round5_plan", args.round5_plan)).read_bytes())
    base = json.loads(Path(pin("round5_base_rows", args.round5_base)).read_bytes())
    mined = json.loads(Path(pin("round4_background", args.round5_mined)).read_bytes())
    measure = json.loads(Path(pin("b_tile_measure", args.measure)).read_bytes())
    if plan.get("version") != "near-band-r5":
        raise ValueError("not round 5's plan")

    held = sorted({g["game_id"] for g in registry if held_out_reason(g["game_id"])})
    games = {
        g["game_id"]: g
        for g in registry
        if g.get("path") and not held_out_reason(g["game_id"]) and not g.get("exclude")
    }
    log(f"{len(games)} admitted games; {len(held)} held-out registry entries")

    # Per-game metadata, geometry and trusted labels. Held-out games are never opened.
    meta, label_counts, moved, unverified, human = {}, {}, {}, {}, []
    for gid, g in sorted(games.items()):
        home = Path(g["path"])
        gj = home / "game.json"
        if not gj.exists():
            continue
        m = json.loads(gj.read_bytes())
        segs = m.get("segments") or []
        poly = m.get("field_polygon")
        if not segs or not poly:
            continue
        size = (int(segs[0]["w"]), int(segs[0]["h"]))
        meta[gid] = {
            "home": home,
            "meta": m,
            "size": size,
            "polygon": poly,
            "rotation": int(m.get("video_rotation") or 0),
        }
        inputs[f"game.json:{gid}"] = {"path": str(gj), "sha256": sha256_file(gj)}
        lf = home / "ball_labels.jsonl"
        if lf.exists():
            inputs[f"ball_labels:{gid}"] = {"path": str(lf), "sha256": sha256_file(lf)}
            offsets = {s["seg"]: int(s["global_offset"]) for s in segs}
            rows = read_jsonl(lf)
            balls, counts, moved[gid] = label_file_balls(gid, rows, offsets)
            label_counts[gid] = dict(counts)
            human += balls
            unv = defaultdict(list)
            for r in rows:
                if (
                    r.get("seg") in offsets
                    and r.get("a") == "ball"
                    and r.get("p") is not None
                    and r.get("src") == "human"
                    and trusted_label_row(r) is None
                ):
                    unv[offsets[r["seg"]] + int(r["f"])].append(tuple(r["p"]))
            unverified[gid] = unv

    r5, background = round5_balls(plan, base, mined)
    tiles, tile_counts = tile_balls(measure, moved, unverified)

    # Labels from detector B on full-game runs of admitted games.
    from training.data_prep.game_sidecars import active_play_ranges  # noqa: PLC0415

    machine, machine_stats = [], {}
    hard_by_frame: dict[tuple[str, int], list[dict]] = {}
    # Human-set and reviewed positions, for keeping Near hard negatives away from known balls.
    known: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for b in human + r5 + tiles:
        known[b.game][b.frame].append((b.x, b.y))
    near_hard: dict[tuple[str, int], list[dict]] = {}
    near_track: dict[tuple[str, int], tuple[float, float]] = {}
    for run_dir in args.machine_run or []:
        run_dir = Path(run_dir)
        gid, offset, active, run, det = machine_run(run_dir, pin)
        assert_no_held_out([gid])
        if gid not in meta:
            raise ValueError(
                f"B run {run_dir} is for {gid}, not an admitted game with a game.json"
            )
        if run["rotation"] != meta[gid]["rotation"]:
            raise ValueError(f"B run {run_dir}: not in the game's own orientation")
        if (int(det["src_w"]), int(det["src_h"])) != meta[gid]["size"]:
            raise ValueError(f"B run {run_dir}: frame size differs from the game's")
        total = sum(int(sg["frames"]) for sg in meta[gid]["meta"]["segments"])
        if offset + int(det["n_frames"]) > total:
            raise ValueError(f"B run {run_dir}: runs past the game's {total} frames")
        if offset and ("near_frames" in det or "people" in det):
            raise ValueError(
                f"B run {run_dir}: evidence rows on a run with a frame offset"
            )
        if offset:
            det = {
                **det,
                "frames": {str(int(k) + offset): v for k, v in det["frames"].items()},
            }
        game_active = active_play_ranges(
            meta[gid]["meta"]["segments"], meta[gid]["meta"].get("game_state")
        )
        geometry = game_geometry(meta[gid]["polygon"], meta[gid]["size"])
        bs, stats, hard, track = machine_balls(
            gid,
            det,
            meta[gid]["polygon"],
            geometry,
            game_active or active,
            THRESHOLD_PX,
        )
        if "near_frames" in det:
            nh, stats["near_hard_negatives"] = near_hard_negatives(
                det,
                meta[gid]["polygon"],
                geometry,
                game_active or active,
                known[gid],
                track,
            )
            for f, spots in nh.items():
                near_hard[(gid, f)] = spots
                near_track[(gid, f)] = track[f]
        stats.update(
            run=str(run_dir),
            model=run["model"],
            frame_offset=offset,
            active_from="game.json" if game_active else "run",
            game_polygon_sha256=polygon_sha256(
                np.asarray(meta[gid]["polygon"], dtype=np.float64)
            ),
            run_polygon_sha256=run["polygon_sha256"],
        )
        machine_stats[f"{gid} | {run_dir.name}"] = stats
        machine += bs
        for f, spots in hard.items():
            hard_by_frame[(gid, f)] = hard_by_frame.get((gid, f), []) + spots
        log(f"machine labels {gid} ({run_dir.name}): {stats}")

    # The cap holds per game, across its runs (halves).
    machine_cap = {}
    by_game = defaultdict(list)
    for b in machine:
        by_game[b.game].append(b)
    machine = []
    for gid, bs in sorted(by_game.items()):
        bs.sort(key=lambda b: b.frame)
        if len(bs) > MACHINE_CAP_PER_GAME:
            idx = np.linspace(0, len(bs) - 1, MACHINE_CAP_PER_GAME).round().astype(int)
            bs = [bs[i] for i in sorted(set(idx.tolist()))]
        machine_cap[gid] = {
            "before_cap": len(by_game[gid]),
            "kept": len(bs),
            "cap": MACHINE_CAP_PER_GAME,
        }
        machine += bs
    keep_frames = {(b.game, b.frame) for b in machine}
    hard_by_frame = {k: v for k, v in hard_by_frame.items() if k in keep_frames}
    log(f"machine-label cap per game: {machine_cap}")

    dropped = Counter()
    pool = []
    for b in human + r5 + tiles + machine:
        if held_out_reason(b.game):
            dropped[f"held out ({b.source})"] += 1
        elif b.game not in meta:
            dropped[f"no game.json, polygon or segments ({b.source})"] += 1
        else:
            pool.append(b)
    background = [x for x in background if not held_out_reason(x[0]) and x[0] in meta]
    balls = dedupe(pool)
    assert_no_held_out(b.game for b in balls)
    log(f"{len(balls)} trusted ball positions after dedupe; dropped {dict(dropped)}")

    # Canvas per game: the product's NearCanvas.for_game. The near/mid band (THRESHOLD_PX) picks frames.
    geo, tops, canvas = {}, {}, {}
    for gid in sorted({b.game for b in balls} | {g for g, _, _ in background}):
        m = meta[gid]
        geo[gid] = game_geometry(m["polygon"], m["size"])
        tops[gid] = {
            t: band_top(geo[gid], m["polygon"], m["size"], t)
            for t in (THRESHOLD_PX, *ALTERNATE_THRESHOLDS_PX)
        }
        if tops[gid][THRESHOLD_PX] is None:
            continue
        canvas[gid] = BandCanvas.for_game(tuple(m["size"]), m["polygon"])
        if canvas[gid].product() != NearCanvas.for_game(tuple(m["size"]), m["polygon"]):
            raise ValueError(f"{gid}: training canvas differs from the product's")
        if MARGIN_PX < JITTER_CANVAS_PX / min(canvas[gid].scale):
            raise ValueError(
                f"{gid}: crop margin {MARGIN_PX} px is too small for jitter at scale "
                f"{canvas[gid].scale}"
            )
    cameras = defaultdict(list)
    for gid in canvas:
        cameras[tuple(meta[gid]["size"])].append(gid)
    camera_spec = {
        size: {"sample_weight": CAMERA_SAMPLE_WEIGHT[size], "games": sorted(gids)}
        for size, gids in cameras.items()
    }

    # Expected size of every position and frame selection.
    by_frame = defaultdict(list)
    for b in balls:
        by_frame[(b.game, b.frame)].append(b)
    expected = {}
    for gid in geo:
        pts = [b for b in balls if b.game == gid]
        if pts:
            d = geo[gid].expected_ball_diameter_px(np.array([[b.x, b.y] for b in pts]))
            for b, v in zip(pts, d, strict=True):
                expected[id(b)] = float(v)

    def in_canvas(b):
        c = canvas.get(b.game)
        return c is not None and c.top <= b.y < c.bottom and 0 <= b.x < c.source_size[0]

    def is_target(b):
        """A near/mid ball: on the canvas and expected at ``THRESHOLD_PX`` or more."""
        d = expected.get(id(b), float("nan"))
        return in_canvas(b) and math.isfinite(d) and d >= THRESHOLD_PX

    targets = {id(b) for b in balls if is_target(b)}
    skip = Counter()
    positives = {}
    for key, bs in by_frame.items():
        if key[0] not in canvas:
            skip[f"game has no band at {THRESHOLD_PX:g} px"] += len(bs)
            continue
        if any(id(b) in targets for b in bs):
            positives[key] = bs
        else:
            for b in bs:
                skip[
                    "off the canvas"
                    if not in_canvas(b)
                    else f"on the canvas, expected < {THRESHOLD_PX:g} px (an ignore region)"
                ] += 1
    # Negatives: frames with no near/mid ball. A known ball they hold on the canvas becomes an
    # ignore region (no positive and no background loss), so it is never taught as background.
    negatives = {}
    for gid, frame, origin in background:
        key = (gid, frame)
        if gid in canvas and key not in positives:
            negatives[key] = origin
    pos_frames = defaultdict(list)
    for g, f in positives:
        pos_frames[g].append(f)
    for gid in sorted(canvas):
        cands = sorted(
            f
            for (g, f), bs in by_frame.items()
            if g == gid
            and (g, f) not in positives
            and (g, f) not in negatives
            and all(b.source.startswith("human_label") for b in bs)
            and all(abs(f - p) >= NEGATIVE_GAP_FRAMES for p in pos_frames[gid])
        )
        if cands:
            step = max(1, len(cands) // NEGATIVES_PER_GAME)
            for f in cands[::step][:NEGATIVES_PER_GAME]:
                negatives[(gid, f)] = (
                    f"trusted label row, no ball at {THRESHOLD_PX:g} px or more"
                )
    # Near hard negatives: on a positive frame they join its row; any other frame becomes (or stays)
    # a negative, with the tracked ball as an ignore region.
    near_plan = Counter()
    track_ignore: dict[tuple[str, int], list[dict]] = {}
    for key, spots in sorted(near_hard.items()):
        gid = key[0]
        if gid not in canvas:
            near_plan["left out: game has no band"] += len(spots)
            continue
        hard_by_frame[key] = hard_by_frame.get(key, []) + spots
        if key in positives:
            near_plan["frames: positive frame"] += 1
            continue
        if key not in negatives:
            negatives[key] = NEAR_HARD_ORIGIN
            near_plan["frames: new negative frame"] += 1
        else:
            near_plan["frames: already a negative frame"] += 1
        tx, ty = near_track[key]
        tb = Ball(gid, key[1], tx, ty, "b_track", "the tracked ball (detector B)")
        d = float(geo[gid].expected_ball_diameter_px(np.array([[tx, ty]]))[0])
        track_ignore[key] = [ignore_region(tb, d)]

    # At most HARD_FRAME_SHARE_MAX of all frames carry a hard negative: thin the frames added only
    # for Near hard negatives, evenly per game.
    def has_negative(spots):
        # counted before the image check in ``cut``, which may turn spots into ignore regions:
        # conservative, the cap can only thin more than needed
        return bool(spots)

    added = sorted(k for k, o in negatives.items() if o == NEAR_HARD_ORIGIN)
    total = len(positives) + len(negatives)
    hard_other = sum(
        1
        for k in set(positives) | set(negatives)
        if negatives.get(k) != NEAR_HARD_ORIGIN
        and has_negative(hard_by_frame.get(k, []))
    )
    room = max(
        0,
        math.floor(
            (HARD_FRAME_SHARE_MAX * (total - len(added)) - hard_other)
            / (1 - HARD_FRAME_SHARE_MAX)
        ),
    )
    if len(added) > room:
        keep = set()
        by_g = defaultdict(list)
        for k in added:
            by_g[k[0]].append(k)
        # share of the room per game in proportion to its frames, spread over each game
        for gid, ks in sorted(by_g.items()):
            n = round(room * len(ks) / len(added))
            if n:
                idx = np.linspace(0, len(ks) - 1, n).round().astype(int)
                keep |= {ks[i] for i in idx}
        for k in added:
            if k not in keep:
                del negatives[k]
                track_ignore.pop(k, None)
                hard_by_frame.pop(k, None)
                near_plan["frames: dropped for the hard-frame share"] += 1
    if near_hard:
        log(f"Near hard negatives planned: {dict(near_plan)}")
    assert_no_held_out(g for g, _ in list(positives) + list(negatives))
    log(
        f"planned {len(positives)} positive and {len(negatives)} negative frames; skipped {dict(skip)}"
    )

    if args.plan_only:
        plan_counts = Counter()
        for (g, f), bs in positives.items():
            for b in bs:
                plan_counts[
                    ("machine" if is_machine(b.source) else "human or reviewed", g)
                ] += 1
        summary = {
            "positive_frames": len(positives),
            "negative_frames": len(negatives),
            "boxes_by_origin_and_game": {
                f"{o} | {g}": n for (o, g), n in sorted(plan_counts.items())
            },
            "machine": machine_stats,
            "cameras": {
                "{}x{}".format(*k): {kk: vv for kk, vv in v.items() if kk != "games"}
                for k, v in camera_spec.items()
            },
            "tops": {g: {str(t): v for t, v in tt.items()} for g, tt in tops.items()},
            "skipped": dict(skip),
            "dropped": dict(dropped),
            "b_tiles": dict(tile_counts),
            "label_files": label_counts,
        }
        (out / "plan.json").write_text(json.dumps(summary, indent=1, default=list))
        log("plan only: " + json.dumps(summary, default=list)[:4000])
        return

    # Decode: one segment at a time, copied to local SSD first.
    plan_frames = {
        **dict.fromkeys(positives, "positive"),
        **dict.fromkeys(negatives, "negative"),
    }
    register_frames = defaultdict(set)
    for key, bs in positives.items():
        for b in bs:
            if b.register and id(b) in targets:
                register_frames[b.game].add(b.register["frame"])
    rows, rejected, segments_used = [], [], {}
    tiles_dir = Path(args.tiles)
    for gid in sorted({g for g, _ in plan_frames}):
        m = meta[gid]
        segs = m["meta"]["segments"]
        wanted = {f for g, f in plan_frames if g == gid} | register_frames[gid]
        for s in sorted(segs, key=lambda z: int(z["global_offset"])):
            lo, hi = int(s["global_offset"]), int(s["global_offset"]) + int(s["frames"])
            here = sorted(f for f in wanted if lo <= f < hi)
            if not here:
                continue
            wait_for_ram(log)
            raw = m["home"] / f"{s['seg']}.mp4"
            if not raw.exists():
                rejected += [
                    {"game": gid, "frame": f, "reason": "segment clip missing"}
                    for f in here
                ]
                continue
            if raw.stat().st_size + 2 * 1024**3 > shutil.disk_usage(work).free:
                raise OSError("not enough local SSD space for one segment")
            t0 = time.monotonic()
            with tempfile.TemporaryDirectory(prefix="near-mid-", dir=work) as scratch:
                cached = Path(scratch) / raw.name
                digest = hashlib.sha256()
                with open(raw, "rb") as src, open(cached, "xb") as dst:
                    while chunk := src.read(8 * 1024**2):
                        dst.write(chunk)
                        digest.update(chunk)
                if cached.stat().st_size != raw.stat().st_size:
                    raise OSError(f"incomplete copy of {raw}")
                segments_used[f"{gid}/{s['seg']}"] = {
                    "path": str(raw),
                    "sha256": digest.hexdigest(),
                }
                seen = set()
                registered = {}
                held_frames = {}
                for f, image in iter_frames_from_segments(
                    Path(scratch), [s], here, m["rotation"], hwaccel=False
                ):
                    seen.add(f)
                    if tuple(image.shape[1::-1]) != tuple(m["size"]):
                        raise ValueError(
                            f"{gid} frame {f}: unexpected size {image.shape}"
                        )
                    if f in register_frames[gid]:
                        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                        for key, bs in positives.items():
                            for b in bs:
                                if (
                                    key[0] == gid
                                    and b.register
                                    and b.register["frame"] == f
                                ):
                                    tile = cv2.imread(
                                        str(tiles_dir / b.register["tile"]),
                                        cv2.IMREAD_GRAYSCALE,
                                    )
                                    if tile is None:
                                        registered[id(b)] = (
                                            0.0,
                                            [99, 99],
                                            "tile missing",
                                        )
                                    else:
                                        peak, shift = registration(
                                            gray, tile, b.register["origin"]
                                        )
                                        registered[id(b)] = (peak, shift, None)
                    if (gid, f) in plan_frames:
                        held_frames[f] = image
                    # Frames are yielded in order; cut every planned frame once its registrations are known.
                    for pf in sorted(held_frames):
                        bs = by_frame.get((gid, pf), [])
                        pending = [
                            b
                            for b in bs
                            if id(b) in targets
                            and b.register
                            and id(b) not in registered
                            and lo <= b.register["frame"] < hi
                            and b.register["frame"] > f
                        ]
                        if pending:
                            continue
                        img = held_frames.pop(pf)
                        rows.append(
                            cut(
                                gid,
                                pf,
                                img,
                                bs,
                                plan_frames[(gid, pf)],
                                negatives.get((gid, pf)),
                                canvas[gid],
                                registered,
                                expected,
                                out,
                                log,
                                rejected,
                                m["rotation"],
                                hard_by_frame.get((gid, pf), []),
                                targets,
                                track_ignore.get((gid, pf), []),
                            )
                        )
                for pf, img in sorted(held_frames.items()):
                    rows.append(
                        cut(
                            gid,
                            pf,
                            img,
                            by_frame.get((gid, pf), []),
                            plan_frames[(gid, pf)],
                            negatives.get((gid, pf)),
                            canvas[gid],
                            registered,
                            expected,
                            out,
                            log,
                            rejected,
                            m["rotation"],
                            hard_by_frame.get((gid, pf), []),
                            targets,
                            track_ignore.get((gid, pf), []),
                        )
                    )
                missing = set(here) - seen
                rejected += [
                    {"game": gid, "frame": f, "reason": "frame not decoded"}
                    for f in sorted(missing)
                ]
            log(
                f"{gid} {s['seg']}: {len(here)} frames in {time.monotonic() - t0:.0f} s; rows {sum(r is not None for r in rows)}"
            )
    rows = [r for r in rows if r is not None]
    rows, trimmed = trim_hard_share(rows, out)
    hard_rows = sum(1 for r in rows if r["hard_negatives"])
    log(
        f"rows with a hard negative: {hard_rows}/{len(rows)}; "
        f"{trimmed} Near-only rows dropped for the share"
    )
    assert_no_held_out(r["game"] for r in rows)
    if any(held_out_reason(Path(r["crop"]).name.split("-")[0]) for r in rows):
        raise HeldOutGameError("a held-out crop was written")

    # Manifest.
    bins = [(0, 6), (6, 8), (8, 10), (10, 12), (12, 14), (14, 20), (20, 1e9)]
    size_bins = {"human or reviewed": Counter(), "machine": Counter()}
    by_source = Counter()
    per_game = defaultdict(Counter)
    per_camera = defaultdict(Counter)
    hard_counts = Counter()
    dropped_counts = Counter()
    refused_no_people = defaultdict(Counter)
    ignore_counts = Counter()
    for r in rows:
        cam = "{}x{}".format(*meta[r["game"]]["size"])
        per_game[r["game"]][r["kind"] + "_frames"] += 1
        per_camera[cam][r["kind"] + "_frames"] += 1
        for h in r.get("hard_negatives", []):
            src = {"near": "Near", "b": "B"}[h["source"]]
            hard_counts[f"{src}: {h['category']}"] += 1
            per_game[r["game"]][f"hard negative ({src}): {h['category']}"] += 1
        for h in r.get("hard_negatives_dropped", []):
            src = {"near": "Near", "b": "B"}[h["source"]]
            dropped_counts[f"{src}: {h['dropped'].split(':')[0]}"] += 1
            if h["dropped"] == NO_PEOPLE_DROP:
                refused_no_people[src][r["game"]] += 1
        for g in r["ignore"]:
            ignore_counts[g.get("why") or "known ball, not a target"] += 1
        for b in r["boxes"]:
            lo_, hi_ = next(x for x in bins if x[0] <= b["expected_d"] < x[1])
            origin = "machine" if is_machine(b["source"]) else "human or reviewed"
            size_bins[origin][f"{lo_}-{hi_ if hi_ < 1e9 else 'up'}"] += 1
            per_game[r["game"]][f"{origin} boxes"] += 1
            per_camera[cam][f"{origin} boxes"] += 1
            for src in b["source"].split("+"):
                by_source[src] += 1
    sheet = contact_sheet(rows, out, out / "machine_contact_sheet.png")
    near_sheet = contact_sheet(
        rows,
        out,
        out / "near_hard_negative_contact_sheet.png",
        n=40,
        field="hard_negatives",
        keep=lambda h: h.get("source") == "near",
    )
    as_ignore_sheet = contact_sheet(
        rows,
        out,
        out / "hard_as_ignore_contact_sheet.png",
        n=40,
        field="ignore",
        keep=lambda g: g.get("source") in HARD_IGNORE_SOURCES,
    )
    hard_sheet = contact_sheet(
        rows,
        out,
        out / "hard_negative_contact_sheet.png",
        n=40,
        field="hard_negatives",
        keep=lambda h: True,
    )
    refused_sheet = contact_sheet(
        rows,
        out,
        out / "machine_refused_contact_sheet.png",
        n=50,
        field="ignore",
        keep=lambda g: is_machine(g["source"]) and "why" in g,
    )
    log(
        f"contact sheets: {as_ignore_sheet} ball-like spots ignored, {hard_sheet} hard negatives (spot-check them), {refused_sheet} refused machine"
    )
    log(
        f"contact sheet: {near_sheet} Near hard negatives in "
        f"{out / 'near_hard_negative_contact_sheet.png'}"
    )
    image_sheet = contact_sheet(
        rows,
        out,
        out / "image_sized_contact_sheet.png",
        keep=lambda b: b["size_source"] == "image",
    )
    size_sources = Counter(b["size_source"] for r in rows for b in r["boxes"])
    log(f"contact sheet: {sheet} machine boxes in {out / 'machine_contact_sheet.png'}")
    dataset = {"schema": SCHEMA, "rows": rows}
    (out / "dataset.json").write_text(json.dumps(dataset, indent=1, allow_nan=False))
    geometry_file = repo / "video_grouper" / "inference" / "world_geometry.py"
    manifest = {
        "schema": SCHEMA,
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "minutes": round((time.time() - started) / 60, 1),
        "code_commit": code_commit,
        "builder_sha256": sha256_file(__file__),
        "geometry": {
            "module": "video_grouper/inference/world_geometry.py",
            "sha256": sha256_file(geometry_file),
            "call": "build_field_geometry(polygon, image_size=source_size).expected_ball_diameter_px",
        },
        "code_modules": {
            m: sha256_file(repo / m)
            for m in (
                "training/data_prep/near_mid_dataset.py",
                "video_grouper/inference/world_geometry.py",
                "video_grouper/inference/experiment_framer.py",
                "training/data_prep/segment_decode.py",
                "training/data_prep/game_sidecars.py",
                "training/cli/ball_box_measure.py",
            )
        },
        "init": {
            "sha256": args.init_sha256,
            "choice": args.init_note,
            "checked": "not read by the builder; the trainer must check the file against this hash",
        },
        "machine_labels": {
            "box": f"sized from the image only: a clean fit of {MACHINE_FIT_MIN_RATIO}x to "
            f"{MACHINE_FIT_MAX_RATIO}x the expected diameter; otherwise, or held (inside a person "
            f"box above its bottom {HELD_FEET_SHARE:g}), an ignore region",
            "filter": {
                "min_score": MACHINE_MIN_SCORE,
                "inside_polygon": True,
                "min_expected_d": THRESHOLD_PX,
                "selected_by": "experiment_framer.track_ball (default TrackConfig), linked step",
                "min_run_samples": MACHINE_MIN_RUN,
                "fixed_responses_removed": "experiment_framer.remove_fixed",
                "active_halves": True,
            },
            "cap_per_game": MACHINE_CAP_PER_GAME,
            "cap_by_game": machine_cap,
            "spacing_frames": MACHINE_SPACING_FRAMES,
            "per_game": machine_stats,
            "contact_sheet": {"file": "machine_contact_sheet.png", "boxes": sheet},
            "excluded_runs": EXCLUDED_MACHINE_RUNS,
        },
        "near_hard_negatives": {
            "source": "the product's Near detector and person detector on B half runs "
            "(near_frames, people), game.json's frame axis",
            "min_score": NEAR_HARD_MIN_SCORE,
            "away_px": NEAR_HARD_AWAY_PX,
            "away_from": "human-set and reviewed balls, and the tracked ball, within "
            f"+-{NEAR_HARD_NEIGHBOUR_SAMPLES} samples",
            "needs_tracked_ball": "yes; it is an ignore region on the frame",
            "groups": {
                "static spot": "fixed_response_rows with min_run_s "
                f"{NEAR_HARD_STATIC_MIN_S:g} (may be spare balls)",
                "looks like a ball": f"B >= {HARD_MIN_SCORE} within max({NEAR_BALL_LIKE_PX:g} px, "
                "d/2)",
                "head or player": "top third of a person box",
                "below field": "outside the field polygon",
                "other": "none of the above",
            },
            "ball_in_the_image": "a spot of any group, B's or Near's, is an ignore region where "
            "the image shows a ball (image_looks_like_ball), a negative otherwise",
            "second_ball": "a frame where any remaining spot has a ball-sized image fit of either "
            f"polarity ({MACHINE_FIT_MIN_RATIO:g}-{MACHINE_FIT_MAX_RATIO:g} x expected) keeps "
            "none of its spots as negatives (hard_negatives_dropped)",
            "at_person": "a spot inside a person box below its head zone, or within one ball "
            "size of the box's bottom edge, is dropped (a ball at a foot or in hands); head-zone "
            "spots stay negatives. Needs person boxes in the half run (machine_labels "
            "people_boxes); a run without them has its spots refused (NO_PEOPLE_DROP) unless "
            "they are on reviewed_negative",
            "reviewed_not_negative": [
                {"game": g, "frame": f, "x": x, "y": y, "why": w}
                for (g, f, x, y), w in sorted(REVIEWED_NOT_NEGATIVE.items())
            ],
            "reviewed_negative": [
                {"game": g, "frame": f, "x": x, "y": y, "what": w}
                for (g, f, x, y), w in sorted(REVIEWED_NEGATIVE.items())
            ],
            "cap_frames_per_game_group": NEAR_HARD_CAP_PER_GAME_GROUP,
            "max_share_of_rows_with_a_hard_negative": HARD_FRAME_SHARE_MAX,
            "contact_sheets": {
                "hard_as_ignore_contact_sheet.png": as_ignore_sheet,
                "hard_negative_contact_sheet.png": hard_sheet,
                "machine_refused_contact_sheet.png": refused_sheet,
            },
            "plan": dict(near_plan),
            "contact_sheet": {
                "file": "near_hard_negative_contact_sheet.png",
                "points": near_sheet,
            },
        },
        "rules": {
            "threshold_px": THRESHOLD_PX,
            "alternates_px": list(ALTERNATE_THRESHOLDS_PX),
            "canvas": "video_grouper.inference.near_detector.NearCanvas.for_game (the product's)",
            "target": f"known ball on the canvas, expected >= {THRESHOLD_PX:g} px",
            "ignore": {
                "what": "every other known ball on the stored crop",
                "growth": IGNORE_GROWTH,
                "min_margin_px": IGNORE_MIN_MARGIN_PX,
                "fallback_d_px": IGNORE_FALLBACK_D_PX,
            },
            "box": f"side {BOX_FACTOR} x d; d = human, else measured (EXP-HYB-07), else expected",
            "margin_px": MARGIN_PX,
            "on_frame_rule_date": ON_FRAME_RULE_DATE,
            "registration": {
                "ncc": REGISTRATION_NCC,
                "shift_px": REGISTRATION_SHIFT_PX,
            },
        },
        "held_out": {
            "rule": {f"{d} {w}": why for (d, w), why in HELD_OUT.items()},
            "registry_entries": held,
        },
        "cameras": {
            f"{w}x{h}": dict(spec, games=spec["games"])
            for (w, h), spec in camera_spec.items()
        },
        "games": {
            gid: {
                "rows": dict(per_game.get(gid, {})),
                "polygon_sha256": polygon_sha256(
                    np.asarray(meta[gid]["polygon"], dtype=np.float64)
                ),
                "video_rotation": meta[gid]["rotation"],
                "band_top": {
                    str(t): (v[0] if v else None) for t, v in tops[gid].items()
                },
                "smallest_in_band_px": {
                    str(t): (round(v[1], 2) if v else None)
                    for t, v in tops[gid].items()
                },
                "field_polygon": np.asarray(
                    meta[gid]["polygon"], dtype=np.float64
                ).tolist(),
                "canvas": dict(
                    canvas[gid].spec(),
                    built_by="NearCanvas.for_game(source_size, field_polygon)",
                    scale=list(canvas[gid].scale),
                )
                if gid in canvas
                else None,
                "label_file_rows": label_counts.get(gid),
            }
            for gid in sorted(tops)
        },
        "counts": {
            "frames": len(rows),
            "positive_frames": sum(r["kind"] == "positive" for r in rows),
            "negative_frames": sum(r["kind"] == "negative" for r in rows),
            "negative_frames_by_origin": dict(
                Counter(r["negative_from"] for r in rows if r["kind"] == "negative")
            ),
            "ignore_regions": sum(len(r["ignore"]) for r in rows),
            "ignore_regions_by_kind": dict(
                Counter(r["kind"] for r in rows for _ in r["ignore"])
            ),
            "boxes": sum(len(r["boxes"]) for r in rows),
            "boxes_by_source": dict(by_source),
            "boxes_by_expected_size_px": {
                k: dict(sorted(v.items(), key=lambda kv: float(kv[0].split("-")[0])))
                for k, v in size_bins.items()
            },
            "per_camera": {k: dict(v) for k, v in per_camera.items()},
            "hard_negatives_by_category": dict(hard_counts),
            "hard_negatives_dropped": dict(dropped_counts),
            "hard_negatives_refused_no_person_boxes": {
                src: {"total": sum(c.values()), **dict(c)}
                for src, c in refused_no_people.items()
            },
            "ignore_regions_by_reason": dict(ignore_counts),
            "boxes_by_size_source": dict(size_sources),
            "image_sized_contact_sheet": {
                "file": "image_sized_contact_sheet.png",
                "boxes": image_sheet,
            },
            "b_tile_frames": dict(tile_counts),
            "dropped_before_selection": dict(dropped),
            "skipped_positions": dict(skip),
            "rejected": Counter(r["reason"] for r in rejected),
        },
        "rejected": rejected,
        "inputs": inputs,
        "segments": segments_used,
        "tiles": {
            b: sha256_file(tiles_dir / b) if (tiles_dir / b).exists() else None
            for b in sorted(
                {x["tile"] for r in rows for x in r["boxes"] if x.get("tile")}
            )
        },
        "dataset_sha256": sha256_file(out / "dataset.json"),
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1, allow_nan=False, default=list)
    )
    (out / "README.md").write_text(
        build_readme(manifest, sha256_file(out / "manifest.json"))
    )
    log(f"done: {manifest['counts']}")
    log(f"manifest sha256 {sha256_file(out / 'manifest.json')}")


def build_readme(manifest: dict, manifest_sha256: str) -> str:
    """The provenance README written beside a build: what it is, what made it, from what."""
    c = manifest["counts"]
    inputs = "\n".join(
        f"- `{k}`: `{v.get('path')}` (sha256 `{v.get('sha256')}`)"
        for k, v in sorted((manifest.get("inputs") or {}).items())
        if isinstance(v, dict)
    )
    return f"""# Near/mid ball dataset ({manifest["schema"]})

Built {manifest["built"]} in {manifest["minutes"]} min by
`python -m training.data_prep.near_mid_dataset` at soccer-cam commit `{manifest["code_commit"]}`
(builder sha256 `{manifest["builder_sha256"]}`).

- `manifest.json` (sha256 `{manifest_sha256}`): rules, per-game canvases and counts, rejections,
  inputs; `dataset.json` (sha256 `{manifest["dataset_sha256"]}`): one row per frame.
- `crops/`: one JPEG (quality {JPEG_QUALITY}) per row, stored at the game's canvas scale:
  the product's `band_canvas` content of the decoded frame (`NearCanvas.for_game`), then the rows
  below the band at the same scale for origin jitter (`canvas_crop`; read with
  `canvas_crop_input`). Each row's `crop_sha256` pins its file.
- Contact sheets (`*_contact_sheet.png`) for visual checks.

{c["frames"]} frames: {c["positive_frames"]} positive, {c["negative_frames"]} negative;
{c["boxes"]} boxes ({", ".join(f"{k} {v}" for k, v in sorted(c["boxes_by_source"].items()))}).
Held-out games are never read (see `held_out` in the manifest).

## Inputs

{inputs}

Derived data: regenerable by rerunning the builder at the commit above on the same inputs.
"""


def trim_hard_share(rows: list[dict], out: Path) -> tuple[list[dict], int]:
    """Drop rows planned only for Near hard negatives, evenly over each game, until at most
    ``HARD_FRAME_SHARE_MAX`` of the rows carry a hard negative; their crops are deleted."""
    hard = sum(1 for r in rows if r["hard_negatives"])
    excess = math.ceil(
        (hard - HARD_FRAME_SHARE_MAX * len(rows)) / (1 - HARD_FRAME_SHARE_MAX) - 1e-9
    )
    if excess <= 0:
        return rows, 0
    near_only = [
        i for i, r in enumerate(rows) if r["negative_from"] == NEAR_HARD_ORIGIN
    ]
    if excess > len(near_only):
        raise ValueError("hard-negative share over the limit without Near-only rows")
    # evenly spaced indices are distinct while excess <= len(near_only)
    drop = {
        near_only[i]
        for i in np.linspace(0, len(near_only) - 1, excess).round().astype(int)
    }
    for i in drop:
        (out / rows[i]["crop"]).unlink()
    return [r for i, r in enumerate(rows) if i not in drop], len(drop)


def image_looks_like_ball(image_measure: dict, expected_d: float) -> bool:
    """A clean, light image fit of ``MACHINE_FIT_MIN_RATIO`` to ``MACHINE_FIT_MAX_RATIO`` x the
    expected diameter: what a white ball looks like."""
    d = image_measure.get("d")
    return (
        d is not None
        and image_measure.get("polarity") == "light"
        and math.isfinite(expected_d)
        and expected_d > 0
        and MACHINE_FIT_MIN_RATIO <= d / expected_d <= MACHINE_FIT_MAX_RATIO
    )


def machine_box_refusal(
    b: "Ball", image_measure: dict, expected_d: float
) -> str | None:
    """Why a machine label is not a box (it becomes an ignore region), or ``None``: held or
    carried; no clean image fit; a dark fit (a dark patch of the ball); a fit outside
    ``MACHINE_FIT_MIN_RATIO`` to ``MACHINE_FIT_MAX_RATIO`` x the expected diameter."""
    if b.held:
        return "held or carried (inside a person box above the feet)"
    d = image_measure.get("d")
    if d is None:
        return f"no clean image fit ({image_measure.get('reason')})"
    if not math.isfinite(expected_d) or expected_d <= 0:
        return "no expected size"
    r = d / expected_d
    if image_measure.get("polarity") == "dark":
        return (
            "image fit darker than the grass: a dark patch of the ball or a dark object"
        )
    if r < MACHINE_FIT_MIN_RATIO:
        return f"image fit {r:.2f}x expected: a dark patch, not the ball"
    if r > MACHINE_FIT_MAX_RATIO:
        return f"image fit {r:.2f}x expected"
    return None


def box_weight(b: "Ball", image_measure: dict | None = None) -> float:
    """Training weight of one box: ``AMBIGUOUS_WEIGHT`` where the ball could not be measured
    because it merged with something or its size estimates spread (on the decoded frame, or in
    EXP-HYB-07 on B's tile when the frame gave no measure); 1 otherwise."""
    if image_measure is not None and image_measure.get("d") is not None:
        return 1.0
    if image_measure is not None and image_measure.get("reason") in AMBIGUOUS_MEASURE:
        return AMBIGUOUS_WEIGHT
    if b.measured_d is None and b.measure_reason in AMBIGUOUS_MEASURE:
        return AMBIGUOUS_WEIGHT
    if is_machine(b.source) and b.human_d is None and b.measured_d is None:
        # a machine label with no measured ball: its size and its presence are both unconfirmed
        return AMBIGUOUS_WEIGHT
    return 1.0


def measure_on_frame(image: np.ndarray, x: float, y: float, expected_d: float) -> dict:
    """EXP-HYB-07's ball measure (``training.cli.ball_box_measure.measure_ball``) about ``(x, y)``
    on the decoded native frame, with the router's expected diameter as its prior size."""
    from training.cli.ball_box_measure import measure_ball  # noqa: PLC0415

    if not np.isfinite(expected_d) or expected_d <= 0:
        return {"d": None, "reason": "no_expected_size"}
    h, w = image.shape[:2]
    edge = BOX_FACTOR * expected_d
    if min(x, y, w - 1 - x, h - 1 - y) < edge:
        # the measure mirrors the frame at its border, which doubles a ball cut by the edge
        return {"d": None, "reason": "frame_edge"}
    r = 80
    x0, y0 = max(0, int(round(x)) - r), max(0, int(round(y)) - r)
    win = image[y0 : min(h, int(round(y)) + r + 1), x0 : min(w, int(round(x)) + r + 1)]
    return measure_ball(win, x - x0, y - y0, BOX_FACTOR * expected_d)


def is_machine(source: str) -> bool:
    """A box only detector B's tracked labels support (no human-set or reviewed source)."""
    return set(source.split("+")) == {"machine_b"}


def contact_sheet(
    rows,
    root: Path,
    dest: Path,
    n: int = 50,
    seed: int = 0,
    half: int = 48,
    keep=None,
    field: str = "boxes",
) -> int:
    """A grid of ``n`` random items of each row's ``field`` that ``keep`` accepts (default: machine
    label boxes), from the native crops, ``2 * half`` px each, box drawn. A hard negative has no
    side: its expected ball box is drawn and its group printed."""
    keep = keep or (lambda b: is_machine(b["source"]))
    picks = [(r, b) for r in rows for b in r.get(field) or [] if keep(b)]
    if not picks:
        return 0
    rng = np.random.default_rng(seed)
    chosen = [
        picks[i]
        for i in sorted(rng.choice(len(picks), size=min(n, len(picks)), replace=False))
    ]
    tiles = []
    for r, b in chosen:
        crop = cv2.imread(str(root / r["crop"]))
        c = r["canvas"]
        sx = c["content_size"][0] / c["source_size"][0]
        sy = c["content_size"][1] / (c["band_rows"][1] - c["band_rows"][0])
        x, y = int(round(b["x"] * sx)), int(round((b["y"] - c["band_rows"][0]) * sy))
        pad = cv2.copyMakeBorder(
            crop, half, half, half, half, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
        tile = pad[y : y + 2 * half, x : x + 2 * half].copy()
        s = sx * (b.get("side") or BOX_FACTOR * (b.get("expected_d") or 20.0)) / 2
        cv2.rectangle(
            tile,
            (int(half - s), int(half - s)),
            (int(half + s), int(half + s)),
            (0, 255, 255),
            1,
        )
        tile = cv2.resize(tile, (4 * half, 4 * half), interpolation=cv2.INTER_NEAREST)
        cv2.putText(
            tile,
            f"{r['game'][:22]} {r['frame']}"
            + (
                f" {b.get('category') or b.get('why')}"[:40]
                if b.get("category") or b.get("why")
                else ""
            ),
            (2, 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
        )
        tiles.append(tile)
    cols = 10
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack(
        [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    )
    cv2.imwrite(str(dest), grid)
    return len(chosen)


def cut(
    gid,
    frame,
    image,
    balls,
    kind,
    negative_origin,
    canvas,
    registered,
    expected,
    out,
    log,
    rejected,
    rotation,
    hard=(),
    targets=None,
    extra_ignore=(),
):
    """Write one native crop and its row, or record why it was rejected. Balls in ``targets``
    (ids) are boxes; every other known ball on the stored crop is an ignore region, as is each of
    ``extra_ignore`` (the tracked ball on a Near hard-negative frame). A frame planned only for
    Near hard negatives is rejected when none of them is left."""
    boxes, ignore = [], list(extra_ignore)
    for b in balls:
        if not (canvas.top - MARGIN_PX <= b.y < canvas.bottom + MARGIN_PX):
            continue
        if targets is not None and id(b) not in targets:
            ignore.append(ignore_region(b, expected.get(id(b), float("nan"))))
            continue
        tile = None
        if b.register:
            peak, shift, why = registered.get(
                id(b), (0.0, [99, 99], "no registration for this ball")
            )
            ok = (
                why is None
                and peak >= REGISTRATION_NCC
                and max(map(abs, shift)) <= REGISTRATION_SHIFT_PX
            )
            if not ok:
                # a ball another source vouches for (a human label, a machine label) keeps its frame
                if set(b.source.split("+")) <= {"b_tile", "round5"}:
                    rejected.append(
                        {
                            "game": gid,
                            "frame": frame,
                            "reason": "registration failed",
                            "why": why or "below the NCC or shift limit",
                            "ncc": round(peak, 3),
                            "shift": shift,
                            "register_frame": b.register["frame"],
                            "tile": b.register["tile"],
                            "source": b.source,
                        }
                    )
                    return None
            tile = b.register["tile"]
        im = measure_on_frame(image, b.x, b.y, expected[id(b)])
        if is_machine(b.source):
            why = machine_box_refusal(b, im, expected[id(b)])
            if why:
                ignore.append(
                    {
                        **ignore_region(b, expected[id(b)]),
                        "why": why,
                        "image_measure": im,
                    }
                )
                continue
        side, size_source = box_size(
            b.human_d, b.measured_d, expected[id(b)], im.get("d")
        )
        weight = box_weight(b, im)
        boxes.append(
            {
                "x": round(b.x, 2),
                "y": round(b.y, 2),
                "side": round(side, 2),
                "expected_d": round(expected[id(b)], 2),
                "size_source": size_source,
                "image_measure": im,
                "weight": weight,
                "source": b.source,
                "detail": b.detail,
                "tile": tile,
            }
        )
    # A spot of any category that the image shows as a ball (a spare or still ball, a pile) is an
    # ignore region; one that is not (a bag, a cone, a foot, a shadow) stays a negative. A spot within
    # HARD_AWAY_PX of a box is that ball: it is dropped, never an ignore region over a target.
    as_ignore = set()
    for i, h in enumerate(hard):
        if canvas.top <= h["y"] < canvas.bottom and all(
            math.hypot(h["x"] - b["x"], h["y"] - b["y"]) >= HARD_AWAY_PX for b in boxes
        ):
            d = h.get("expected_d") or float("nan")
            im = measure_on_frame(image, h["x"], h["y"], d)
            if image_looks_like_ball(im, d):
                spot = Ball(
                    gid, frame, h["x"], h["y"], f"{h['source']}_hard", h["category"]
                )
                ignore.append(
                    {
                        **ignore_region(spot, d),
                        "why": h["category"],
                        "image_measure": im,
                    }
                )
                as_ignore.add(i)
            else:
                h["image_check"] = "not a ball in the image"
                h["image_measure"] = im
    if kind == "positive" and not boxes:
        rejected.append(
            {
                "game": gid,
                "frame": frame,
                "reason": "no box left: machine boxes unsized or held",
            }
        )
        return None
    kept_hard = [
        h
        for i, h in enumerate(hard)
        if i not in as_ignore
        and canvas.top <= h["y"] < canvas.bottom
        and all(
            math.hypot(h["x"] - b["x"], h["y"] - b["y"]) >= HARD_AWAY_PX for b in boxes
        )
        and not any(
            abs(h["x"] - g["x"]) <= g["side"] / 2
            and abs(h["y"] - g["y"]) <= g["side"] / 2
            for g in ignore
        )
    ]
    # The image check misses balls that are partly hidden or shadowed (at a foot, in a keeper's
    # hands). A frame where any spot has a ball-sized fit of either polarity may hold a second
    # ball: none of its spots is a negative. Spots reviewed by eye as (maybe) balls are dropped too.
    dropped_hard = []
    if any(ball_sized_in_image(h.get("image_measure") or {}, h) for h in kept_hard):
        dropped_hard = [{**h, "dropped": SECOND_BALL_DROP} for h in kept_hard]
        kept_hard = []
    # A spot at a person below the head (a ball at a foot or in hands) is never a negative.
    dropped_hard += [
        {**h, "dropped": AT_PERSON_DROP} for h in kept_hard if h.get("at_person")
    ]
    kept_hard = [h for h in kept_hard if not h.get("at_person")]
    for h in list(kept_hard):
        why = REVIEWED_NOT_NEGATIVE.get((gid, int(frame), round(h["x"]), round(h["y"])))
        if why:
            dropped_hard.append({**h, "dropped": f"reviewed by eye: {why}"})
            kept_hard.remove(h)
    # A run without person boxes cannot rule out a ball at a foot: its spots are refused unless
    # the eye review kept them.
    for h in list(kept_hard):
        what = REVIEWED_NEGATIVE.get((gid, int(frame), round(h["x"]), round(h["y"])))
        if what:
            h["reviewed_negative"] = what
        elif h.get("people_known") is False:
            dropped_hard.append({**h, "dropped": NO_PEOPLE_DROP})
            kept_hard.remove(h)
    if negative_origin == NEAR_HARD_ORIGIN and not any(
        h.get("source") == "near" for h in kept_hard
    ):
        rejected.append(
            {
                "game": gid,
                "frame": frame,
                "reason": "Near hard negatives all off the canvas or in an ignore region",
            }
        )
        return None
    stored, native_end = canvas_crop(image, canvas)
    name = f"{gid}-{frame}.jpg"
    dest = out / "crops" / name
    if dest.exists() or not cv2.imwrite(
        str(dest), stored, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    ):
        raise OSError(dest)
    return {
        "game": gid,
        "frame": frame,
        "kind": kind,
        "negative_from": negative_origin,
        "crop": f"crops/{name}",
        "crop_sha256": sha256_file(dest),
        "crop_scale": "canvas",
        "crop_native_rows": [canvas.top, native_end],
        "video_rotation": rotation,
        "canvas": canvas.spec(),
        "sample_weight": CAMERA_SAMPLE_WEIGHT[tuple(canvas.source_size)],
        "boxes": boxes,
        "ignore": ignore,
        "hard_negatives": kept_hard,
        "hard_negatives_dropped": dropped_hard,
    }


def ignore_region(b: "Ball", expected_d: float) -> dict:
    """A generous square around a known ball that is not a target: the ball box (``BOX_FACTOR`` x
    the person-drawn, measured or expected diameter; ``IGNORE_FALLBACK_D_PX`` when none is known)
    grown to ``IGNORE_GROWTH`` x its side, at least ``IGNORE_MIN_MARGIN_PX`` more on each side."""
    d = next(
        (
            v
            for v in (b.human_d, b.measured_d, expected_d)
            if v is not None and math.isfinite(v) and v > 0
        ),
        IGNORE_FALLBACK_D_PX,
    )
    ball = BOX_FACTOR * d
    side = max(IGNORE_GROWTH * ball, ball + 2 * IGNORE_MIN_MARGIN_PX)
    return {
        "x": round(b.x, 2),
        "y": round(b.y, 2),
        "side": round(side, 2),
        "ball_side": round(ball, 2),
        "expected_d": round(expected_d, 2) if math.isfinite(expected_d) else None,
        "source": b.source,
        "detail": b.detail,
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--registry", required=True)
    p.add_argument("--round5-plan", required=True, help="round 5's source-plan.json")
    p.add_argument(
        "--round5-base",
        required=True,
        help="round 3's prepared dataset.json (round 5's base rows)",
    )
    p.add_argument(
        "--round5-mined",
        required=True,
        help="round 4's mined.json (background canvases)",
    )
    p.add_argument(
        "--measure",
        required=True,
        help="EXP-HYB-07 measure.json (B's tile labels and sizes)",
    )
    p.add_argument("--tiles", required=True, help="B's train tile directory")
    p.add_argument(
        "--init-sha256",
        required=True,
        help="the checkpoint training on this set starts from",
    )
    p.add_argument(
        "--init-note",
        required=True,
        help="why that checkpoint (recorded in the manifest)",
    )
    p.add_argument(
        "--machine-run",
        action="append",
        help="a production run directory (spec.json + detections.json) of an admitted game",
    )
    p.add_argument("--out", required=True)
    p.add_argument(
        "--plan-only", action="store_true", help="select rows and stop before decoding"
    )
    p.add_argument("--work", required=True, help="local SSD scratch for segment copies")
    args = p.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{64}", args.init_sha256):
        raise SystemExit("--init-sha256 must be a sha256")
    for flag in ("out", "work"):
        if str(getattr(args, flag)).upper().startswith("C:"):
            raise SystemExit(f"--{flag} must not be on C:")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    build(args)


if __name__ == "__main__":
    sys.exit(main())
