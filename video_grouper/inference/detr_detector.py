"""Box-query (DETR-family) ball detector: one image input, a boxes output and a logits output.

The model sees the frame at native resolution: the field band (the field outline's bounding box,
with room above for airborne balls) is cut into square tiles, each resized to the model's input.
That is the geometry the box arms were trained and evaluated on (EXP-BALL chain 2); a downscaled
panorama would halve the ball's size. Overlapping tiles are merged by a greedy distance NMS.
"""

import json
import logging

import cv2
import numpy as np
import onnxruntime as ort

from video_grouper.inference.ball_detector import (
    CandidateRow,
    DetectorConfig,
    DetectorFrame,
)

logger = logging.getLogger(__name__)

TILE = 560  # source px per tile, before the resize to the model input
TILE_OVERLAP = 64
BAND_ABOVE = 160  # px above the far touchline kept for airborne balls
BAND_BELOW = 60
BAND_SIDE = 40
MERGE_RADIUS = 12.0  # source px
SCORE_FLOOR = 0.05
TOP_K = 20
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def field_band_rect(polygon, w: int, h: int) -> tuple[int, int, int, int]:
    """``(x0, y0, x1, y1)`` covering the field outline, with room above for airborne balls."""
    p = np.asarray(polygon, float)
    y0 = max(0, int(p[:, 1].min()) - BAND_ABOVE)
    y1 = min(h, int(p[:, 1].max()) + BAND_BELOW)
    x0 = max(0, int(p[:, 0].min()) - BAND_SIDE)
    x1 = min(w, int(p[:, 0].max()) + BAND_SIDE)
    return x0, y0, x1, y1


def tile_origins(
    rect: tuple[int, int, int, int], tile: int = TILE, overlap: int = TILE_OVERLAP
) -> list[tuple[int, int]]:
    """Top-left corners of overlapping square tiles covering ``rect``; the last row and
    column are pulled back so every tile lies inside it."""
    x0, y0, x1, y1 = rect
    xs = list(range(x0, max(x0 + 1, x1 - tile + 1), tile - overlap)) or [x0]
    if xs[-1] + tile < x1:
        xs.append(max(x0, x1 - tile))
    ys = list(range(y0, max(y0 + 1, y1 - tile + 1), tile - overlap)) or [y0]
    if ys[-1] + tile < y1:
        ys.append(max(y0, y1 - tile))
    return [(x, y) for y in ys for x in xs]


def far_band_tile_origins(
    polygon,
    w: int,
    h: int,
    *,
    near_band_y: int = 832,
    tile: int = TILE,
    overlap: int = TILE_OVERLAP,
) -> list[tuple[int, int]]:
    """Tile origins restricted to the far band (above ``near_band_y``) intersecting the field
    trapezoid (expanded upward by ``BAND_ABOVE`` for airborne balls). Skips redundant near-band
    tiles already covered by ``near_band_detect`` and empty non-field corners."""
    x0, y0, x1, y1 = field_band_rect(polygon, w, h)
    # Keep tiles whose top sits above near_band_y (small overlap into near band is fine)
    far_y1 = min(y1, max(y0 + tile, near_band_y + overlap))
    origins = tile_origins((x0, y0, x1, far_y1), tile=tile, overlap=overlap)
    poly = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    poly_cv = poly.reshape(-1, 1, 2)
    kept: list[tuple[int, int]] = []
    for ox, oy in origins:
        # Keep tile if any corner/center is within BAND_ABOVE+BAND_SIDE of the field polygon
        # or if it sits vertically above the field's x-span (airborne dome)
        pts = [
            (ox, oy),
            (ox + tile, oy),
            (ox, oy + tile),
            (ox + tile, oy + tile),
            (ox + tile * 0.5, oy + tile * 0.5),
        ]
        near_poly = any(
            cv2.pointPolygonTest(poly_cv, (float(px), float(py)), True) >= -BAND_ABOVE
            for px, py in pts
        )
        if near_poly:
            kept.append((ox, oy))
    return kept or origins


def active_far_tiles(
    far_origins: list[tuple[int, int]],
    infield_player_xs: np.ndarray,
    *,
    pad_px: float = 400.0,
    tile: int = TILE,
) -> list[tuple[int, int]]:
    """Subset of ``far_origins`` overlapping the active in-field player x-span [p10-pad, p90+pad]."""
    if len(infield_player_xs) < 6:
        return far_origins
    lo = float(np.percentile(infield_player_xs, 10)) - pad_px
    hi = float(np.percentile(infield_player_xs, 90)) + pad_px
    sel = [o for o in far_origins if (o[0] + tile >= lo) and (o[0] <= hi)]
    return sel or far_origins


def merge(cands: list[CandidateRow], radius: float, top_k: int) -> list[CandidateRow]:
    """Greedy distance NMS across overlapping tiles, highest confidence first."""
    keep: list[CandidateRow] = []
    r2 = radius * radius
    for c in sorted(cands, key=lambda c: -c[2]):
        if all((c[0] - k[0]) ** 2 + (c[1] - k[1]) ** 2 > r2 for k in keep):
            keep.append(c)
            if len(keep) >= top_k:
                break
    return keep


def decode(
    boxes: np.ndarray, logits: np.ndarray, tile_px: int, floor: float
) -> list[tuple[float, float, float, float]]:
    """``(cx, cy, score, size)`` in tile px for each query above ``floor``.

    ``boxes`` are normalised centre/size rows, ``logits`` per-class scores; every class of a
    fine-tuned ball model counts as ball, so a query's score is its best class's sigmoid."""
    b = np.asarray(boxes, np.float32).reshape(-1, 4)
    lg = np.asarray(logits, np.float32).reshape(len(b), -1)
    score = 1.0 / (1.0 + np.exp(-lg.max(axis=1)))
    keep = score > floor
    b, score = b[keep] * tile_px, score[keep]
    size = np.maximum(b[:, 2], b[:, 3])
    return [
        (float(x), float(y), float(s), float(d))
        for (x, y, _w, _h), s, d in zip(b, score, size, strict=True)
    ]


def _normalisation(session: ort.InferenceSession) -> tuple[np.ndarray, np.ndarray]:
    meta = session.get_modelmeta().custom_metadata_map
    for v in meta.values():
        try:
            info = json.loads(v)
        except (TypeError, ValueError):
            continue
        if isinstance(info, dict) and "means" in info and "stds" in info:
            return np.asarray(info["means"], np.float32), np.asarray(
                info["stds"], np.float32
            )
    return np.asarray(IMAGENET_MEAN, np.float32), np.asarray(IMAGENET_STD, np.float32)


def _box_output_first(outs) -> bool:
    """True when output 0 holds the boxes. RF-DETR exports boxes first, D-FINE logits first;
    a 4-class model is ambiguous by shape, so the output name decides there."""
    a, b = (o.shape or [] for o in outs)
    if a[-1] == 4 and b[-1] != 4:
        return True
    if b[-1] == 4 and a[-1] != 4:
        return False
    return "logit" not in outs[0].name.lower()


def is_box_query_model(session: ort.InferenceSession) -> bool:
    """One NCHW RGB input; outputs ``[1, Q, 4]`` boxes and ``[1, Q, C]`` logits, in either order."""
    ins, outs = session.get_inputs(), session.get_outputs()
    if len(ins) != 1 or len(outs) != 2:
        return False
    shape = ins[0].shape or []
    if len(shape) != 4 or shape[1] != 3:
        return False
    a, b = (o.shape or [] for o in outs)
    return len(a) == 3 and len(b) == 3 and 4 in (a[-1], b[-1]) and a[1] == b[1]


class DetrBoxDetector:
    def __init__(self, session: ort.InferenceSession, config: DetectorConfig):
        self.session = session
        self.cfg = config
        image = session.get_inputs()[0]
        self.input_name = image.name
        h, w = image.shape[2:]
        if not (isinstance(h, int) and isinstance(w, int)):
            raise ValueError("Box-query detector needs a fixed input size")
        self.input_hw = (h, w)
        outs = session.get_outputs()
        out = [o.name for o in outs]
        self.box_out, self.logit_out = out if _box_output_first(outs) else out[::-1]
        self.mean, self.std = _normalisation(session)
        self.origins = tile_origins(
            field_band_rect(config.polygon, config.src_w, config.src_h)
        )
        self.far_origins = far_band_tile_origins(
            config.polygon, config.src_w, config.src_h
        )
        logger.info(
            "detect: family=box-query input=%dx%d tiles=%d far_tiles=%d floor=%.2f top_k=%d",
            w,
            h,
            len(self.origins),
            len(self.far_origins),
            SCORE_FLOOR,
            TOP_K,
        )

    def _blob(self, bgr_tile: np.ndarray) -> np.ndarray:
        h, w = self.input_hw
        rgb = cv2.cvtColor(bgr_tile, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        x = (x.astype(np.float32) / 255.0 - self.mean) / self.std
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def reads_pixels(self, index: int) -> bool:
        """Each sampled frame is detected on its own; no history is kept."""
        return self.cfg.sampled(index)

    def detect(
        self,
        frame: DetectorFrame,
        *,
        origins: list[tuple[int, int]] | None = None,
    ) -> list[CandidateRow]:
        if not self.cfg.sampled(frame.index):
            return []
        if frame.bgr is None:
            raise RuntimeError(f"detect: frame {frame.index} needs its pixels")
        bgr = frame.bgr
        use_origins = self.origins if origins is None else origins
        rows: list[CandidateRow] = []
        for x, y in use_origins:
            tile = bgr[y : y + TILE, x : x + TILE]
            th, tw = tile.shape[:2]
            if th < TILE or tw < TILE:
                tile = cv2.copyMakeBorder(
                    tile, 0, TILE - th, 0, TILE - tw, cv2.BORDER_CONSTANT
                )
            out = self.session.run(
                [self.box_out, self.logit_out], {self.input_name: self._blob(tile)}
            )
            for cx, cy, s, d in decode(out[0], out[1], TILE, SCORE_FLOOR):
                if cx < tw and cy < th:
                    rows.append((x + cx, y + cy, s, d))
        return merge(rows, MERGE_RADIUS, TOP_K)

    def detect_active(
        self,
        frame: DetectorFrame,
        infield_player_xs: np.ndarray,
        *,
        full_sweep: bool = False,
        pad_px: float = 400.0,
    ) -> tuple[list[CandidateRow], int]:
        """Run B only on far-band active tiles (or full far band when ``full_sweep=True``).
        Returns ``(candidates, tiles_run)``."""
        use_origins = (
            self.far_origins
            if full_sweep
            else active_far_tiles(self.far_origins, infield_player_xs, pad_px=pad_px)
        )
        return self.detect(frame, origins=use_origins), len(use_origins)

    def close(self) -> None:
        """Tiles are processed synchronously; nothing to release."""
