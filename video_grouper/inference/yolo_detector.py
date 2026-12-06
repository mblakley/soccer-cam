"""Six-column YOLO tile inference for panoramic ball detection."""

from __future__ import annotations

import ast
import json
import logging
from typing import TYPE_CHECKING

import cv2
import numpy as np

from video_grouper.inference.field_detector import is_on_field

if TYPE_CHECKING:
    import onnxruntime as ort

    from video_grouper.inference.ball_detector import (
        CandidateRow,
        DetectorConfig,
        DetectorFrame,
    )


logger = logging.getLogger(__name__)


def _metadata_dict(raw: str | None) -> dict:
    """ORT exposes metadata as strings. Exporters use JSON or Python dict literals."""
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except ValueError:
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return {}
    return value if isinstance(value, dict) else {}


def _box_settings(
    session: ort.InferenceSession, config: DetectorConfig
) -> tuple[str, int]:
    meta = session.get_modelmeta().custom_metadata_map or {}
    args = _metadata_dict(meta.get("args"))
    fmt = config.box_format or meta.get("box_format")
    if fmt is None and meta.get("task") == "detect":
        # Ultralytics NMS and end-to-end detection heads both emit xyxy/conf/class.
        flags = [d.get(k) for d in (meta, args) for k in ("nms", "end2end")]
        if any(str(flag).lower() == "true" for flag in flags):
            fmt = "xyxy_conf_cls"
    if fmt not in ("xyxy_conf_cls", "cxcywh_aux_conf"):
        raise ValueError(
            "Ambiguous six-column box output. Set box_format to xyxy_conf_cls "
            "or cxcywh_aux_conf in the ball_detect step."
        )

    names = _metadata_dict(meta.get("names"))
    class_names = {int(k): str(v).strip().casefold() for k, v in names.items()}
    ball_class = config.ball_class
    if ball_class is None:
        if len(class_names) == 1:
            ball_class = next(iter(class_names))
        elif fmt == "cxcywh_aux_conf" and not class_names:
            ball_class = 0
        else:
            matches = [
                k for k, v in class_names.items() if v in ("ball", "sports ball")
            ]
            if len(matches) != 1:
                raise ValueError(
                    "Set ball_class to the ball's numeric class ID in the ball_detect step."
                )
            ball_class = matches[0]
    if ball_class < 0 or (class_names and ball_class not in class_names):
        raise ValueError(f"Invalid ball_class {ball_class} for this model")
    if fmt == "cxcywh_aux_conf" and (ball_class != 0 or len(class_names) > 1):
        raise ValueError(
            "cxcywh_aux_conf represents one class and requires ball_class 0"
        )
    return fmt, ball_class


def _origins(length: int, tile: int) -> list[int]:
    """Use the training overlap (64 px per 640) and anchor the last tile to the edge."""
    last = max(0, length - tile)
    return [*range(0, last, max(1, tile * 9 // 10)), last]


class YoloBoxDetector:
    def __init__(self, session: ort.InferenceSession, config: DetectorConfig):
        self.session = session
        self.cfg = config
        self.box_format, self.ball_class = _box_settings(session, config)
        logger.info(
            "detect: family=YOLO format=%s ball_class=%d",
            self.box_format,
            self.ball_class,
        )
        image = session.get_inputs()[0]
        self.input_name = image.name
        height, width = image.shape[2:]
        self.tile_h = height if isinstance(height, int) else 640
        self.tile_w = width if isinstance(width, int) else 640
        self.polygon = np.asarray(config.polygon, np.float32)

    def reads_pixels(self, index: int) -> bool:
        """Each sampled frame is detected on its own; no history is kept."""
        return self.cfg.sampled(index)

    def detect(self, frame: DetectorFrame) -> list[CandidateRow]:
        if not self.cfg.sampled(frame.index):
            return []
        bgr = frame.bgr
        if bgr is None:
            raise RuntimeError(f"detect: sampled frame {frame.index} has no pixels")
        src_h, src_w = bgr.shape[:2]
        if src_w > 4096 or src_h > 1800:
            # Match the panorama on which the original 640 px tiles were trained.
            bgr = cv2.resize(bgr, (4096, 1800), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        sx, sy = src_w / w, src_h / h
        boxes: list[list[float]] = []
        scores: list[float] = []
        candidates: list[CandidateRow] = []
        for y in _origins(h, self.tile_h):
            for x in _origins(w, self.tile_w):
                tile = rgb[y : y + self.tile_h, x : x + self.tile_w]
                th, tw = tile.shape[:2]
                if th < self.tile_h or tw < self.tile_w:
                    tile = cv2.copyMakeBorder(
                        tile,
                        0,
                        self.tile_h - th,
                        0,
                        self.tile_w - tw,
                        cv2.BORDER_CONSTANT,
                    )
                blob = (tile.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
                rows = self.session.run(None, {self.input_name: blob})[0].reshape(-1, 6)
                if self.box_format == "xyxy_conf_cls":
                    keep = (rows[:, 5] == self.ball_class) & (
                        rows[:, 4] > self.cfg.threshold
                    )
                    decoded = rows[keep, :5]
                else:
                    # Single-class centre/size rows from the label pipeline use
                    # column 5 as confidence and leave column 4 unused.
                    raw = rows[rows[:, 5] > self.cfg.threshold]
                    half_size = raw[:, 2:4] / 2
                    decoded = np.column_stack(
                        (raw[:, :2] - half_size, raw[:, :2] + half_size, raw[:, 5])
                    )
                for x1, y1, x2, y2, score in decoded.tolist():
                    tx, ty = (x1 + x2) / 2, (y1 + y2) / 2
                    if not (0 <= tx < tw and 0 <= ty < th and x2 > x1 and y2 > y1):
                        continue
                    cx, cy = (tx + x) * sx, (ty + y) * sy
                    # Historical tolerance includes centres up to 50 source pixels outside.
                    if not is_on_field(cx, cy, self.polygon):
                        continue
                    bw, bh = (x2 - x1) * sx, (y2 - y1) * sy
                    # OpenCV takes (left, top, width, height) in a common coordinate system.
                    boxes.append([(x1 + x) * sx, (y1 + y) * sy, bw, bh])
                    scores.append(score)
                    candidates.append((cx, cy, score, (bw + bh) / 2))

        if not boxes:
            return []
        keep = cv2.dnn.NMSBoxes(boxes, scores, self.cfg.threshold, 0.5)
        return [candidates[i] for i in np.asarray(keep).flatten()[: self.cfg.top_k]]

    def close(self) -> None:
        """All boxes are emitted synchronously and tile buffers are local to detect."""
