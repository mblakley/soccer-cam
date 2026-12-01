"""Post-NMS YOLO tile inference for panoramic ball detection."""

from __future__ import annotations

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


def _origins(length: int, tile: int) -> list[int]:
    """Use the training overlap (64 px per 640) and anchor the last tile to the edge."""
    last = max(0, length - tile)
    return [*range(0, last, max(1, tile * 9 // 10)), last]


class YoloBoxDetector:
    def __init__(self, session: ort.InferenceSession, config: DetectorConfig):
        self.session = session
        self.cfg = config
        image = session.get_inputs()[0]
        self.input_name = image.name
        height, width = image.shape[2:]
        self.tile_h = height if isinstance(height, int) else 640
        self.tile_w = width if isinstance(width, int) else 640
        self.polygon = np.asarray(config.polygon, np.float32)

    def detect(self, frame: DetectorFrame) -> list[CandidateRow]:
        if not self.cfg.sampled(frame.index):
            return []
        bgr = frame.bgr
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
                for x1, y1, x2, y2, score, _class in rows[
                    rows[:, 4] > self.cfg.threshold
                ].tolist():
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
