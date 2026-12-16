"""Add far-side person observations on the detector's native frame clock."""

import numpy as np
import onnxruntime as ort

from video_grouper.inference.detr_detector import field_band_rect
from video_grouper.inference.phase_detector import persons

FAR_ABOVE = 300
EDGE = 4
NMS_IOU = 0.5
PERSON_TILE = 2560


def far_tiles(polygon, width, height, tile):
    """Top-left corners of a row of overlapping tiles across the far band."""
    x0, _, x1, _ = field_band_rect(polygon, width, height)
    y0 = max(0, int(np.asarray(polygon, float)[:, 1].min()) - FAR_ABOVE)
    step = tile - tile // 8
    xs = list(range(x0, max(x0 + 1, x1 - tile + 1), step)) or [x0]
    if xs[-1] + tile < x1:
        xs.append(max(x0, x1 - tile))
    return [(x, y0) for x in xs]


def tile_boxes(frame, session, origins, tile):
    """Return source-pixel boxes, ignoring people cut by an inner tile edge."""
    h, w = frame.shape[:2]
    out = []
    for x, y in origins:
        crop = frame[y : y + tile, x : x + tile]
        ch, cw = crop.shape[:2]
        for x1, y1, x2, y2, conf in persons(crop, session, scores=True):
            inner = (
                (x1 < EDGE and x > 0)
                or (y1 < EDGE and y > 0)
                or (x2 > cw - EDGE and x + cw < w)
                or (y2 > ch - EDGE and y + ch < h)
            )
            if not inner:
                out.append((x1 + x, y1 + y, x2 + x, y2 + y, conf))
    return out


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge_person_tiles(stored, tiles):
    """Keep whole-frame boxes first, then add confident non-overlapping tile boxes."""
    kept = [list(map(float, box[:4])) for box in stored]
    for box in sorted(tiles, key=lambda box: -box[4]):
        if all(iou(box, other) < NMS_IOU for other in kept):
            kept.append([float(value) for value in box[:4]])
    return kept


class TiledPersonDetector:
    def __init__(
        self,
        session: ort.InferenceSession,
        polygon: np.ndarray,
        width: int,
        height: int,
    ):
        self.session = session
        self.origins = far_tiles(polygon, width, height, PERSON_TILE)
        self.size = (height, width)

    def detect(self, frame: np.ndarray) -> list[list[float]]:
        if frame.shape[:2] != self.size:
            raise ValueError("Person detector frame geometry changed")
        return merge_person_tiles(
            persons(frame, self.session),
            tile_boxes(frame, self.session, self.origins, PERSON_TILE),
        )
