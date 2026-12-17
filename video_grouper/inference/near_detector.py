"""Near ball detection for native Homegrown frames.

The ONNX export carries the original YOLOX weights and decodes its rows in the
graph. Geometry and candidate collection share the calibrated experiment rules.
"""

import re
from dataclasses import dataclass
from math import ceil, floor, sqrt

import numpy as np
import onnxruntime as ort

NEAR_MODEL_CONTRACT = "near-yolox/1"


BAND_ROWS = (832, 2048)
CANVAS = (3840, 608)
NATIVE = (7680, 2160)
FLOOR = 0.05
TOP = 60
KEEP = 12
MODEL_STRIDE = 32
FIELD_MARGIN = 0.15
ROUTING_DIAMETER_PX = 7.0  # 14 source px at the checkpoint's original half scale


@dataclass(frozen=True)
class NearCanvas:
    """Aspect-preserving crop, resize and right/bottom padding for one fixed view."""

    source_size: tuple[int, int]
    band_rows: tuple[int, int]
    content_size: tuple[int, int]

    def __post_init__(self) -> None:
        width, height = self.source_size
        top, bottom = self.band_rows
        resized_w, resized_h = self.content_size
        if not (
            0 <= top < bottom <= height
            and 0 < resized_w <= width
            and 0 < resized_h <= bottom - top
        ):
            raise ValueError("Invalid near detector canvas")
        if (
            resized_w > CANVAS[0]
            or abs(resized_h - (bottom - top) * resized_w / width) > 1
        ):
            raise ValueError("Near detector canvas must preserve source aspect ratio")

    @property
    def size(self) -> tuple[int, int]:
        w, h = self.content_size
        return (
            (w + MODEL_STRIDE - 1) // MODEL_STRIDE * MODEL_STRIDE,
            (h + MODEL_STRIDE - 1) // MODEL_STRIDE * MODEL_STRIDE,
        )

    @property
    def scale(self) -> tuple[float, float]:
        top, bottom = self.band_rows
        return self.content_size[0] / self.source_size[0], self.content_size[1] / (
            bottom - top
        )

    @property
    def routing_diameter(self) -> float:
        """Preferred Near ball diameter, converted from model input to source pixels."""
        sx, sy = self.scale
        return ROUTING_DIAMETER_PX / sqrt(sx * sy)

    @classmethod
    def for_game(cls, source_size: tuple[int, int], field_polygon) -> "NearCanvas":
        """Use the game record's field outline in display-oriented source pixels."""
        width, height = source_size
        top, bottom = 0, height
        polygon = np.asarray(field_polygon, dtype=float)
        if (
            polygon.shape == (10, 2)
            and np.all(np.isfinite(polygon))
            and np.all((polygon >= 0) & (polygon <= source_size))
            and np.ptp(polygon[:, 1]) > 0
        ):
            lo, hi = np.min(polygon[:, 1]), np.max(polygon[:, 1])
            margin = FIELD_MARGIN * (hi - lo)
            top = max(0, floor(lo - margin))
            bottom = min(height, ceil(hi + margin))
        resized_w = min(width, CANVAS[0])
        resized_h = max(1, round((bottom - top) * resized_w / width))
        return cls(source_size, (top, bottom), (resized_w, resized_h))

    @classmethod
    def from_artifact(
        cls, artifact: dict, source_size: tuple[int, int]
    ) -> "NearCanvas | None":
        canvas = artifact.get("canvas", {})
        if canvas.get("mode", "legacy") == "legacy":
            if "source_size" in canvas and (
                tuple(canvas["source_size"]) != source_size or source_size != NATIVE
            ):
                raise ValueError(
                    "Near detection canvas does not match the observation source"
                )
            return None
        if canvas["mode"] != "field_v1" or tuple(canvas["source_size"]) != source_size:
            raise ValueError(
                "Near detection canvas does not match the observation source"
            )
        return cls(
            source_size, tuple(canvas["band_rows"]), tuple(canvas["content_size"])
        )


LEGACY_CANVAS = NearCanvas(NATIVE, BAND_ROWS, CANVAS)


def band_canvas(image: np.ndarray, canvas: NearCanvas = LEGACY_CANVAS) -> np.ndarray:
    import cv2  # noqa: PLC0415

    if image.shape[:2] != canvas.source_size[::-1]:
        raise ValueError(f"Unexpected frame size {image.shape}")
    top, bottom = canvas.band_rows
    cropped = image[top:bottom]
    if cropped.shape[:2] != canvas.content_size[::-1]:
        cropped = cv2.resize(cropped, canvas.content_size, interpolation=cv2.INTER_AREA)
    w, h = canvas.size
    if (w, h) == canvas.content_size:
        return cropped
    return cv2.copyMakeBorder(
        cropped,
        0,
        h - cropped.shape[0],
        0,
        w - cropped.shape[1],
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )


def collect(raw: np.ndarray, canvas: NearCanvas = LEGACY_CANVAS) -> list[list[float]]:
    """Decoded YOLOX rows ``(cx, cy, w, h, obj, cls)`` on the canvas -> source-px rows."""
    if raw.ndim != 2 or raw.shape[1] != 6 or not np.isfinite(raw).all():
        raise ValueError("Nonfinite or malformed prediction")
    scores = raw[:, 4] * raw[:, 5]
    if canvas is LEGACY_CANVAS:
        # Preserve the original collector's edge behaviour for archived runs.
        native = np.c_[raw[:, 0] / 0.5, raw[:, 1] / 0.5 + BAND_ROWS[0]]
        inside = np.all((native >= 0) & (native < NATIVE), axis=1)
    else:
        xy = raw[:, :2]
        inside = np.all((xy >= 0) & (xy < canvas.content_size), axis=1)
        native = xy / canvas.scale + [0, canvas.band_rows[0]]
    passing = np.flatnonzero(scores >= FLOOR)
    best = passing[np.argsort(-scores[passing], kind="stable")][:TOP]
    kept = best[inside[best]][:KEEP]
    return [[float(native[i, 0]), float(native[i, 1]), float(scores[i])] for i in kept]


class NearBallDetector:
    """Run the pinned Near export on the selected native-frame canvas."""

    def __init__(
        self,
        session: ort.InferenceSession,
        source_size: tuple[int, int],
        polygon: np.ndarray,
        *,
        legacy_reference: bool = False,
    ):
        meta = session.get_modelmeta().custom_metadata_map or {}
        if meta.get("soccer_cam_near_contract") != NEAR_MODEL_CONTRACT:
            raise ValueError("Expected a SoccerCam Near YOLOX export")
        self.checkpoint_sha256 = meta.get("source_checkpoint_sha256", "")
        if re.fullmatch(r"[a-f0-9]{64}", self.checkpoint_sha256) is None:
            raise ValueError(
                "Near detector export is missing the original checkpoint SHA-256"
            )
        self.canvas = (
            LEGACY_CANVAS
            if legacy_reference and source_size == NATIVE
            else NearCanvas.for_game(source_size, polygon)
        )
        self.session = session
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError(
                "Near detector requires one input and one decoded row output"
            )
        shape = inputs[0].shape
        expected = (1, 3, self.canvas.size[1], self.canvas.size[0])
        if (
            len(shape) != 4
            or any(
                isinstance(dim, int) and dim != want
                for dim, want in zip(shape, expected, strict=True)
            )
            or inputs[0].type != "tensor(float)"
        ):
            raise ValueError("Near detector input does not fit the selected canvas")
        output_shape = outputs[0].shape
        if len(output_shape) != 3 or (
            isinstance(output_shape[-1], int) and output_shape[-1] != 6
        ):
            raise ValueError(
                "Near detector output must contain six decoded values per row"
            )
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        if hasattr(session, "parity_decoder"):
            # A runtime that checks its results compares decoded candidates.
            canvas = self.canvas
            session.parity_decoder = lambda out: [
                (x, y, s, 0.0) for x, y, s in collect(out[0][0], canvas)
            ]

    def detect(self, frame: np.ndarray) -> list[list[float]]:
        image = band_canvas(frame, self.canvas)
        blob = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
        (rows,) = self.session.run([self.output_name], {self.input_name: blob})
        if rows.ndim != 3 or rows.shape[0] != 1:
            raise ValueError("Near detector returned an invalid batch")
        return collect(rows[0], self.canvas)
