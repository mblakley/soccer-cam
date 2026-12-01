"""Frame-by-frame ball detection for the heatmap and YOLO box ONNX exports.

Both adapters return candidates/2 rows in source pixels. The video pipeline
owns decoding and artifact serialization. Each adapter owns its inference
geometry and any state that must survive between consecutive frames.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import onnxruntime as ort

from video_grouper.inference.detector_registry import (
    BUILTIN_FAMILIES,
    detector_families,
    register_builtin_detector,
)
from video_grouper.inference.iso_warp import (
    BandStabilizer,
    CropIsoWarp,
    band_mask,
    dewarp_mask_gray,
    expand_polygon,
    far_margin_polygon,
    native_iso_warp,
)
from video_grouper.inference.yolo_detector import YoloBoxDetector

logger = logging.getLogger(__name__)

# Champion inference geometry (matches the training dumps that validated the stack).
TOP_K = 24
SCORE_FLOOR = 0.1
PEAK_MIN_DISTANCE = 3
TILE_W = 2560
TILE_OVERLAP = 256
FAR_MARGIN_PX = 400.0
# Extra tolerance around ALL boundaries (end lines behind goals + dome above the
# far line) so out-of-play exits stay detectable and the OOB/aerial physics can
# engage. 0 = legacy (far-touchline margin only). See expand_polygon.
BOUNDARY_MARGIN_PX = 0.0


def create_session(model_path: Path, use_gpu: bool = True) -> ort.InferenceSession:
    """Create an ONNX inference session.

    Provider order when ``use_gpu`` is True: CUDA (onnxruntime-gpu wheel), then
    DirectML (onnxruntime-directml wheel — the norm on customer Windows installs,
    where the GPU is whatever the machine has), then CPU. Only providers the
    installed wheel actually offers are requested.
    """
    available = set(ort.get_available_providers())
    providers: list[str] = []
    if use_gpu:
        for p in ("CUDAExecutionProvider", "DmlExecutionProvider"):
            if p in available:
                providers.append(p)
    providers.append("CPUExecutionProvider")

    sess = ort.InferenceSession(str(model_path), providers=providers)
    logger.info("ONNX session using: %s", sess.get_providers())
    return sess


def extract_peaks(
    heatmap: np.ndarray,
    top_k: int = TOP_K,
    threshold: float = SCORE_FLOOR,
    min_distance: int = PEAK_MIN_DISTANCE,
) -> list[tuple[float, float, float]]:
    """Extract up to ``top_k`` local-maxima peaks from a 2-D heatmap.

    Returns ``(x, y, score)`` rows in heatmap pixel coords, score-descending.
    ``min_distance`` is the NMS radius — peaks closer than this are suppressed
    via a ``(2*min_distance+1)`` dilation; only true local maxima survive.
    """
    import cv2  # noqa: PLC0415

    hm = np.asarray(heatmap, dtype=np.float32)
    if hm.ndim != 2:
        raise ValueError(f"heatmap must be 2-D, got shape {hm.shape}")
    ksize = 2 * int(min_distance) + 1
    dilated = cv2.dilate(hm, np.ones((ksize, ksize), np.uint8))
    mask = (hm >= dilated) & (hm >= threshold)
    ys, xs = np.where(mask)
    if ys.size == 0:
        return []
    scores = hm[ys, xs]
    order = np.argsort(scores)[::-1][:top_k]
    return [(float(xs[i]), float(ys[i]), float(scores[i])) for i in order]


def blob_diameter(gray: np.ndarray, hx: int, hy: int, win: int = 61) -> float:
    """Observed apparent diameter (px) of the contrast blob at ``(hx, hy)``.

    A real ball is a compact bright/dark blob; a player or line intersection is
    much bigger. Threshold the local window at the midpoint between the peak
    value and the local median (handles bright-on-grass AND dark-on-line), take
    the connected component holding the peak, return its equivalent-circle
    diameter. Feeds ``Candidate.size_px`` so the tracker's size-continuity term
    and the selector's size features can engage (EXP-DIST-47 Phase 4: a coach's
    head at ~210 px outranking an 8 px ball is exactly what size context kills).
    Moved here from ``training/cli/eval_detector.py`` — product home, so the
    runtime, eval CLIs, and dumps all measure size identically.
    """
    import cv2  # noqa: PLC0415

    h, w = gray.shape
    x0, y0 = max(0, hx - win), max(0, hy - win)
    x1, y1 = min(w, hx + win + 1), min(h, hy + win + 1)
    patch = gray[y0:y1, x0:x1].astype(np.float32)
    if patch.size == 0:
        return 0.0
    cy, cx = hy - y0, hx - x0
    c = float(patch[cy, cx])
    med = float(np.median(patch))
    thr = (c + med) / 2.0
    mask = (patch >= thr if c >= med else patch <= thr).astype(np.uint8)
    _n, lbl = cv2.connectedComponents(mask)
    lab = int(lbl[cy, cx])
    if lab == 0:
        return 0.0
    area = int((lbl == lab).sum())
    return 2.0 * (area / np.pi) ** 0.5


def _pad8(a: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Pad a ``(C, H, W)`` stack so H, W are multiples of 8 (the net's 3 downsamples)."""
    _, h, w = a.shape
    ph, pw = (-h) % 8, (-w) % 8
    if ph or pw:
        a = np.pad(a, ((0, 0), (0, ph), (0, pw)))
    return a, h, w


def model_input_channels(sess: ort.InferenceSession) -> int:
    """Input-plane count of the exported detector (3 = gray3/diff*, 4 = gray3geo).

    The channel dim is static in the export (only H/W are dynamic), so this is
    how the runtime detects that a model wants the external GEOMETRY plane.
    """
    ch = sess.get_inputs()[0].shape[1]
    return int(ch) if isinstance(ch, int) else 3


def band_geo_map_u8(polygon: np.ndarray, warp: CropIsoWarp) -> np.ndarray:
    """``(bh, bw)`` uint8 GEOMETRY map: expected ball diameter per band pixel.

    THE single source of the gray3geo quantization — the training store
    (``build_heatmap_crops(geo_channel=True)``) stacks this uint8 map as crop
    channel 3, and the runtime divides it by 255 (``band_geo_plane``), so
    training and inference see the same values to the bit.

    Band ``(bx, by)`` -> source ``(bx/scale, by/scale + y_top)`` ->
    ``expected_ball_diameter_px`` (source px) -> band px (``* scale``) ->
    ``clip(round(px * 8), 0, 255)`` (1/8 px quantization, covers 0-31.9 band
    px). Computed on an 8 px grid + resized (the field is smooth). ``polygon``
    is the RAW 10-point field outline — not the margin-expanded band polygon.

    Raises ``ValueError`` when the polygon fails the metric-geometry gate: a
    gray3geo model with a neutral/backwards geometry plane is worse than no
    model, so this must fail loudly.
    """
    import cv2  # noqa: PLC0415

    from video_grouper.inference.world_geometry import (  # noqa: PLC0415
        build_field_geometry,
    )

    geom = build_field_geometry(np.asarray(polygon, dtype=np.float64))
    if not geom.valid:
        raise ValueError(
            "gray3geo detector requires valid metric field geometry, but the "
            "polygon failed the ordering/homography gate"
        )
    bh, bw = warp.shape
    gy, gx = np.mgrid[0 : bh + 8 : 8, 0 : bw + 8 : 8]
    src = np.column_stack(
        [gx.ravel() / warp.scale, gy.ravel() / warp.scale_y + warp.y_top]
    )
    d_band = (geom.expected_ball_diameter_px(src) * warp.diameter_scale).reshape(
        gy.shape
    )
    q = np.clip(
        np.round(cv2.resize(d_band, (bw, bh), interpolation=cv2.INTER_LINEAR) * 8.0),
        0,
        255,
    )
    return q.astype(np.uint8)


def band_geo_plane(polygon: np.ndarray, warp: CropIsoWarp) -> np.ndarray:
    """``(bh, bw)`` float32 geometry plane in [0, 1] for the gray3geo input stack
    (``band_geo_map_u8 / 255`` — matches the store's uint8-then-/255 load path)."""
    return (band_geo_map_u8(polygon, warp).astype(np.float32)) / 255.0


def infer_band(
    sess: ort.InferenceSession,
    stack: np.ndarray,
    tile_w: int = TILE_W,
    overlap: int = TILE_OVERLAP,
) -> np.ndarray:
    """Run the fully-conv detector over a wide field band in horizontal tiles;
    stitch the sigmoid heatmaps by max in the overlaps. ``stack`` is
    ``(C, bh, bw)`` float32 in [0, 1] — C=3 gray frames, plus the geometry
    plane (``band_geo_plane``) as channel 3 for a gray3geo model. Returns
    ``(bh, bw)``.

    Mirrors ``training/cli/eval_detector.py::infer_band`` (torch) — the export
    bakes the sigmoid into the graph, so the session output IS the heatmap.
    """
    input_name = sess.get_inputs()[0].name
    _, bh, bw = stack.shape
    hm = np.zeros((bh, bw), np.float32)
    x0 = 0
    while x0 < bw:
        x1 = min(x0 + tile_w, bw)
        tile = stack[:, :, x0:x1]
        padded, th, tw = _pad8(tile)
        out = sess.run(None, {input_name: padded[None]})[0][0, 0, :th, :tw]
        hm[:, x0:x1] = np.maximum(hm[:, x0:x1], out)
        if x1 >= bw:
            break
        x0 = x1 - overlap
    return hm


type BoxFormat = Literal["xyxy_conf_cls", "cxcywh_aux_conf"]
type CandidateRow = tuple[float, float, float, float | None]


@dataclass(frozen=True)
class DetectorFrame:
    """One source-resolution uint8 BGR image and its presentation time in seconds."""

    bgr: np.ndarray
    index: int
    timestamp: float


@dataclass(frozen=True)
class DetectorConfig:
    polygon: np.ndarray
    src_w: int
    src_h: int
    stride: int = 1
    top_k: int = TOP_K
    threshold: float = SCORE_FLOOR
    min_distance: int = PEAK_MIN_DISTANCE
    tile_w: int = TILE_W
    overlap: int = TILE_OVERLAP
    far_margin: float = FAR_MARGIN_PX
    boundary_margin: float = BOUNDARY_MARGIN_PX
    target_width: int | None = None
    stabilize: bool = False
    box_format: BoxFormat | None = None
    ball_class: int | None = None
    detector_family: str | None = None
    detector_options: Mapping[str, object] = field(default_factory=dict)

    def sampled(self, index: int) -> bool:
        return index % self.stride == 0


class BallDetector(Protocol):
    def detect(self, frame: DetectorFrame) -> list[CandidateRow]:
        """Feed every frame in order. Unsampled frames update history and return []."""
        ...

    def close(self) -> None:
        """Finish this recording. All sampled results have already been returned."""
        ...


class HeatmapDetector:
    """Start new history on a seek, reversed time, or over one second between frames.

    Shorter timestamp gaps with consecutive indices retain normal VFR history.
    The threshold applies to every decoded frame, independent of inference stride.
    """

    MAX_FRAME_GAP_SECONDS = 1.0

    def __init__(self, session: ort.InferenceSession, config: DetectorConfig):
        self.session = session
        self.cfg = config
        if len(config.polygon) < 10:
            raise ValueError("Heatmap detector requires the 10-point field polygon")
        if not 0 <= config.overlap < config.tile_w:
            raise ValueError("Heatmap tile overlap must be in [0, tile_w)")
        mask_poly = expand_polygon(
            far_margin_polygon(config.polygon, config.far_margin),
            config.boundary_margin,
        )
        self.warp = native_iso_warp(
            mask_poly, config.src_w, config.src_h, config.target_width
        )
        self.mask = band_mask(self.warp, mask_poly)
        self.geo_plane = (
            band_geo_plane(config.polygon, self.warp)
            if model_input_channels(session) == 4
            else None
        )
        self.stabilizer = BandStabilizer() if config.stabilize else None
        self.grays: list[np.ndarray] = []
        self.previous_index: int | None = None
        self.previous_time = 0.0

    def detect(self, frame: DetectorFrame) -> list[CandidateRow]:
        if self.previous_index is not None and (
            frame.index != self.previous_index + 1
            or not 0
            <= frame.timestamp - self.previous_time
            <= self.MAX_FRAME_GAP_SECONDS
        ):
            self.grays.clear()
            if self.stabilizer is not None:
                self.stabilizer.reset()
        self.previous_index = frame.index
        self.previous_time = frame.timestamp
        self.grays.append(
            dewarp_mask_gray(frame.bgr, self.warp, self.mask, self.stabilizer)
        )
        if len(self.grays) > 3:
            self.grays.pop(0)
        if not self.cfg.sampled(frame.index):
            return []

        seq = [self.grays[0]] * (3 - len(self.grays)) + self.grays
        stack = np.stack(seq, 0).astype(np.float32) / 255.0
        if self.geo_plane is not None:
            stack = np.concatenate([stack, self.geo_plane[None]], axis=0)
        hm = infer_band(self.session, stack, self.cfg.tile_w, self.cfg.overlap)
        peaks = extract_peaks(
            hm, self.cfg.top_k, self.cfg.threshold, self.cfg.min_distance
        )
        # Undo the wind alignment and band transform, including the scale of the blob.
        sdx, sdy = self.stabilizer.last if self.stabilizer is not None else (0.0, 0.0)
        return [
            (
                round((hx + sdx) / self.warp.scale, 1),
                round((hy + sdy) / self.warp.scale_y + self.warp.y_top, 1),
                round(sc, 4),
                round(
                    blob_diameter(self.grays[-1], int(hx), int(hy))
                    / max(self.warp.diameter_scale, 1e-6),
                    1,
                ),
            )
            for hx, hy, sc in peaks
        ]

    def close(self) -> None:
        self.grays.clear()
        self.stabilizer = None


def _frame_shape(arg: ort.NodeArg, *, batched: bool) -> tuple:
    """Shape of one frame's float tensor, or () if it cannot run one frame."""
    shape = tuple(arg.shape or ())
    if arg.type != "tensor(float)":
        return ()
    if not batched:
        return shape
    if shape and (shape[0] == 1 or not isinstance(shape[0], int)):
        return shape[1:]
    return ()


def _matches_heatmap(session: ort.InferenceSession) -> bool:
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        return False
    image = _frame_shape(inputs[0], batched=True)
    output = outputs[0]
    result = _frame_shape(output, batched=True)
    match image, result:
        case (3 | 4, h, w), (1 | 2, oh, ow) if all(
            not isinstance(d, int) for d in (h, w, oh, ow)
        ):
            # The two-plane export names the ball/person output "heatmap";
            # infer_band reads its ball plane at channel 0.
            return result[0] == 1 or output.name == "heatmap"
    return False


def _matches_yolo(session: ort.InferenceSession) -> bool:
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        return False
    image = _frame_shape(inputs[0], batched=True)
    output = outputs[0]
    # Some box exports omit the batch dimension on the row matrix.
    result = _frame_shape(output, batched=len(output.shape or ()) != 2)
    match image, result:
        case (3, _, _), (_, 6):
            return True
    return False


def _create_heatmap(
    session: ort.InferenceSession, config: DetectorConfig
) -> HeatmapDetector:
    logger.info("detect: family=heatmap format=heatmap ball_channel=0")
    return HeatmapDetector(session, config)


register_builtin_detector("heatmap", _create_heatmap, _matches_heatmap)
register_builtin_detector("yolo", YoloBoxDetector, _matches_yolo)


def _signature_description(session: ort.InferenceSession) -> str:
    inputs = [(value.type, value.shape) for value in session.get_inputs()]
    outputs = [(value.type, value.shape) for value in session.get_outputs()]
    return f"Got inputs {inputs} and outputs {outputs}"


def create_detector(
    session: ort.InferenceSession, config: DetectorConfig
) -> BallDetector:
    """Use the configured family or auto-detect a built-in from the ONNX signature."""
    if config.stride < 1:
        raise ValueError("Detector stride must be positive")
    families = detector_families()
    family = config.detector_family or "auto"
    if config.detector_options and (family == "auto" or family in BUILTIN_FAMILIES):
        raise ValueError("detector_options require an explicit plugin detector_family")
    if family != "auto":
        registration = families.get(family)
        if registration is None:
            available = ", ".join(sorted(families))
            raise ValueError(
                f"Unknown ball detector family {family!r}. Available: {available}. "
                "Check detector_family and whether its plugin is installed and enabled."
            )
        match_signature = registration.signature_match
        if match_signature is not None and not match_signature(session):
            raise ValueError(
                f"Ball detector family {family!r} is incompatible with this ONNX model. "
                f"{_signature_description(session)}"
            )
        if family not in BUILTIN_FAMILIES:
            logger.info("detect: family=%s", family)
        return registration.factory(session, config)

    for family in BUILTIN_FAMILIES:
        registration = families[family]
        if registration.signature_match is not None and registration.signature_match(
            session
        ):
            return registration.factory(session, config)
    raise ValueError(
        "Unsupported ball detector: expected a heatmap (3/4 planes, dynamic H/W, "
        "1 ball plane or a ball/person heatmap) or YOLO boxes (RGB, [N,6] or [1,N,6]). "
        f"{_signature_description(session)}"
    )


def detect_video_candidates(
    video_path: Path,
    sess: ort.InferenceSession,
    polygon: np.ndarray,
    *,
    stride: int = 8,
    top_k: int = TOP_K,
    threshold: float = SCORE_FLOOR,
    min_distance: int = PEAK_MIN_DISTANCE,
    tile_w: int = TILE_W,
    overlap: int = TILE_OVERLAP,
    far_margin: float = FAR_MARGIN_PX,
    boundary_margin: float = BOUNDARY_MARGIN_PX,
    target_width: int | None = None,
    stabilize: bool = False,
    box_format: BoxFormat | None = None,
    ball_class: int | None = None,
    detector_family: str | None = None,
    detector_options: Mapping[str, object] | None = None,
) -> tuple[dict[int, list[CandidateRow]], dict]:
    """Decode one source frame at a time and collect rows at sampled indices."""
    import av  # noqa: PLC0415

    t0 = time.monotonic()
    cands: dict[int, list[CandidateRow]] = {}
    n_frames = 0
    with av.open(str(video_path)) as container:
        vs = container.streams.video[0]
        src_w = vs.codec_context.width
        src_h = vs.codec_context.height
        fps = float(vs.average_rate) if vs.average_rate else 20.0
        config = DetectorConfig(
            polygon,
            src_w,
            src_h,
            stride=stride,
            top_k=top_k,
            threshold=threshold,
            min_distance=min_distance,
            tile_w=tile_w,
            overlap=overlap,
            far_margin=far_margin,
            boundary_margin=boundary_margin,
            target_width=target_width,
            stabilize=stabilize,
            box_format=box_format,
            ball_class=ball_class,
            detector_family=detector_family,
            detector_options=detector_options or {},
        )
        detector = create_detector(sess, config)
        try:
            for idx, frame in enumerate(container.decode(video=0)):
                timestamp = frame.time if frame.time is not None else idx / fps
                rows = detector.detect(
                    DetectorFrame(frame.to_ndarray(format="bgr24"), idx, timestamp)
                )
                n_frames = idx + 1
                if config.sampled(idx):
                    cands[idx] = rows
                    if len(cands) % 100 == 0:
                        elapsed = time.monotonic() - t0
                        logger.info(
                            "detect: %d frames sampled (%.1f inferred/s)",
                            len(cands),
                            len(cands) / elapsed,
                        )
        finally:
            detector.close()

    logger.info(
        "detect DONE: %d/%d frames sampled in %.0fs",
        len(cands),
        n_frames,
        time.monotonic() - t0,
    )
    return cands, {"src_w": src_w, "src_h": src_h, "fps": fps, "n_frames": n_frames}
