"""Box-query (DETR-family) ball detector: one image input, a boxes output and a logits output.

The model sees the frame at native resolution: the field band (the field outline's bounding box,
with room above for airborne balls) is cut into square tiles, each resized to the model's input.
That is the geometry the box arms were trained and evaluated on (EXP-BALL chain 2); a downscaled
panorama would halve the ball's size. Overlapping tiles are merged by a greedy distance NMS.
"""

import json
import logging
from collections import deque
from collections.abc import Generator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from video_grouper.inference.ball_detector import (
    GPU_PROVIDERS,
    CandidateRow,
    DetectorConfig,
    DetectorFrame,
)
from video_grouper.inference.ort_cuda import create_ort_session
from video_grouper.inference.source_overlays import is_timestamp, timestamp_region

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
PREP_THREADS = 2
PREP_AHEAD = 4
CUDA_PROVIDER = "CUDAExecutionProvider"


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


def _cuda_graph_device(session: ort.InferenceSession) -> int | None:
    options = getattr(session, "get_provider_options", None)
    if options is None:
        return None
    providers = session.get_providers()
    if not providers or providers[0] != CUDA_PROVIDER:
        return None
    cuda = options().get(CUDA_PROVIDER, {})
    return (
        int(cuda.get("device_id", "0"))
        if cuda.get("enable_cuda_graph") == "1"
        else None
    )


def try_cuda_graph_session(
    model_path: Path | bytes,
    providers: list[str],
    options: ort.SessionOptions | None,
) -> ort.InferenceSession | None:
    """Open a graph session only for the fixed float inputs and outputs we bind."""
    requested: list[str | tuple[str, dict[str, str]]] = [
        (name, {"enable_cuda_graph": "1"}) if name == CUDA_PROVIDER else name
        for name in providers
    ]
    try:
        model = model_path if isinstance(model_path, bytes) else str(model_path)
        session = create_ort_session(
            ort, model, providers=requested, sess_options=options
        )
        if _cuda_graph_device(session) is not None and is_box_query_model(session):
            tensors = (*session.get_inputs(), *session.get_outputs())
            if all(
                tensor.type == "tensor(float)"
                and all(isinstance(d, int) and d > 0 for d in tensor.shape)
                for tensor in tensors
            ):
                return session
    except Exception as exc:  # noqa: BLE001 - retry with the ordinary provider options.
        logger.info("detect: CUDA graph session unavailable (%s)", exc)
    return None


class _CudaGraphTiles:
    """Reuse the same device buffers for every tile on one inference thread."""

    def __init__(self, session: ort.InferenceSession, blob: np.ndarray, device_id: int):
        self.input = ort.OrtValue.ortvalue_from_numpy(blob, "cuda", device_id)
        self.binding = session.io_binding()
        self.binding.bind_ortvalue_input(session.get_inputs()[0].name, self.input)
        self.outputs = {}
        for output in session.get_outputs():
            buffer = ort.OrtValue.ortvalue_from_shape_and_type(
                output.shape, np.float32, "cuda", device_id
            )
            self.binding.bind_ortvalue_output(output.name, buffer)
            self.outputs[output.name] = buffer

    def run(
        self, session: ort.InferenceSession, names: list[str], blob: np.ndarray
    ) -> list[np.ndarray]:
        self.input.update_inplace(blob)
        session.run_with_iobinding(self.binding)
        return [self.outputs[name].numpy() for name in names]


class DetrBoxDetector:
    def __init__(self, session: ort.InferenceSession, config: DetectorConfig):
        self.session = session
        self.cfg = config
        self.timestamp_region = timestamp_region(
            config.src_w, config.src_h, config.video_rotation
        )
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
        self._read_rect = (
            min(x for x, _ in self.origins),
            min(y for _, y in self.origins),
            max(x for x, _ in self.origins) + TILE,
            max(y for _, y in self.origins) + TILE,
        )
        self._pool: ThreadPoolExecutor | None = None
        self._graph_device = _cuda_graph_device(session)
        self._graph: _CudaGraphTiles | None = None
        self._ordinary_run: ort.RunOptions | None = None
        logger.info(
            "detect: family=box-query input=%dx%d tiles=%d floor=%.2f top_k=%d",
            w,
            h,
            len(self.origins),
            SCORE_FLOOR,
            TOP_K,
        )

    def _blob(self, rgb_tile: np.ndarray) -> np.ndarray:
        h, w = self.input_hw
        x = cv2.resize(rgb_tile, (w, h), interpolation=cv2.INTER_LINEAR)
        x = (x.astype(np.float32) / 255.0 - self.mean) / self.std
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def reads_pixels(self, index: int) -> bool:
        """Each sampled frame is detected on its own; no history is kept."""
        return self.cfg.sampled(index)

    @property
    def cuda_graph_active(self) -> bool:
        return self._graph is not None

    def _tile(
        self, rgb: np.ndarray, origin: tuple[int, int], read_origin: tuple[int, int]
    ) -> tuple[np.ndarray, int, int]:
        x0, y0 = read_origin
        x, y = origin[0] - x0, origin[1] - y0
        tile = rgb[y : y + TILE, x : x + TILE]
        th, tw = tile.shape[:2]
        if th < TILE or tw < TILE:
            tile = cv2.copyMakeBorder(
                tile, 0, TILE - th, 0, TILE - tw, cv2.BORDER_CONSTANT
            )
        return self._blob(tile), th, tw

    def _tiles(
        self,
        rgb: np.ndarray,
        origins: list[tuple[int, int]],
        read_origin: tuple[int, int],
    ) -> Generator[tuple[np.ndarray, int, int]]:
        get_providers = getattr(self.session, "get_providers", None)
        providers = get_providers() if get_providers is not None else ()
        if not providers or providers[0] not in GPU_PROVIDERS:
            # ORT can fall back to CPU after the session was created.
            self.close()
            for origin in origins:
                yield self._tile(rgb, origin, read_origin)
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(
                PREP_THREADS, thread_name_prefix="detr-tile-prep"
            )
        pool = self._pool
        todo = iter(origins)
        ahead: deque[Future[tuple[np.ndarray, int, int]]] = deque()
        try:
            for origin in islice(todo, PREP_AHEAD):
                ahead.append(pool.submit(self._tile, rgb, origin, read_origin))
            while ahead:
                prepared = ahead.popleft().result()
                next_origin = next(todo, None)
                if next_origin is not None:
                    ahead.append(pool.submit(self._tile, rgb, next_origin, read_origin))
                yield prepared
        finally:
            for pending in ahead:
                pending.cancel()

    def _run_tile(self, blob: np.ndarray) -> list[np.ndarray]:
        outputs = [self.box_out, self.logit_out]
        inputs = {self.input_name: blob}
        if (device_id := self._graph_device) is not None:
            try:
                if self._graph is None:
                    self._graph = _CudaGraphTiles(self.session, blob, device_id)
                    result = self._graph.run(self.session, outputs, blob)
                    logger.info("detect: box-query CUDA graph active")
                    return result
                return self._graph.run(self.session, outputs, blob)
            except Exception as exc:  # noqa: BLE001 - retry the same tile without replay.
                logger.info("detect: box-query CUDA graph disabled (%s)", exc)
                self._graph_device = None
                self._graph = None
                self._ordinary_run = ort.RunOptions()
                self._ordinary_run.add_run_config_entry("gpu_graph_id", "-1")
        if self._ordinary_run is not None:
            return self.session.run(outputs, inputs, self._ordinary_run)
        return self.session.run(outputs, inputs)

    def detect(self, frame: DetectorFrame) -> list[CandidateRow]:
        return self._detect_tiles(frame, self._read_rect, self.origins)

    def detect_near_first(self, frame: DetectorFrame, xy) -> list[CandidateRow]:
        """Sweep the source frame starting at the tiles closest to the last sighting."""
        rect = (0, 0, self.cfg.src_w, self.cfg.src_h)
        origins = sorted(
            tile_origins(rect),
            key=lambda o: (
                (o[0] + TILE / 2 - xy[0]) ** 2 + (o[1] + TILE / 2 - xy[1]) ** 2
            ),
        )
        return self._detect_tiles(frame, rect, origins)

    def _detect_tiles(self, frame, read_rect, origins):
        if not self.cfg.sampled(frame.index):
            return []
        if frame.bgr is None:
            raise RuntimeError(f"detect: frame {frame.index} needs its pixels")
        x0, y0, x1, y1 = read_rect
        rgb = cv2.cvtColor(frame.bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        rows: list[CandidateRow] = []
        # Close immediately on failed inference so queued tiles are cancelled.
        with closing(self._tiles(rgb, origins, (x0, y0))) as tiles:
            for (x, y), (blob, th, tw) in zip(origins, tiles, strict=True):
                out = self._run_tile(blob)
                for cx, cy, s, d in decode(out[0], out[1], TILE, SCORE_FLOOR):
                    if (
                        cx < tw
                        and cy < th
                        and not is_timestamp(x + cx, y + cy, self.timestamp_region)
                    ):
                        rows.append((x + cx, y + cy, s, d))
        return merge(rows, MERGE_RADIUS, TOP_K)

    def close(self) -> None:
        """Stops the tile-preparation threads, if any."""
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
