"""Frame-by-frame ball detection for heatmap, YOLO box and box-query ONNX exports.

Detector adapters return candidates/2 rows in source pixels. The video pipeline
owns decoding and artifact serialization. Each adapter owns its inference
geometry and any state that must survive between consecutive frames.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import json
import logging
import os
import queue
import shutil
import socket
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np
import onnxruntime as ort

from video_grouper.inference.box_query_checkpoint import (
    BoxQueryCheckpoint,
    BoxQueryCheckpointRequest,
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
from video_grouper.inference.ort_cuda import (
    GPU_PROVIDERS,
    create_ort_session,
    gpu_providers,
)
from video_grouper.inference.ort_privacy import disable_ort_telemetry
from video_grouper.inference.world_geometry import polygon_sha256
from video_grouper.utils import intel_video
from video_grouper.utils.intel_video import IntelContainer
from video_grouper.utils.video_rotation import RotatedVideoError, refuse_rotated

if TYPE_CHECKING:
    from av.video.frame import VideoFrame

type NativeFrameObserver = Callable[["VideoFrame", int], None]

disable_ort_telemetry(ort)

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


def placement_session_options() -> ort.SessionOptions | None:
    """Session options that record which provider runs each node.

    Profiling is on from creation; :func:`node_placement` ends it after the first
    inference and reads the per-node provider from the trace, so the rest of the
    run is not profiled. The trace goes to a private temporary folder; remove it
    with :func:`discard_placement_trace` once the session is done. Returns ``None``
    (no placement check, detection unaffected) when that folder can't be made.
    """
    try:
        folder = tempfile.mkdtemp(prefix=PROFILE_DIR_PREFIX)
    except OSError as e:
        logger.warning("detect: no placement check, no temporary folder: %s", e)
        return None
    opts = ort.SessionOptions()
    opts.enable_profiling = True
    opts.profile_file_prefix = str(Path(folder) / "placement")
    return opts


def discard_placement_trace(opts: ort.SessionOptions | None) -> None:
    """Remove the trace folder made by :func:`placement_session_options`."""
    if opts is None:
        return
    folder = Path(opts.profile_file_prefix).parent
    if folder.name.startswith(PROFILE_DIR_PREFIX):
        shutil.rmtree(folder, ignore_errors=True)


def create_session(
    model_path: Path | bytes,
    use_gpu: bool = True,
    *,
    sess_options: ort.SessionOptions | None = None,
    cuda_graph: bool = False,
) -> ort.InferenceSession:
    """Create an ONNX inference session.

    Provider order when ``use_gpu`` is True: the GPU provider the installed
    wheel offers (:data:`~video_grouper.inference.ort_cuda.GPU_PROVIDERS`: CUDA,
    DirectML, MIGraphX or OpenVINO), then CPU. ``sess_options`` from
    :func:`placement_session_options` turns on the profiling that
    :func:`node_placement` reads after the first inference.
    """
    providers: list[str] = gpu_providers(ort) if use_gpu else []
    providers.append("CPUExecutionProvider")

    extra = {"sess_options": sess_options} if sess_options is not None else {}
    sess = None
    if cuda_graph and "CUDAExecutionProvider" in providers:
        from video_grouper.inference.detr_detector import try_cuda_graph_session

        sess = try_cuda_graph_session(model_path, providers, sess_options)
    if sess is None:
        model = model_path if isinstance(model_path, bytes) else str(model_path)
        sess = create_ort_session(ort, model, providers=providers, **extra)
    logger.info("ONNX session using: %s", sess.get_providers())
    status = execution_status(sess, use_gpu)
    if status["gpu_fallback"]:
        logger.warning("%s", status["warning"])
    return sess


PROFILE_DIR_PREFIX = "soccer-cam-ort-placement-"
# Operators that carry a detector's compute. Shape and copy nodes on the CPU are
# normal on a GPU run; these on the CPU are not.
COMPUTE_OPS = frozenset(
    {
        "Conv",
        "ConvTranspose",
        "ConvInteger",
        "FusedConv",
        "NhwcConv",
        "QLinearConv",
        "MatMul",
        "MatMulInteger",
        "FusedMatMul",
        "Gemm",
    }
)
# A GPU run with more than this share of its compute nodes on the CPU is reported
# as a fallback. Every node on a GPU provider counts as compute: providers fuse
# whole partitions into one node.
MAX_CPU_COMPUTE_SHARE = 0.5


def node_placement(session) -> dict | None:
    """Which provider ran each node of the profiled inferences, from ORT's trace.

    Ends the session's profiling (later runs are not traced) and deletes the trace
    file. Returns ``{"nodes": {provider: count}, "kernel_us": {provider: us},
    "cpu_compute_nodes": int, "cpu_compute_share": float}`` or ``None`` when the
    session was not profiled, has already been read, or recorded no node.
    """
    end = getattr(session, "end_profiling", None)
    if end is None:
        return None
    try:
        path = end()
    except Exception as e:  # noqa: BLE001 - placement is diagnostic only
        logger.debug("detect: could not end profiling: %s", e)
        return None
    if not path:
        return None
    trace = Path(path)
    try:
        events = json.loads(trace.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        logger.warning("detect: could not read the provider trace %s: %s", trace, e)
        events = []
    try:
        trace.unlink(missing_ok=True)
    except OSError as e:
        logger.debug("detect: could not delete %s: %s", trace, e)
    nodes: dict[str, int] = {}
    kernel_us: dict[str, int] = {}
    cpu_compute = 0
    for ev in events if isinstance(events, list) else []:
        if not isinstance(ev, dict) or ev.get("cat") != "Node":
            continue
        if not str(ev.get("name", "")).endswith("_kernel_time"):
            continue
        args = ev.get("args") or {}
        provider = args.get("provider")
        if not provider:
            continue
        nodes[provider] = nodes.get(provider, 0) + 1
        kernel_us[provider] = kernel_us.get(provider, 0) + int(ev.get("dur") or 0)
        if provider == "CPUExecutionProvider" and args.get("op_name") in COMPUTE_OPS:
            cpu_compute += 1
    if not nodes:
        return None
    gpu = sum(n for p, n in nodes.items() if p != "CPUExecutionProvider")
    return {
        "nodes": nodes,
        "kernel_us": kernel_us,
        "cpu_compute_nodes": cpu_compute,
        "cpu_compute_share": round(cpu_compute / (cpu_compute + gpu), 4)
        if cpu_compute + gpu
        else 0.0,
    }


@functools.cache
def _lists_an_nvidia_gpu() -> bool:
    """Whether ``nvidia-smi`` lists a card. The program can be installed where
    there is none, and then it says so and exits with an error."""
    import subprocess  # noqa: PLC0415

    exe = shutil.which("nvidia-smi")
    if exe is None:
        return False
    try:
        done = subprocess.run([exe, "-L"], capture_output=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0 and done.stdout.startswith(b"GPU ")


def _gpu_name() -> str | None:
    """Best-effort NVIDIA GPU name for the fallback warning (``None`` if unknown)."""
    import shutil  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    names = [ln.strip() for ln in out.splitlines() if ln.strip()]
    return ", ".join(names) or None


def runtime_identity(providers: list[str]) -> dict:
    """Which ONNX Runtime build ran, its version, the device and why that build
    was chosen, for the detection report."""
    from video_grouper.inference import runtime_select

    chosen = runtime_select.selection()
    first = providers[0] if providers else None
    return {
        "name": "onnxruntime",
        "build": runtime_select.loaded_build(ort) if chosen else "installed",
        "version": getattr(ort, "__version__", None),
        "provider": first,
        "device": _device_name(first),
        "selected_because": chosen.reason if chosen else "not chosen at startup",
    }


@functools.cache
def _device_name(provider: str | None) -> str | None:
    """The device a provider runs on, looked up once per process."""
    from video_grouper.inference import runtime_select

    if provider == "CUDAExecutionProvider":
        return _gpu_name()
    if provider == "DmlExecutionProvider":
        return runtime_select.directx_adapter_name(runtime_select.directml_device())
    if provider in GPU_PROVIDERS:  # not the processor, and its name is unknown
        return None
    return runtime_select.cpu_name()


def cuda_device_identity(session, placement: dict | None) -> dict | None:
    """The CUDA device and driver a run used, to bind a resumable checkpoint to
    them. ``None`` when the run is not fully on one CUDA device."""
    if (
        not placement
        or "CUDAExecutionProvider" not in placement["nodes"]
        or execution_status(session, True, placement)["gpu_fallback"]
    ):
        return None
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None
    import subprocess  # noqa: PLC0415

    try:
        gpu = subprocess.run(
            [executable, "--query-gpu=uuid,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    identity = [field.strip() for field in gpu.split(",")]
    if (
        len(gpu.splitlines()) != 1
        or len(identity) != 2
        or not identity[0].startswith("GPU-")
        or not identity[1][:1].isdigit()
    ):
        return None
    return {
        "device_and_driver": identity,
        "nodes": placement["nodes"],
        "cpu_compute_nodes": placement["cpu_compute_nodes"],
    }


_NO_GPU_CAUSES = {
    "MIGraphXExecutionProvider": "usually no AMD GPU passed to the container "
    "(--device /dev/kfd --device /dev/dri), or a GPU that ROCm does not support",
    "OpenVINOExecutionProvider": "usually no Intel GPU passed to the container "
    "(--device /dev/dri), or a GPU older than the Intel compute runtime supports",
}


def execution_status(
    session, use_gpu: bool = True, placement: dict | None = None
) -> dict:
    """Which execution providers the session is ACTUALLY using, and whether a GPU it
    asked for was dropped.

    onnxruntime does not fail when its GPU provider can't run. When CUDA or cuDNN
    can't initialise (missing libraries, or a build without kernels for the
    installed GPU, e.g. CUDA 13 or cuDNN 9.29 on a GTX 10-series card), session
    creation quietly drops the provider. A failure during the first run makes the
    Python ``InferenceSession.run`` reset the session to CPU and retry. Either way
    ``get_providers()`` reflects the result. A provider can also stay registered
    while the nodes run on the CPU; ``placement`` (from :func:`node_placement`)
    catches that: no node on a GPU provider, or most compute nodes on the CPU.

    Returns ``{"providers", "requested_gpu", "gpu_fallback"}``, plus ``"placement"``
    when given and ``"warning"`` (a human-readable reason) when ``gpu_fallback``.
    """
    requested = gpu_providers(ort) if use_gpu else []
    get_providers = getattr(session, "get_providers", None)
    if get_providers is None:  # not an onnxruntime session (a test double)
        return {"providers": None, "requested_gpu": requested, "gpu_fallback": False}
    active = list(get_providers())
    dropped = bool(requested) and not any(p in active for p in requested)
    on_cpu = (
        bool(requested)
        and not dropped
        and placement is not None
        and (
            not any(placement["nodes"].get(p) for p in requested)
            or placement["cpu_compute_share"] > MAX_CPU_COMPUTE_SHARE
        )
    )
    # A CPU image that was handed an NVIDIA card cannot use it.
    unused = (
        use_gpu
        and not requested
        and sys.platform.startswith("linux")
        and _lists_an_nvidia_gpu()
    )
    status: dict = {
        "providers": active,
        "requested_gpu": requested,
        "gpu_fallback": dropped or on_cpu or unused,
        "runtime": runtime_identity(active),
    }
    if placement is not None:
        status["placement"] = placement
    if dropped:
        cuda = "CUDAExecutionProvider" in requested
        gpu = _gpu_name() if cuda else None
        if cuda:
            cause = (
                "usually missing CUDA 12 / cuDNN 9 libraries, or a CUDA/cuDNN build "
                "without support for this GPU (CUDA 13 and recent cuDNN releases "
                "fail on GTX 10-series / Pascal cards)"
            )
        else:
            cause = next(
                (text for p, text in _NO_GPU_CAUSES.items() if p in requested),
                "usually a graphics driver without DirectX 12 support, or a "
                "DirectML runtime error on this GPU",
            )
        status["warning"] = (
            f"Ball detection asked for {', '.join(requested)}"
            f"{f' on {gpu}' if gpu else ''} but is running on {', '.join(active)}. "
            f"The GPU provider could not run: {cause}. Detection still works but is "
            "many times slower on the CPU."
        )
    elif unused:
        status["warning"] = (
            "Ball detection is running on the CPU: there is an NVIDIA GPU here, but "
            "this installation of ONNX Runtime has no GPU support. In Docker, use "
            "the -cuda image (latest-cuda)."
        )
    elif on_cpu:
        assert placement is not None
        status["warning"] = (
            f"Ball detection's GPU provider ({', '.join(requested)}) is loaded, but "
            f"{placement['cpu_compute_nodes']} of the model's compute nodes ran on "
            "the CPU. The GPU has no kernels for this model's operations, or its "
            "libraries failed. Detection still works but is many times slower."
        )
    return status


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
    and the selector's size features can engage (EXP-BALL-47 Phase 4: a coach's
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

    geom = build_field_geometry(
        np.asarray(polygon, dtype=np.float64), image_size=(warp.src_w, warp.src_h)
    )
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
    """One source frame: its index, presentation time in seconds and, when the
    detector reads its pixels (:meth:`BallDetector.reads_pixels`), the
    source-resolution uint8 BGR image. ``bgr`` is ``None`` for a frame the
    detector only counts, so the decoder skips that frame's colour conversion."""

    bgr: np.ndarray | None
    index: int
    timestamp: float
    # True when the frame had no presentation time and ``timestamp`` is its
    # index over the stream's frame rate (a damaged camera file).
    estimated_time: bool = False
    pts: int | None = None
    time_base: tuple[int, int] | None = None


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
    sample_phase: int = 0

    def sampled(self, index: int) -> bool:
        return index % self.stride == self.sample_phase


class BallDetector(Protocol):
    def reads_pixels(self, index: int) -> bool:
        """Whether :meth:`detect` reads frame ``index``'s pixels. Frames it does
        not read are still fed, in order, with ``bgr=None``. Depends only on the
        index and the configuration, so the decoder can ask from its own thread."""
        ...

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
        # The last three frames' band images; None for a frame whose pixels were
        # not read (never one of the three a sampled frame stacks).
        self.grays: list[np.ndarray | None] = []
        self.previous_index: int | None = None
        self.previous_time = 0.0

    def reads_pixels(self, index: int) -> bool:
        """A sampled frame stacks itself and the two frames before it. The wind
        stabilizer follows the band through every frame, so with it on every
        frame is read."""
        return (
            self.stabilizer is not None
            or (self.cfg.sample_phase - index) % self.cfg.stride < 3
        )

    def detect(self, frame: DetectorFrame) -> list[CandidateRow]:
        if frame.bgr is None and self.reads_pixels(frame.index):
            raise RuntimeError(f"detect: frame {frame.index} needs its pixels")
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
            None
            if frame.bgr is None
            else dewarp_mask_gray(frame.bgr, self.warp, self.mask, self.stabilizer)
        )
        if len(self.grays) > 3:
            self.grays.pop(0)
        if not self.cfg.sampled(frame.index):
            return []

        grays = [g for g in self.grays if g is not None]
        if len(grays) != len(self.grays):
            raise RuntimeError(
                f"detect: frame {frame.index} stacks a frame whose pixels were not read"
            )
        seq = [grays[0]] * (3 - len(grays)) + grays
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
                    blob_diameter(grays[-1], int(hx), int(hy))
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


def create_detector(
    session: ort.InferenceSession, config: DetectorConfig
) -> BallDetector:
    """Dispatch on float tensor shapes from the loaded model, independent of its source."""
    from video_grouper.inference.detr_detector import (
        DetrBoxDetector,
        is_box_query_model,
    )
    from video_grouper.inference.yolo_detector import YoloBoxDetector

    inputs, outputs = session.get_inputs(), session.get_outputs()
    if config.stride < 1:
        raise ValueError("Detector stride must be positive")
    if not 0 <= config.sample_phase < config.stride:
        raise ValueError("Detector sample phase must be within its stride")
    if len(inputs) == len(outputs) == 1:
        image = _frame_shape(inputs[0], batched=True)
        out = outputs[0]
        # Some box exports omit the batch dimension on the row matrix.
        result = _frame_shape(out, batched=len(out.shape or ()) != 2)
        match image, result:
            case (3 | 4, h, w), (1 | 2, oh, ow) if all(
                not isinstance(d, int) for d in (h, w, oh, ow)
            ):
                # HeatmapNet's two-plane export names the ball/person output
                # "heatmap" and infer_band reads its ball plane at channel 0.
                if result[0] == 1 or out.name == "heatmap":
                    logger.info("detect: family=heatmap format=heatmap ball_channel=0")
                    return HeatmapDetector(session, config)
            case (3, _, _), (_, 6):
                return YoloBoxDetector(session, config)
    if is_box_query_model(session) and all(
        _frame_shape(arg, batched=True) for arg in (*inputs, *outputs)
    ):
        return DetrBoxDetector(session, config)
    raise ValueError(
        "Unsupported ball detector: expected a heatmap (3/4 planes, dynamic H/W, "
        "1 ball plane or a ball/person heatmap), YOLO boxes (RGB, [N,6] or [1,N,6]), "
        "or box queries (RGB, [1,Q,4] boxes and [1,Q,C] logits). "
        f"Got inputs {[(v.type, v.shape) for v in inputs]} and outputs {[(v.type, v.shape) for v in outputs]}"
    )


# Decoded frames waiting for the detector. With the one the decode thread is
# converting or holding while it waits for room, the one just taken from the
# queue and the caller's previous one, at most 7 BGR frames are alive; an 8K
# frame is about 50 MB, so about 350 MB on top of the decoder's own.
DECODE_QUEUE_FRAMES = 4
# How the detection decode runs depends on where inference runs (DECISIONS
# 2026-12-05). Measured on a 16-thread laptop, 8K HEVC, 200 frames at stride 4,
# with a 10 ms timer in another process as the "PC stays usable" measure:
# - GPU inference (DirectML): inference leaves the cores free and decode is the
#   ceiling. Decoding ahead on a thread with 8 frame threads decodes about twice
#   as fast as the serial loop (18.7 vs 8.8 fps alone), and the timer still woke
#   0.5 ms late at the median, the same as idle.
# - CPU inference: the model fills every core. Decoding ahead was 1.2-1.4x
#   faster end to end, but it filled the gaps other apps ran in: the timer's
#   median went from about 1-12 ms to about 27 ms. So CPU inference keeps the
#   serial decode unless the step's ``decode_threads`` asks for threads.
# Each frame thread holds its own frames, so the count is capped, never automatic.
DECODE_THREADS = 8
_POLL_SECONDS = 0.1
# How long closing waits for the decode thread's current read. A local read
# takes milliseconds; past this the thread is left to finish its read on its own
# (it closes its own file), so closing never hangs on a stalled read.
JOIN_SECONDS = 30.0
# How long the decode thread waits for room in the queue before it gives up and
# closes its file. Far longer than any one detection: only a caller that stopped
# reading without closing (an interrupt kept alive in the process) reaches it.
NO_PROGRESS_SECONDS = 1800.0
_MAX_COUNTED_GAP = 1.0


def runs_on_gpu(session: object) -> bool:
    """True when ``session``'s first provider is a GPU provider."""
    get_providers = getattr(session, "get_providers", None)
    providers = list(get_providers()) if get_providers is not None else []
    return bool(providers) and providers[0] in GPU_PROVIDERS


#: Vendor-neutral Windows video decoder used for detection when the step asks for it.
HARDWARE_DECODER = "d3d11va"


def hardware_decode_available() -> bool:
    """True on Windows when PyAV is built with :data:`HARDWARE_DECODER` support.
    Whether a device exists is only known when :func:`hardware_bgr_for` opens the
    video on it."""
    if sys.platform != "win32":
        return False
    from av.codec.hwaccel import hwdevices_available  # noqa: PLC0415

    return HARDWARE_DECODER in hwdevices_available()


class ChipDecodeError(RuntimeError):
    """The graphics chip failed to decode a picture or hand it over."""


class HardwareBgr:
    """The detector's BGR from hardware-decoded pictures: the same pixels as a CPU
    decode converted with ``to_ndarray(format="bgr24")``.

    The decoder's NV12 copy keeps the planes but drops the colour tags, and
    converting NV12 directly takes a different, slower path. So the planes are
    repacked into one reused yuv420p picture that carries the tags read from the
    CPU-decoded first picture, and converted by the same yuv420p path. A picture
    the decoder fell back to the CPU for arrives as yuv420p with its own tags and
    is converted as it is."""

    def __init__(self, width: int, height: int, colorspace: int, color_range: int):
        import av  # noqa: PLC0415

        self.size = width, height
        self._picture = av.VideoFrame(width, height, "yuv420p")
        self._picture.colorspace = colorspace
        self._picture.color_range = color_range
        self._planes = [
            np.ndarray((plane.height, plane.line_size), np.uint8, buffer=plane)
            for plane in self._picture.planes
        ]
        self._fallback_seen = False
        self._source: VideoFrame | None = None

    def picture(self, frame: VideoFrame) -> VideoFrame:
        """The CPU-equivalent picture of a decoded frame: the same planes, tags
        and clock. The returned picture is reused for the next frame, so read it
        before asking for another one."""
        if frame is self._source:
            return self._picture
        name = frame.format.name
        if (frame.width, frame.height) != self.size:
            raise ChipDecodeError(
                "detect: the hardware decoder changed the picture size"
            )
        if name == "yuv420p":
            if not self._fallback_seen:
                self._fallback_seen = True
                logger.info("detect: the hardware decoder fell back to the CPU")
            return frame
        if name != "nv12":
            raise ChipDecodeError(f"detect: unexpected hardware picture format {name}")
        w, h = self.size
        y, uv = frame.planes[0], frame.planes[1]
        luma = np.frombuffer(y, np.uint8).reshape(y.height, y.line_size)
        chroma = np.frombuffer(uv, np.uint8).reshape(uv.height, uv.line_size)
        self._planes[0][:h, :w] = luma[:h, :w]
        self._planes[1][: h // 2, : w // 2] = chroma[: h // 2, 0:w:2]
        self._planes[2][: h // 2, : w // 2] = chroma[: h // 2, 1:w:2]
        self._picture.pts = frame.pts
        self._picture.time_base = frame.time_base
        self._source = frame
        return self._picture

    def __call__(self, frame: VideoFrame) -> np.ndarray:
        return self.picture(frame).to_ndarray(format="bgr24")

    def observer(self, observe: NativeFrameObserver) -> NativeFrameObserver:
        """``observe`` called with the CPU-equivalent picture of each frame."""

        def on_frame(frame: VideoFrame, index: int) -> None:
            observe(self.picture(frame), index)

        return on_frame


def hardware_bgr_for(
    open_video: Callable[..., Any], open_chip: Callable[[], Any] | None = None
) -> HardwareBgr | None:
    """A :class:`HardwareBgr` for the video, or None when the chip should not
    decode it: it cannot open the file, or the pictures cannot be reproduced
    from its copy (only 8-bit 4:2:0 at an even size can). The first picture is
    also decoded on the CPU, because the hardware copy drops the rotation tag: a
    rotated source is refused here, as on the CPU path. The chip must give that
    picture's pixels exactly. ``open_chip`` opens the video on another decoder than
    :data:`HARDWARE_DECODER`. A chip that fails later in the run hands the rest of
    the video to the CPU (:func:`_decode_ahead`)."""
    import av  # noqa: PLC0415
    from av.codec.hwaccel import HWAccel  # noqa: PLC0415

    container = open_video()
    try:
        frame = next(iter(container.decode(video=0)), None)
    finally:
        container.close()
    if frame is None:
        return None
    refuse_rotated(frame, "the video")
    if frame.format.name != "yuv420p" or frame.width % 2 or frame.height % 2:
        return None
    try:
        container = (
            open_chip()
            if open_chip is not None
            else open_video(
                hwaccel=HWAccel(HARDWARE_DECODER, allow_software_fallback=False)
            )
        )
        try:
            chip = next(iter(container.decode(video=0)), None)
        finally:
            container.close()
    except (av.FFmpegError, OSError, RuntimeError, ValueError) as exc:
        logger.info("detect: the graphics chip cannot decode this video (%s)", exc)
        return None
    if chip is None or chip.format.name != "nv12":
        return None
    if (chip.width, chip.height) != (frame.width, frame.height):
        return None
    convert = HardwareBgr(
        frame.width, frame.height, frame.colorspace, frame.color_range
    )
    if chip.pts != frame.pts or not np.array_equal(
        convert.picture(chip).to_ndarray(), frame.to_ndarray()
    ):
        logger.warning("detect: the graphics chip gives other pixels; not using it")
        return None
    return convert


def chip_decoder(
    open_video: Callable[..., Any],
) -> tuple[str, HardwareBgr, Callable[..., Any]] | None:
    """``(name, conversion to BGR, opener)`` of the graphics chip's decoder that
    gives this video's CPU pixels, or None when the CPU should decode it."""
    if not (intel_video.chip_allowed and hardware_decode_available()):
        return None

    # Intel's own decoder first: D3D11 spends most of its time copying the
    # pictures back.
    def open_intel() -> IntelContainer:
        return IntelContainer(open_video())

    hardware = hardware_bgr_for(open_video, open_intel)
    if hardware is not None:
        return "Intel", hardware, open_intel
    hardware = hardware_bgr_for(open_video)
    if hardware is None:
        return None
    from av.codec.hwaccel import HWAccel  # noqa: PLC0415

    return (
        HARDWARE_DECODER,
        hardware,
        functools.partial(
            open_video,
            hwaccel=HWAccel(HARDWARE_DECODER, allow_software_fallback=True),
        ),
    )


def _bgr24(frame: VideoFrame) -> np.ndarray:
    return frame.to_ndarray(format="bgr24")


def decode_thread_count() -> int:
    """Frame threads for a threaded decode: :data:`DECODE_THREADS`, at most one
    per core, at least 1."""
    return max(1, min(DECODE_THREADS, os.cpu_count() or 1))


@dataclass(frozen=True)
class _DecodeFailed:
    error: BaseException


_DECODE_END = object()


def inline_frames(
    container,
    reads_pixels: Callable[[int], bool],
    fps: float,
    on_native_frame: NativeFrameObserver | None = None,
    to_bgr: Callable[[VideoFrame], np.ndarray] = _bgr24,
    *,
    source: Iterator[VideoFrame] | None = None,
    first_index: int = 0,
) -> Generator[DetectorFrame]:
    """Every frame of ``container``'s first video stream, decoded as it is asked
    for. A frame is converted to BGR (by ``to_bgr``) only when
    ``reads_pixels(index)``; other frames come with ``bgr=None``. A frame with no
    timestamp gets its index over ``fps`` and ``estimated_time``. ``source`` and
    ``first_index`` continue a decode that resumed partway through the video."""
    warned = False
    frames = container.decode(video=0) if source is None else source
    for idx, frame in enumerate(frames, start=first_index):
        estimated = frame.time is None
        if estimated and not warned:
            warned = True
            logger.warning(
                "detect: frame %d has no timestamp; using its index at %.2f fps",
                idx,
                fps,
            )
        timestamp = idx / fps if estimated else frame.time
        if idx == 0:
            # PyAV ignores the display-rotation tag: refuse rather than detect in the
            # wrong frame (the tag is per stream, so the first frame decides).
            refuse_rotated(frame, "the video")
        if on_native_frame is not None:
            on_native_frame(frame, idx)
        bgr = to_bgr(frame) if reads_pixels(idx) else None
        pts = getattr(frame, "pts", None)
        tick = getattr(frame, "time_base", None)
        del frame
        time_base = (tick.numerator, tick.denominator) if tick is not None else None
        yield DetectorFrame(bgr, idx, timestamp, estimated, pts, time_base)


def _chip_frames(container) -> Iterator[VideoFrame]:
    """``container``'s frames, with a decoder error (a lost device, a driver
    reset) raised as :class:`ChipDecodeError`."""
    import av  # noqa: PLC0415

    frames = iter(container.decode(video=0))
    while True:
        try:
            frame = next(frames)
        except StopIteration:
            return
        except (av.FFmpegError, OSError) as exc:
            raise ChipDecodeError(f"the graphics chip stopped decoding: {exc}") from exc
        yield frame


def _cpu_frames_after(
    open_cpu: Callable[[], object], done: int, last_pts: int | None, threads: int
) -> Generator[VideoFrame]:
    """The video's frames after the first ``done``, decoded on the CPU from a
    container this generator opens and closes. With ``last_pts``, it seeks to the
    keyframe before that frame and starts after it; if that frame is not found
    there, or there is no ``last_pts``, it counts ``done`` frames from the start."""
    if last_pts is not None:
        container: Any = open_cpu()
        try:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            stream.thread_count = threads
            container.seek(last_pts, stream=stream, backward=True, any_frame=False)
            found = False
            for frame in container.decode(video=0):
                if found:
                    # Every frame after the last queued one, a damaged one
                    # without a timestamp included.
                    yield frame
                elif frame.pts == last_pts:
                    found = True
                elif frame.pts is not None and frame.pts > last_pts:
                    break  # the seek landed after it: count instead
            if found:
                return
        finally:
            container.close()
        logger.warning(
            "detect: the CPU decode could not find frame %d by its timestamp; "
            "counting frames from the start",
            done,
        )
    container = open_cpu()
    try:
        for idx, frame in enumerate(container.decode(video=0)):
            if idx >= done:
                yield frame
    finally:
        container.close()


def _decode_ahead(
    open_video: Callable[[], object],
    reads_pixels: Callable[[int], bool],
    fps: float,
    thread_count: int,
    out: queue.Queue,
    stop: threading.Event,
    failure: list[BaseException],
    on_native_frame: NativeFrameObserver | None = None,
    to_bgr: Callable[[VideoFrame], np.ndarray] = _bgr24,
    cpu_resume: Callable[[], object] | None = None,
) -> None:
    """The decode thread: opens its own container, queues its frames, and closes
    the container itself, before it queues the end or the error. Nothing else
    ever touches the container. An error is also kept in ``failure``.

    With ``cpu_resume`` (a chip decode), a :class:`ChipDecodeError` (from the
    decoder or the picture repack) reopens the video with ``cpu_resume()`` once
    and carries on after the last queued frame, with CPU pictures: the same frame
    numbers, timestamps and pixels as a CPU decode of an intact stream. Each
    frame reaches ``on_native_frame`` once.

    A frame waits for room at most ``NO_PROGRESS_SECONDS``; then the thread
    gives up. The end or the error, queued once the file is closed, waits until
    the caller reads it or closes the decoder."""
    gave_up = False

    def put(item: object, bounded: bool = True) -> bool:
        nonlocal gave_up
        # Time spent waiting while the process runs. Each try lasts about
        # _POLL_SECONDS, so a longer gap between two tries is the PC asleep or
        # the process suspended, which the caller also was: it counts as one
        # second at most.
        waited = 0.0
        last = time.monotonic()
        while not stop.is_set():
            try:
                out.put(item, timeout=_POLL_SECONDS)
                return True
            except queue.Full:
                now = time.monotonic()
                waited += min(now - last, _MAX_COUNTED_GAP)
                last = now
                if bounded and waited > NO_PROGRESS_SECONDS:
                    gave_up = True
                    logger.warning(
                        "detect: nothing read the decoded frames for %.0f s; "
                        "the decode thread closes its file and stops",
                        NO_PROGRESS_SECONDS,
                    )
                    failure.append(
                        TimeoutError(
                            f"no decoded frame was read for {NO_PROGRESS_SECONDS:.0f} s"
                        )
                    )
                    return False
        return False

    observed = 0  # frames the observer has seen; a resumed decode skips them

    def observe(frame: VideoFrame, index: int) -> None:
        nonlocal observed
        if on_native_frame is not None and index >= observed:
            on_native_frame(frame, index)
            observed = index + 1  # only once it has taken the frame

    done = 0  # frames queued
    last_pts: int | None = None

    def run(container, frames) -> bool:
        """Queue ``frames``, then close them and ``container`` (None when the
        frames own theirs); False when the caller stopped reading."""
        nonlocal done, last_pts
        try:
            # Check for a stop before each read, so closing never starts one.
            while not stop.is_set():
                item = next(frames, None)
                if item is None:
                    break
                if not put(item):
                    return False
                done += 1
                last_pts = item.pts
            return True
        finally:
            frames.close()
            if container is not None:
                container.close()

    outcome: object = _DECODE_END
    try:
        container = open_video()
        try:
            if thread_count:
                stream = container.streams.video[0]  # type: ignore[attr-defined]
                stream.thread_type = "AUTO"
                stream.thread_count = thread_count
            source = _chip_frames(container) if cpu_resume is not None else None
            frames = inline_frames(
                container, reads_pixels, fps, observe, to_bgr, source=source
            )
        except BaseException:
            container.close()  # type: ignore[attr-defined]
            raise
        try:
            if not run(container, frames):
                return
        except ChipDecodeError as exc:
            if cpu_resume is None or stop.is_set():
                raise
            logger.warning(
                "detect: the graphics chip failed after %d frames (%s); "
                "decoding the rest on the CPU",
                done,
                exc,
            )
            frames = inline_frames(
                None,
                reads_pixels,
                fps,
                observe,
                source=_cpu_frames_after(
                    cpu_resume, done, last_pts, decode_thread_count()
                ),
                first_index=done,
            )
            if not run(None, frames):
                return
    except BaseException as e:  # noqa: BLE001 - re-raised in the caller's thread
        failure.append(e)
        outcome = _DecodeFailed(e)
    if gave_up:
        return  # nobody is reading; the caller learns why from ``failure``
    try:
        put(outcome, bounded=False)
    except BaseException as e:  # noqa: BLE001 - nothing may escape the thread
        failure.append(e)


class DecodeAhead(Iterator[DetectorFrame]):
    """Every frame of a video's first stream, decoded on a thread a few frames
    ahead of the caller.

    The thread opens the video with ``open_video()`` and closes it itself when
    it ends, so the file is never closed under a running read, whatever
    interrupts the caller. ``thread_count`` > 0 gives the decoder that many
    frame threads. A frame is converted to BGR only when ``reads_pixels(index)``;
    other frames come with ``bgr=None``. At most ``queue_frames`` frames wait
    between the thread and the caller. An error while opening, decoding or
    converting is raised here, after the frames before it.

    Call :meth:`close` (or use ``contextlib.closing``): it stops the thread and
    waits up to :data:`JOIN_SECONDS` for its current read. A decoder dropped
    without ``close()`` is only told to stop; nothing waits for its thread from
    a garbage collection.

    With frame threads, intact frames decode to the same pixels as a serial
    decode. Two differences are only possible on a file with damaged data: a
    frame the decoder conceals, and the frames predicted from it up to the next
    keyframe, can get different pixels; and a read error can end decoding a few
    frames earlier (the error still reaches the caller).
    """

    def __init__(
        self,
        open_video: Callable[[], object],
        reads_pixels: Callable[[int], bool],
        fps: float,
        *,
        thread_count: int = 0,
        queue_frames: int = DECODE_QUEUE_FRAMES,
        on_native_frame: NativeFrameObserver | None = None,
        to_bgr: Callable[[VideoFrame], np.ndarray] = _bgr24,
        cpu_resume: Callable[[], object] | None = None,
    ) -> None:
        if queue_frames < 1:
            raise ValueError("queue_frames must be at least 1")
        self._queue: queue.Queue = queue.Queue(maxsize=queue_frames)
        self._stop = threading.Event()
        self._finished = False
        self._failure: list[BaseException] = []
        # Dropped without close(): stop the thread, never wait for it here.
        weakref.finalize(self, self._stop.set)
        self._thread = threading.Thread(
            target=_decode_ahead,
            args=(
                open_video,
                reads_pixels,
                fps,
                thread_count,
                self._queue,
                self._stop,
                self._failure,
                on_native_frame,
                to_bgr,
                cpu_resume,
            ),
            name="ball-detect-decode",
            daemon=True,
        )
        self._thread.start()

    def __next__(self) -> DetectorFrame:
        if self._finished:
            raise StopIteration
        while True:
            try:
                item = self._queue.get(timeout=_POLL_SECONDS)
            except queue.Empty:
                if not self._thread.is_alive() and self._queue.empty():
                    self._finished = True
                    cause = self._failure[0] if self._failure else None
                    if cause is not None and not isinstance(
                        cause, TimeoutError | StopIteration
                    ):
                        raise cause  # noqa: B904 - the decode error itself, as the serial loop raised it
                    raise RuntimeError(
                        "detect: the decode thread stopped early"
                    ) from cause
                continue
            if item is _DECODE_END or isinstance(item, _DecodeFailed):
                self._finished = True
                self._thread.join(JOIN_SECONDS)  # it has closed its file: ending
                if isinstance(item, _DecodeFailed):
                    if isinstance(item.error, StopIteration):
                        # Raised as is, it would read as the end of the video.
                        raise RuntimeError(
                            "detect: decoding raised StopIteration"
                        ) from item.error
                    raise item.error
                raise StopIteration
            return item

    def _drop_pending(self) -> None:
        """Drop queued frames and a kept failure (and its traceback) now, not
        at the next garbage collection."""
        self._failure.clear()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def close(self) -> None:
        self._finished = True
        self._stop.set()
        self._drop_pending()
        if threading.current_thread() is self._thread:
            return
        self._thread.join(JOIN_SECONDS)
        self._drop_pending()  # anything the thread queued or kept meanwhile
        if self._thread.is_alive():
            logger.warning(
                "detect: the decode thread is still reading after %.0f s; "
                "it closes its file when the read returns",
                JOIN_SECONDS,
            )


def decoded_frames(
    open_video: Callable[[], object],
    reads_pixels: Callable[[int], bool],
    fps: float,
    *,
    thread_count: int = 0,
    queue_frames: int = DECODE_QUEUE_FRAMES,
    on_native_frame: NativeFrameObserver | None = None,
    to_bgr: Callable[[VideoFrame], np.ndarray] = _bgr24,
    cpu_resume: Callable[[], object] | None = None,
) -> DecodeAhead:
    """A :class:`DecodeAhead` over the video ``open_video()`` opens."""
    return DecodeAhead(
        open_video,
        reads_pixels,
        fps,
        thread_count=thread_count,
        queue_frames=queue_frames,
        on_native_frame=on_native_frame,
        to_bgr=to_bgr,
        cpu_resume=cpu_resume,
    )


def detect_video_candidates(
    video_path: Path,
    sess: ort.InferenceSession,
    polygon: np.ndarray,
    *,
    stride: int = 8,
    sample_phase: int = 0,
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
    decode_threads: int = 0,
    hardware_decode: bool = False,
    bind_input: bool = False,
    on_progress: Callable[[int, float], None] | None = None,
    on_position: Callable[[int, int, int], None] | None = None,
    on_native_frame: NativeFrameObserver | None = None,
    on_sampled_frame: Callable[[DetectorFrame], None] | None = None,
    box_query_checkpoint: BoxQueryCheckpointRequest | None = None,
) -> tuple[dict[int, list[CandidateRow]], dict]:
    """Decode the video and collect the detector's rows at sampled indices.

    Only frames the detector reads are converted to BGR. When ``sess`` runs on a
    GPU provider, decoding runs on its own thread, a few frames ahead of
    detection, with :func:`decode_thread_count` frame threads
    (:func:`decoded_frames`); ``decode_threads`` > 0 does the same with that many
    threads on any provider. Otherwise frames are decoded serially as detection
    reads them (:func:`inline_frames`), which leaves the PC's other apps the
    gaps that CPU inference leaves.

    ``on_progress(n_sampled, seconds)`` is called after the first sampled frame
    (``seconds`` = that frame's detection time; it was decoded and converted
    ahead, on the decode thread) and after every 100th (``seconds`` =
    the mean per sampled frame so far), so a caller can check where the model
    runs without waiting for the whole video. The returned info carries
    ``seconds_per_detected_frame`` (whole run, decode included).
    ``on_position(frames_done, frames_total, replayed)`` is called after every
    sampled frame: how far into the video it is (``frames_total`` is what the file
    says, 0 when it does not) and how many samples a checkpoint supplied.
    ``hardware_decode`` decodes on the graphics chip (:data:`HARDWARE_DECODER`) when
    one is available and the source is 8-bit 4:2:0, with the same pixels and
    detections as the CPU (:class:`HardwareBgr`); otherwise, or if the chip cannot
    take the file, frames are decoded on the CPU as before.
    ``bind_input`` records a source-byte and field-coordinate identity for later reuse.
    The optional native-frame observer runs on the decoder's thread before
    the detector's pixel-read decision and must not retain or change the frame.
    The box-query checkpoint reuses raw ball rows on the same host. The decoder
    and both observers still run on the complete source clock.
    """
    import av  # noqa: PLC0415

    from video_grouper.inference.detr_detector import DetrBoxDetector  # noqa: PLC0415

    if decode_threads < 0:
        raise ValueError("decode_threads must be 0 (automatic) or more")
    t0 = time.monotonic()
    input_binding = None
    source_stamp = None
    if bind_input:
        with video_path.open("rb") as source:
            source_stamp = os.fstat(source.fileno())
            input_binding = {
                "video_sha256": file_digest(source, "sha256").hexdigest(),
                "polygon_sha256": polygon_sha256(polygon),
            }

    def file_stamp(info: os.stat_result) -> tuple[int, int, int, int]:
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

    def validate_source() -> None:
        if source_stamp is not None and file_stamp(video_path.stat()) != file_stamp(
            source_stamp
        ):
            raise RuntimeError("detect: source changed during ball detection")

    def open_verified_input(**options: Any) -> SimpleNamespace:
        with contextlib.ExitStack() as stack:
            file = stack.enter_context(video_path.open("rb"))
            if source_stamp is None or file_stamp(
                os.fstat(file.fileno())
            ) != file_stamp(source_stamp):
                raise RuntimeError("detect: source changed before decode")
            # Bind the actual handle passed to FFmpeg, including on the decode thread.
            container = stack.enter_context(av.open(file, mode="r", **options))
            return SimpleNamespace(
                streams=container.streams,
                decode=container.decode,
                demux=container.demux,
                close=stack.pop_all().close,
            )

    pin_handles = box_query_checkpoint is not None and source_stamp is not None
    open_video: Callable[..., Any] = functools.partial(av.open, str(video_path))
    if pin_handles:
        open_video = open_verified_input

    def open_header() -> Any:
        container = open_video()
        return contextlib.closing(container) if pin_handles else container

    cands: dict[int, list[CandidateRow]] = {}
    n_frames = 0
    estimated_times = 0
    with open_header() as container:
        vs = container.streams.video[0]
        src_w = vs.codec_context.width
        src_h = vs.codec_context.height
        rate = vs.average_rate
        fps_assumed = not rate
        fps = float(rate) if rate else 20.0
        if fps_assumed:
            logger.warning(
                "detect: %s has no frame rate; assuming %.0f fps", video_path, fps
            )
        frames_total = int(vs.frames or 0)
        if not frames_total and vs.duration and vs.time_base:
            frames_total = round(float(vs.duration * vs.time_base) * fps)
        if not frames_total:  # Matroska: only the file has a duration, in us
            frames_total = round(
                (getattr(container, "duration", None) or 0) * fps / 1e6
            )
        config = DetectorConfig(
            polygon,
            src_w,
            src_h,
            stride=stride,
            sample_phase=sample_phase,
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
        )
        detector = create_detector(sess, config)
        checkpoint = None
        if (
            box_query_checkpoint is not None
            and input_binding is not None
            and isinstance(detector, DetrBoxDetector)
        ):
            import cv2  # noqa: PLC0415

            box_detector = detector

            def runtime() -> dict:
                return {
                    "providers": sess.get_providers(),
                    "options": sess.get_provider_options(),
                    "cuda_graph": box_detector.cuda_graph_active,
                }

            try:
                implementation = {
                    name: sha256(Path(path).read_bytes()).hexdigest()
                    for name, path in (
                        ("detector", inspect.getfile(DetrBoxDetector)),
                        ("decode", __file__),
                    )
                }
            except (OSError, TypeError) as exc:
                logger.info(
                    "detect: cannot bind box-query checkpoint implementation: %s", exc
                )
            else:
                checkpoint = BoxQueryCheckpoint(
                    box_query_checkpoint.directory,
                    {
                        "input": input_binding,
                        "detector": box_query_checkpoint.detector_sha256,
                        "model": box_query_checkpoint.model_sha256,
                        "implementation": implementation,
                        "host": socket.gethostname(),
                        "runtime_versions": [
                            ort.__version__,
                            av.__version__,
                            cv2.__version__,
                            np.__version__,
                        ],
                    },
                    stride,
                    sample_phase,
                    runtime,
                    validate_source,
                    box_query_checkpoint.execution_identity,
                )
        # Decode ahead on a thread with frame threads when inference runs on a
        # GPU or the step asks for it; otherwise decode serially, as it is read.
        # Chosen once, from the session's providers. A GPU session that falls
        # back to the CPU during the run keeps decoding ahead for this video:
        # the detections are the same, the fallback is already reported to the
        # camera manager, and switching decoders mid-stream would not be.
        threaded = decode_threads > 0 or runs_on_gpu(sess)
        to_bgr: Callable[[VideoFrame], np.ndarray] = _bgr24
        open_frames: Callable[..., Any] = open_video
        chip = chip_decoder(open_video) if hardware_decode else None
        if chip is not None:
            chip_name, hardware, open_frames = chip
            to_bgr = hardware
            if on_native_frame is not None:
                # Motion analysis reads the same picture as a CPU decode.
                on_native_frame = hardware.observer(on_native_frame)
            logger.info("detect: decoding on the graphics chip (%s)", chip_name)
        hardware_frames = to_bgr is not _bgr24
        # The decode thread opens the file itself and owns that container; this
        # function's container then only gives the stream's size and rate. Chip
        # decoding always uses it: it costs the PC's other apps little CPU, and the
        # thread owns and closes the hardware container.
        frame_source: Iterator[DetectorFrame]
        if threaded or hardware_frames:
            frame_source = decoded_frames(
                open_frames,
                detector.reads_pixels,
                fps,
                # The chip decodes one picture at a time; frame threads are for the CPU.
                thread_count=0
                if hardware_frames
                else decode_threads or decode_thread_count(),
                on_native_frame=on_native_frame,
                to_bgr=to_bgr,
                # A chip that fails partway: carry on from the CPU.
                cpu_resume=open_video if hardware_frames else None,
            )
        else:
            frame_source = inline_frames(
                container, detector.reads_pixels, fps, on_native_frame
            )
        # The decode thread is told to stop when this block exits; the detector
        # closes after it.
        try:
            with contextlib.closing(frame_source) as frames:
                for frame in frames:
                    idx = frame.index
                    estimated_times += frame.estimated_time
                    t_frame = time.monotonic()
                    sampled = config.sampled(idx)
                    if checkpoint is not None and sampled:
                        rows = checkpoint.detect(frame, detector.detect)
                    else:
                        rows = detector.detect(frame)
                    n_frames = idx + 1
                    if sampled:
                        cands[idx] = rows
                        if on_sampled_frame is not None:
                            on_sampled_frame(frame)
                        if on_position is not None:
                            on_position(
                                n_frames,
                                frames_total,
                                checkpoint.replayed if checkpoint is not None else 0,
                            )
                        if on_progress is not None and len(cands) == 1:
                            on_progress(1, time.monotonic() - t_frame)
                        if len(cands) % 100 == 0:
                            elapsed = time.monotonic() - t0
                            if checkpoint is not None and checkpoint.replayed:
                                logger.info(
                                    "detect: checkpoint run: %d sampled, %d replayed, %d inferred",
                                    len(cands),
                                    checkpoint.replayed,
                                    len(cands) - checkpoint.replayed,
                                )
                            else:
                                logger.info(
                                    "detect: %d frames sampled (%.1f inferred/s)",
                                    len(cands),
                                    len(cands) / elapsed,
                                )
                            if on_progress is not None:
                                on_progress(len(cands), elapsed / len(cands))
        except RotatedVideoError as e:
            raise RotatedVideoError(f"{video_path}: {e}") from None
        finally:
            detector.close()

    if n_frames == 0:
        raise RuntimeError(f"detect: {video_path} has no video frames")
    validate_source()
    elapsed = time.monotonic() - t0
    logger.info(
        "detect DONE: %d/%d frames sampled in %.0fs", len(cands), n_frames, elapsed
    )
    return cands, {
        **(
            {
                "box_query_replayed_samples": checkpoint.replayed,
                "seconds_per_sample_with_replay": round(elapsed / len(cands), 3)
                if checkpoint.replayed
                else None,
            }
            if checkpoint is not None
            else {}
        ),
        "detector_family": "box_query"
        if isinstance(detector, DetrBoxDetector)
        else None,
        "src_w": src_w,
        "src_h": src_h,
        "fps": fps,
        "n_frames": n_frames,
        "input_binding": input_binding,
        "seconds_per_detected_frame": round(elapsed / len(cands), 3)
        if cands and (checkpoint is None or not checkpoint.replayed)
        else None,
        "cuda_graph_active": isinstance(detector, DetrBoxDetector)
        and detector.cuda_graph_active,
        # Damaged camera files are processed, not refused (DECISIONS 2026-12-05);
        # how much timing was estimated is recorded so a consumer can refuse it.
        "timing": {
            "fps_assumed": fps_assumed,
            "frames_with_estimated_time": estimated_times,
        },
    }
