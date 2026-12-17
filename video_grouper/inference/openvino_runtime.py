"""OpenVINO as an optional, automatically installed runtime for Intel graphics.

On a computer with an Intel graphics chip and no NVIDIA card, OpenVINO runs the
detection models about twice as fast as DirectML (EXP-DEV-12). It is not in the
installer. After each install or upgrade the service, while no game is being
processed:

1. looks for an Intel graphics chip through DirectX;
2. downloads one pinned OpenVINO wheel from PyPI in the background and checks
   its SHA-256 (Apache-2.0; licence files kept; ``openvino-telemetry`` is never
   installed and is blocked from import);
3. unpacks the package, without the plugins it does not use, into
   ``%ProgramData%\\SoccerCam\\runtimes\\openvino-<version>`` (writable by
   administrators only; kept across upgrades) with a hash for every file;
4. in a child process, loads a model, checks its outputs against the default
   runtime with the tolerance below, and checks it is faster. The result is kept
   per graphics driver version.

Only then does :class:`OpenVinoRuntime` become available, ahead of ONNX Runtime.
A failure at any step (offline, wrong hash, failed load, parity or speed) leaves
the default runtime in use, records why, and is retried at the next service
start. A model is opened on one runtime for the whole game. If OpenVINO fails
during a game, or a periodic spot check against the default runtime falls outside
the tolerance, the model is reopened on the default runtime and the same call is
repeated, and the reason goes into the detection report.

``[APP] openvino_addon = false`` turns all of this off.
"""

import ctypes
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from video_grouper.inference import runtime_select

logger = logging.getLogger(__name__)

VERSION = "2026.5.1"
WHEEL = f"openvino-{VERSION}-23908-cp313-cp313-win_amd64.whl"
URL = (
    "https://files.pythonhosted.org/packages/07/45/"
    "5d3717a5400f50923584d3ee2c4a18bc637965d2ce535e71f9e29cce94b2/" + WHEEL
)
SHA256 = "1640e3b5c5c9b43c74ad75b6bd04da657b1302f3bab6cdb46372b3a362bb6b6d"
DEVICE = "GPU"
QUALIFY_ARG = "--qualify-openvino"
QUALIFY_TIMEOUT_S = 600
# Unpacked, but not used to run ONNX models on an Intel graphics chip.
LEAVE_OUT = (
    "openvino/include/",
    "openvino/cmake/",
    "openvino/tools/",
    "openvino/torch/",
    "openvino/frontend/jax/",
    "openvino/frontend/paddle/",
    "openvino/frontend/pytorch/",
    "openvino/frontend/tensorflow/",
)
LEAVE_OUT_LIBS = ("npu", "gguf", "tensorflow", "paddle", "pytorch", "jax", "_debug")

# Parity tolerance, used both to qualify OpenVINO and for spot checks during a
# game (DECISIONS 2026-12-17 (c)). It is the detector tolerance fixed on
# 2026-12-16, before any parity measurement, applied to what each kind of
# model output means:
#
# - Detections (a ``[1, K, 6]`` box list, or ``[1, K, 4]`` boxes with
#   ``[1, K, C]`` class logits): every candidate scoring at least SCORE_FLOOR
#   in either output has one in the other within BOX_PX pixels, its score
#   within SCORE_TOLERANCE and its size within BOX_PX pixels; and the best
#   candidate is the same unless the reference's two best scores are within
#   SCORE_TOLERANCE.
# - Score maps (every value in [0, 1], e.g. a heatmap): wherever either output
#   reaches SAVE_FLOOR, the two differ by at most SCORE_TOLERANCE.
# - Any other output: the mean absolute difference at most 1% of the
#   reference's mean absolute value, and the 99.9th percentile at most 5% of
#   the reference's (each with a 1e-3 floor).
SCORE_FLOOR = 0.07
# The person model, used to qualify OpenVINO, keeps boxes above 0.30; its
# boxes count from the top of that threshold's band (0.30 + SCORE_TOLERANCE).
PERSON_SCORE_FLOOR = 0.32
SAVE_FLOOR = 0.05
SCORE_TOLERANCE = 0.02
BOX_PX = 2.0
MEAN_TOLERANCE = 0.01
TAIL_TOLERANCE = 0.05
TAIL_PERCENTILE = 99.9
TOLERANCE_FLOOR = 1e-3
SPOT_CHECK_EVERY = 500
# Models OpenVINO runs: the ball detectors. ``None`` is the step's primary model.
BALL_ROLES = (None, "near")
# OpenVINO must be at least this much faster than the default runtime to be used.
MIN_SPEEDUP = 1.15


def outputs_agree(
    candidate: Sequence[np.ndarray],
    reference: Sequence[np.ndarray],
    image_px: int = 1,
    score_floor: float | None = None,
) -> tuple[bool, str]:
    """Whether the outputs are within the parity tolerance, and the figures.

    ``image_px`` is the model input's width, which scales normalised boxes;
    ``score_floor`` the lowest detection score that counts (default
    SCORE_FLOOR, for ball candidates)."""
    if len(candidate) != len(reference):
        return False, f"{len(candidate)} outputs, expected {len(reference)}"
    got_all = [np.asarray(x, dtype=np.float64) for x in candidate]
    want_all = [np.asarray(x, dtype=np.float64) for x in reference]
    for i, (got, want) in enumerate(zip(got_all, want_all, strict=True)):
        if got.shape != want.shape:
            return False, f"output {i} shape {got.shape}, expected {want.shape}"
        if not np.isfinite(got).all():
            return False, f"output {i} is not finite"
    detections = _detections(want_all, image_px)
    if detections is not None:
        return _candidates_agree(
            detections,
            _detections(got_all, image_px) or [],
            SCORE_FLOOR if score_floor is None else score_floor,
        )
    notes = []
    for i, (got, want) in enumerate(zip(got_all, want_all, strict=True)):
        if want.size and want.min() >= 0.0 and want.max() <= 1.0:
            ok, note = _scores_agree(got, want)
        else:
            ok, note = _values_agree(got, want)
        notes.append(f"output {i}: {note}")
        if not ok:
            return False, "; ".join(notes)
    return True, "; ".join(notes)


def _detections(outputs: list[np.ndarray], image_px: int) -> list[tuple] | None:
    """``(cx, cy, score, size)`` per row of a detection output; ``None`` when the
    outputs are not detections."""
    if len(outputs) == 1 and outputs[0].ndim == 3 and outputs[0].shape[-1] == 6:
        rows = outputs[0].reshape(-1, 6)
        classes = rows[:, 5]
        if np.all(classes == np.round(classes)) and np.all(classes >= 0):
            # x1 y1 x2 y2 score class
            cx, cy = (rows[:, 0] + rows[:, 2]) / 2, (rows[:, 1] + rows[:, 3]) / 2
            size = np.maximum(rows[:, 2] - rows[:, 0], rows[:, 3] - rows[:, 1])
            score = rows[:, 4]
        else:
            # cx cy w h aux score
            cx, cy = rows[:, 0], rows[:, 1]
            size = np.maximum(rows[:, 2], rows[:, 3])
            score = rows[:, 5]
    elif (
        len(outputs) == 2
        and outputs[0].ndim == 3
        and outputs[0].shape[-1] == 4
        and outputs[1].shape[:-1] == outputs[0].shape[:-1]
    ):
        # Normalised centre/size boxes and per-class logits.
        boxes = outputs[0].reshape(-1, 4) * image_px
        logits = outputs[1].reshape(len(boxes), -1)
        cx, cy = boxes[:, 0], boxes[:, 1]
        size = np.maximum(boxes[:, 2], boxes[:, 3])
        score = 1.0 / (1.0 + np.exp(-logits.max(axis=1)))
    else:
        return None
    return list(zip(cx, cy, score, size, strict=True))


def _candidates_agree(
    want: list[tuple], got: list[tuple], floor: float
) -> tuple[bool, str]:
    def unmatched(rows: list[tuple], others: list[tuple]) -> int:
        if not others:
            return sum(1 for r in rows if r[2] >= floor)
        other = np.asarray(others)
        missing = 0
        for cx, cy, score, size in rows:
            if score < floor:
                continue
            near = (
                (np.hypot(other[:, 0] - cx, other[:, 1] - cy) <= BOX_PX)
                & (np.abs(other[:, 2] - score) <= SCORE_TOLERANCE)
                & (np.abs(other[:, 3] - size) <= BOX_PX)
            )
            missing += int(not near.any())
        return missing

    lost, extra = unmatched(want, got), unmatched(got, want)
    kept = sum(1 for r in want if r[2] >= floor)
    best_moved = False
    if kept and got:
        ranked = sorted(want, key=lambda r: -r[2])
        top = max(got, key=lambda r: r[2])
        close_second = (
            len(ranked) > 1 and ranked[0][2] - ranked[1][2] <= SCORE_TOLERANCE
        )
        far = np.hypot(top[0] - ranked[0][0], top[1] - ranked[0][1]) > BOX_PX
        best_moved = far and not close_second
    ok = lost == 0 and extra == 0 and not best_moved
    note = f"{kept} candidates, {lost} lost, {extra} extra"
    return ok, note + (", best moved" if best_moved else "")


def _scores_agree(got: np.ndarray, want: np.ndarray) -> tuple[bool, str]:
    seen = np.maximum(got, want) >= SAVE_FLOOR
    worst = float(np.abs(got - want)[seen].max()) if seen.any() else 0.0
    return worst <= SCORE_TOLERANCE, f"largest score change {worst:.4f}"


def _values_agree(got: np.ndarray, want: np.ndarray) -> tuple[bool, str]:
    diff = np.abs(got - want)
    scale = np.abs(want)
    mean_limit = max(MEAN_TOLERANCE * float(scale.mean()), TOLERANCE_FLOOR)
    tail_limit = max(
        TAIL_TOLERANCE * float(np.percentile(scale, TAIL_PERCENTILE)),
        TOLERANCE_FLOOR,
    )
    mean = float(diff.mean())
    tail = float(np.percentile(diff, TAIL_PERCENTILE))
    ok = mean <= mean_limit and tail <= tail_limit
    return ok, f"mean {mean:.4g}/{mean_limit:.4g}, tail {tail:.4g}/{tail_limit:.4g}"


# ---------------------------------------------------------------------------
# Where it lives, and whether it may be used
# ---------------------------------------------------------------------------


def runtimes_root() -> Path:
    return (
        Path(os.environ.get("ProgramData", r"C:\ProgramData"))
        / "SoccerCam"
        / "runtimes"
    )


def addon_dir() -> Path:
    return runtimes_root() / f"openvino-{VERSION}"


def state_path() -> Path:
    return runtimes_root() / "openvino-state.json"


def intel_gpu() -> dict | None:
    """The first Intel graphics adapter DirectX reports, if any."""
    for adapter in runtime_select.directx_adapters():
        if (
            adapter["vendor_id"] == runtime_select.INTEL_VENDOR
            and not adapter["software"]
        ):
            return adapter
    return None


def nvidia_first() -> bool:
    """NVIDIA keeps first place: CUDA was chosen, or an NVIDIA adapter exists."""
    chosen = runtime_select.selection()
    if chosen is not None and chosen.build == "cuda":
        return True
    return any(
        a["vendor_id"] == runtime_select.NVIDIA_VENDOR
        for a in runtime_select.directx_adapters()
    )


def read_state() -> dict:
    try:
        data = json.loads(state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_state(state: dict) -> None:
    path = state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _qualification_key(adapter: dict) -> str:
    return f"{VERSION}|{adapter['name']}|{adapter.get('driver_version')}"


# ---------------------------------------------------------------------------
# Download and unpack
# ---------------------------------------------------------------------------


def _wanted(name: str) -> bool:
    if not name.startswith("openvino/") or name.endswith("/"):
        return False
    if name.startswith(LEAVE_OUT):
        return False
    if name.startswith("openvino/libs/"):
        base = name.rsplit("/", 1)[-1].lower()
        if base.endswith(".lib") or any(part in base for part in LEAVE_OUT_LIBS):
            return False
    return True


def _restrict_to_administrators(folder: Path) -> None:
    """Administrators and SYSTEM may change the folder; other users may read it.

    Set on the folder alone: its files inherit it. Skipped when not running as an
    administrator (a run from source), which could not replace the folder later;
    the per-file hashes are still checked before every use."""
    if sys.platform != "win32":
        return
    if not ctypes.windll.shell32.IsUserAnAdmin():
        logger.info("OpenVINO add-on: not an administrator; folder rights unchanged")
        return
    subprocess.run(
        [
            "icacls",
            str(folder),
            "/inheritance:r",
            "/grant:r",
            "*S-1-5-32-544:(OI)(CI)F",
            "*S-1-5-18:(OI)(CI)F",
            "*S-1-5-32-545:(OI)(CI)RX",
            "/Q",
        ],
        check=True,
        capture_output=True,
        timeout=300,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def install(fetch: Callable[[], bytes] | None = None) -> Path:
    """Download, check and unpack the pinned wheel; return the add-on folder.

    ``fetch`` returns the wheel's bytes (tests pass their own)."""
    data = (fetch or download)()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise ValueError(f"OpenVINO wheel SHA-256 {digest} is not the pinned {SHA256}")
    target = addon_dir()
    staging = Path(tempfile.mkdtemp(prefix=".openvino-", dir=_ensure(runtimes_root())))
    try:
        hashes: dict[str, str] = {}
        with zipfile.ZipFile(io.BytesIO(data)) as wheel:
            for name in wheel.namelist():
                if _wanted(name):
                    wheel.extract(name, staging)
                    hashes[name] = hashlib.sha256(wheel.read(name)).hexdigest()
        for required in ("openvino/__init__.py", "openvino/libs/openvino.dll"):
            if required not in hashes and sys.platform == "win32":
                raise ValueError(f"the OpenVINO wheel has no {required}")
        (staging / "MANIFEST.json").write_text(
            json.dumps({"url": URL, "sha256": SHA256, "files": hashes}, indent=1),
            encoding="utf-8",
        )
        _restrict_to_administrators(staging)
        if target.exists():
            shutil.rmtree(target)
        os.replace(staging, target)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return target


def _ensure(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    return folder


class Interrupted(Exception):
    """A game started: stop and try again when the computer is idle."""


def download(busy: Callable[[], bool] = lambda: False) -> bytes:
    """The wheel's bytes, read in pieces; stops as soon as a game starts."""
    parts = []
    with urllib.request.urlopen(URL, timeout=120) as response:
        while chunk := response.read(1 << 20):
            if busy():
                raise Interrupted("a game started during the download")
            parts.append(chunk)
    return b"".join(parts)


def verify(folder: Path | None = None) -> str | None:
    """``None`` when every unpacked file matches its recorded hash, else why not."""
    folder = folder or addon_dir()
    try:
        manifest = json.loads((folder / "MANIFEST.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "not installed"
    if manifest.get("sha256") != SHA256:
        return "installed from a different wheel"
    for name, digest in manifest.get("files", {}).items():
        path = folder / name
        try:
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    return f"{name} changed since it was installed"
        except OSError:
            return f"{name} is missing"
    return None


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------


class _AddonFinder(importlib.abc.MetaPathFinder):
    """Import ``openvino`` from the add-on folder; never ``openvino_telemetry``."""

    def __init__(self, folder: Path):
        self.folder = str(folder)

    def find_spec(self, fullname, path, target=None):
        if fullname == "openvino_telemetry" or fullname.startswith(
            "openvino_telemetry."
        ):
            raise ModuleNotFoundError(f"{fullname} is not installed", name=fullname)
        if fullname == "openvino":
            return importlib.machinery.PathFinder.find_spec(fullname, [self.folder])
        return None


_import_lock = threading.Lock()


def import_openvino(folder: Path | None = None) -> Any:
    with _import_lock:
        if "openvino" not in sys.modules:
            sys.meta_path.insert(0, _AddonFinder(folder or addon_dir()))
        return importlib.import_module("openvino")


# ---------------------------------------------------------------------------
# The session
# ---------------------------------------------------------------------------

_TYPES = {
    "f32": "tensor(float)",
    "f16": "tensor(float16)",
    "i64": "tensor(int64)",
    "i32": "tensor(int32)",
    "u8": "tensor(uint8)",
    "boolean": "tensor(bool)",
}


class _Arg:
    """An input or output description with ONNX Runtime's attribute names."""

    def __init__(self, port: Any):
        self.name = port.get_any_name()
        shape = port.get_partial_shape()
        self.shape = (
            [d.get_length() if d.is_static else None for d in shape]
            if shape.rank.is_static
            else None
        )
        self.type = _TYPES.get(port.get_element_type().get_type_name(), "tensor(float)")


class _Meta:
    def __init__(self, custom: dict[str, str]):
        self.custom_metadata_map = custom


class OpenVinoSession:
    """A compiled OpenVINO model behind the session interface."""

    def __init__(self, compiled: Any, metadata: dict[str, str], device_name: str):
        self._compiled = compiled
        self._request = compiled.create_infer_request()
        self._inputs = [_Arg(p) for p in compiled.inputs]
        self._outputs = [_Arg(p) for p in compiled.outputs]
        self._metadata = metadata
        self.device_name = device_name

    def get_inputs(self) -> list[_Arg]:
        return self._inputs

    def get_outputs(self) -> list[_Arg]:
        return self._outputs

    def get_modelmeta(self) -> _Meta:
        return _Meta(self._metadata)

    on_gpu = True

    def get_providers(self) -> list[str]:
        return ["OpenVINO"]

    def get_provider_options(self) -> dict[str, dict[str, str]]:
        return {"OpenVINO": {"device": self.device_name, "version": VERSION}}

    def run(self, output_names, input_feed: dict, *_args: Any) -> list[np.ndarray]:
        result = self._request.infer(
            {name: np.ascontiguousarray(value) for name, value in input_feed.items()},
            share_inputs=False,
        )
        by_name = {
            port.get_any_name(): np.array(value) for port, value in result.items()
        }
        names = output_names or [o.name for o in self._outputs]
        return [by_name[name] for name in names]


def _metadata(model: Path | bytes) -> dict[str, str]:
    """The ONNX model's metadata, read with ONNX Runtime on the CPU (OpenVINO does
    not keep it). Runs once per opened model."""
    from video_grouper.inference.ball_detector import create_session

    session = create_session(model, use_gpu=False)
    return dict(session.get_modelmeta().custom_metadata_map or {})


def open_openvino(model: Path | bytes) -> OpenVinoSession:
    ov = import_openvino()
    core = ov.Core()
    data = model if isinstance(model, bytes) else Path(model).read_bytes()
    compiled = core.compile_model(core.read_model(data, b""), DEVICE)
    name = str(core.get_property(DEVICE, "FULL_DEVICE_NAME"))
    return OpenVinoSession(compiled, _metadata(model), name)


class FallbackSession:
    """OpenVINO first; on a failure or a failed spot check, the default runtime.

    The fallback is opened when first needed and the failed call is repeated on it,
    so the frame is processed once, by the runtime that worked."""

    def __init__(
        self, primary: OpenVinoSession | None, open_fallback: Callable[[], Any]
    ):
        self._primary = primary
        self._open_fallback = open_fallback
        self._fallback: Any = None
        self.fallback_reason: str | None = None
        # Set by the detector: outputs -> (cx, cy, score, size) candidates, so
        # checks compare what the detector keeps, not raw rows.
        self.parity_decoder: Callable[[list], list[tuple]] | None = None
        self._runs = 0
        self._lock = threading.Lock()

    def _active(self) -> Any:
        return self._primary if self._primary is not None else self._fallback

    def _switch(self, reason: str) -> Any:
        logger.warning("OpenVINO: using the default runtime for this game: %s", reason)
        self.fallback_reason = reason
        self._primary = None
        if self._fallback is None:
            self._fallback = self._open_fallback()
        return self._fallback

    def _reference(self) -> Any:
        if self._fallback is None:
            self._fallback = self._open_fallback()
        return self._fallback

    def get_inputs(self):
        return self._active().get_inputs()

    def get_outputs(self):
        return self._active().get_outputs()

    def get_modelmeta(self):
        return self._active().get_modelmeta()

    def get_providers(self) -> list[str]:
        return list(self._active().get_providers())

    def get_provider_options(self) -> dict:
        return dict(self._active().get_provider_options())

    @property
    def on_gpu(self) -> bool:
        from video_grouper.inference.ball_detector import runs_on_gpu

        return runs_on_gpu(self._active())

    def run(self, output_names, input_feed: dict, *args: Any) -> list[Any]:
        with self._lock:
            if self._primary is None:
                return self._fallback.run(output_names, input_feed, *args)
            try:
                result = self._primary.run(output_names, input_feed, *args)
            except Exception as exc:  # noqa: BLE001 -- any failure falls back
                fallback = self._switch(f"{type(exc).__name__}: {exc}")
                return fallback.run(output_names, input_feed, *args)
            self._runs += 1
            if self._runs == 1 or self._runs % SPOT_CHECK_EVERY == 0:
                reference = self._reference().run(output_names, input_feed, *args)
                if self.parity_decoder is not None:
                    ok, detail = _candidates_agree(
                        list(self.parity_decoder(reference)),
                        list(self.parity_decoder(result)),
                        SCORE_FLOOR,
                    )
                else:
                    ok, detail = outputs_agree(result, reference, _width(input_feed))
                if not ok:
                    self._switch(f"spot check at call {self._runs} failed: {detail}")
                    return reference
            return result

    def execution(self, use_gpu: bool) -> dict:
        """The detection report's execution record."""
        if self._primary is None:
            from video_grouper.inference.ball_detector import execution_status

            status = execution_status(self._fallback, use_gpu)
            status["runtime"]["fallback_reason"] = self.fallback_reason
            return status
        ov = sys.modules.get("openvino")
        return {
            "providers": ["OpenVINO"],
            "requested_gpu": ["OpenVINO"] if use_gpu else [],
            "gpu_fallback": False,
            "runtime": {
                "name": "openvino",
                "build": "add-on",
                "version": getattr(ov, "__version__", VERSION),
                "provider": "OpenVINO",
                "device": self._primary.device_name,
                "selected_because": "qualified for this graphics driver",
                "fallback_reason": None,
            },
        }


# ---------------------------------------------------------------------------
# The runtime
# ---------------------------------------------------------------------------


class OpenVinoRuntime:
    """Registered ahead of ONNX Runtime; available only once qualified here."""

    name = "openvino"

    def __init__(self) -> None:
        self.enabled = True
        self._usable: bool | None = None
        self.reason = "not checked"

    def available(self) -> bool:
        if not self.enabled:
            self.reason = "turned off in the settings"
            return False
        if self._usable is None:
            self._usable, self.reason = usable_here()
        return self._usable

    def refresh(self) -> None:
        self._usable = None

    def open(self, model, *, use_gpu=True, options=None, **hints):
        """Ball models on OpenVINO; everything else, and CPU runs, on the default
        runtime. The person model stays there: at fp16 its boxes near the 0.30
        threshold move beyond the tolerance (EXP-DEV-12)."""
        from video_grouper.inference.model_runtime import OnnxRuntime

        def fallback():
            return OnnxRuntime().open(model, use_gpu=use_gpu, options=options, **hints)

        if not use_gpu or hints.get("role") not in BALL_ROLES:
            return fallback()
        try:
            primary = open_openvino(model)
        except Exception as exc:  # noqa: BLE001 -- failed load falls back
            session = FallbackSession(None, fallback)
            session._switch(f"could not open the model: {type(exc).__name__}: {exc}")
            return session
        return FallbackSession(primary, fallback)

    # Placement is an ONNX Runtime profiling feature; OpenVINO has none.
    def placement_options(self):
        return None

    def discard_placement(self, options) -> None:
        return None

    def measure_placement(self, session):
        return None

    def execution(self, session, use_gpu, placement=None) -> dict:
        if isinstance(session, FallbackSession):
            return session.execution(use_gpu)
        from video_grouper.inference.ball_detector import execution_status

        return execution_status(session, use_gpu, placement)

    def device_identity(self, session, placement):
        return None


def usable_here() -> tuple[bool, str]:
    """Whether OpenVINO is installed, unchanged and qualified for this driver."""
    if sys.platform != "win32":
        return False, "Windows only"
    if nvidia_first():
        return False, "an NVIDIA card is used first"
    adapter = intel_gpu()
    if adapter is None:
        return False, "no Intel graphics chip"
    problem = verify()
    if problem is not None:
        return False, problem
    record = read_state().get("qualified", {}).get(_qualification_key(adapter))
    if not record or not record.get("ok"):
        return False, "not qualified for this graphics driver"
    return True, f"qualified on {adapter['name']} driver {adapter['driver_version']}"


# ---------------------------------------------------------------------------
# Qualification (in a child process) and the background preparation
# ---------------------------------------------------------------------------

_QUALIFY_INPUTS = 4
_SPEED_RUNS = 5


def qualification_model() -> Path | None:
    """The bundled person model, used for the load, parity and speed checks."""
    from video_grouper.inference.phase_detector import resolve_person_model

    try:
        path = resolve_person_model(None)
    except Exception:  # noqa: BLE001
        return None
    return Path(path) if path else None


def _inputs(session: Any, count: int) -> list[dict]:
    """Deterministic smooth test images shaped for the model's first input."""
    arg = session.get_inputs()[0]
    shape = [d if isinstance(d, int) and d > 0 else 1 for d in arg.shape]
    if len(shape) == 4 and shape[2] == 1 and shape[3] == 1:
        shape[2] = shape[3] = 640
    grid = np.indices(shape[1:], dtype=np.float32).sum(axis=0)
    feeds = []
    for i in range(count):
        image = (np.sin(grid / (7.0 + 3 * i)) + 1.0) / 2.0
        feeds.append({arg.name: np.broadcast_to(image, shape).astype(np.float32)})
    return feeds


def _width(feed: dict) -> int:
    """The first input's width, which scales normalised boxes."""
    first = next(iter(feed.values()), None)
    shape = getattr(first, "shape", ())
    return int(shape[-1]) if shape else 1


def qualify(out: str | None) -> int:
    """Child-process entry: load test, parity and speed against the default runtime."""
    result: dict = {"version": VERSION}
    try:
        runtime_select.select_onnx_runtime()
        model = qualification_model()
        if model is None:
            raise RuntimeError("no bundled model to test with")
        from video_grouper.inference.ball_detector import create_session

        reference = create_session(model, use_gpu=True)
        candidate = open_openvino(model)
        feeds = _inputs(reference, _QUALIFY_INPUTS)
        worst = []
        for feed in feeds:
            ok, detail = outputs_agree(
                candidate.run(None, feed),
                reference.run(None, feed),
                _width(feed),
                PERSON_SCORE_FLOOR,
            )
            worst.append(detail)
            if not ok:
                raise ValueError(f"outputs differ: {detail}")

        def median_ms(session: Any) -> float:
            session.run(None, feeds[0])
            times = []
            for _ in range(_SPEED_RUNS):
                start = time.perf_counter()
                session.run(None, feeds[0])
                times.append((time.perf_counter() - start) * 1000)
            return float(np.median(times))

        default_ms = median_ms(reference)
        openvino_ms = median_ms(candidate)
        result.update(
            device=candidate.device_name,
            default_runtime=reference.get_providers()[0],
            default_ms=round(default_ms, 1),
            openvino_ms=round(openvino_ms, 1),
            parity=worst[-1],
        )
        if default_ms < openvino_ms * MIN_SPEEDUP:
            raise ValueError(
                f"not faster: {openvino_ms:.0f} ms against {default_ms:.0f} ms"
            )
        result["ok"] = True
    except Exception as exc:  # noqa: BLE001
        result.update(ok=False, error=f"{type(exc).__name__}: {exc}")
    text = json.dumps(result, indent=2)
    if out:
        Path(out).write_text(text, encoding="utf-8")
    elif sys.stdout is not None:
        print(text, flush=True)
    return 0 if result.get("ok") else 1


def _qualify_command(out: str) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, QUALIFY_ARG, out]
    return [
        sys.executable,
        "-m",
        "video_grouper.inference.openvino_runtime",
        QUALIFY_ARG,
        out,
    ]


def run_qualification(busy: Callable[[], bool]) -> dict:
    """Run :func:`qualify` in a child process; stop it if a game starts."""
    with tempfile.TemporaryDirectory(prefix="soccer-cam-openvino-") as folder:
        out = Path(folder) / "result.json"
        child = subprocess.Popen(
            _qualify_command(str(out)),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        deadline = time.monotonic() + QUALIFY_TIMEOUT_S
        while child.poll() is None:
            if busy():
                child.kill()
                child.wait()
                return {"ok": False, "error": "stopped: a game started", "retry": True}
            if time.monotonic() > deadline:
                child.kill()
                child.wait()
                return {"ok": False, "error": f"did not finish in {QUALIFY_TIMEOUT_S}s"}
            time.sleep(1)
        try:
            return json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {
                "ok": False,
                "error": f"exited with code {child.returncode} and no result",
            }


def prepare(busy: Callable[[], bool], wait: Callable[[float], bool]) -> str:
    """Install and qualify OpenVINO if this computer can use it. Never while a
    game is processing: waits with ``wait(seconds)`` (which returns True to stop).
    Returns what happened, for the log."""
    if sys.platform != "win32":
        return "Windows only"
    if nvidia_first():
        return "an NVIDIA card is used first"
    adapter = intel_gpu()
    if adapter is None:
        return "no Intel graphics chip"
    key = _qualification_key(adapter)
    state = read_state()
    previous = state.get("qualified", {}).get(key)
    if previous is not None and verify() is None:
        return (
            "qualified" if previous.get("ok") else f"not used: {previous.get('error')}"
        )

    def idle() -> bool:
        while busy():
            if wait(30):
                return False
        return True

    while verify() is not None:
        if not idle():
            return "stopped"
        try:
            install(lambda: download(busy))
        except Interrupted:
            continue  # a game started: wait for it, then download again
        except Exception as exc:  # noqa: BLE001 -- offline, bad hash, disk...
            return f"not installed: {type(exc).__name__}: {exc}"
        problem = verify()
        if problem is not None:
            return f"not installed: the unpacked files do not check out ({problem})"
    while True:
        if not idle():
            return "stopped"
        result = run_qualification(busy)
        if not result.pop("retry", False):
            break
    result["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if (
        result.get("ok") is False
        and "error" in result
        and "not faster" not in result["error"]
    ):
        # A failure that may be temporary is retried at the next service start.
        _write_state({**state, "last_failure": {key: result}})
        return f"not used: {result['error']}"
    state.setdefault("qualified", {})[key] = result
    state.get("last_failure", {}).pop(key, None)
    _write_state(state)
    return "qualified" if result.get("ok") else f"not used: {result.get('error')}"


def start(enabled: bool) -> OpenVinoRuntime | None:
    """At service start: register the runtime ahead of ONNX Runtime and prepare it
    in the background. Does nothing outside Windows."""
    if sys.platform != "win32":
        return None
    from video_grouper.inference import model_runtime

    runtime = OpenVinoRuntime()
    runtime.enabled = enabled
    model_runtime.register_runtime(runtime)
    if not enabled:
        logger.info("OpenVINO add-on: turned off in the settings")
        return runtime
    stop = threading.Event()

    def work() -> None:
        try:
            outcome = prepare(busy=model_runtime.busy, wait=stop.wait)
        except Exception as exc:  # noqa: BLE001 -- never disturbs the service
            outcome = f"failed: {type(exc).__name__}: {exc}"
        logger.info("OpenVINO add-on: %s", outcome)
        runtime.refresh()

    threading.Thread(target=work, daemon=True, name="openvino-addon").start()
    return runtime


def command(argv: list[str]) -> int:
    """Entry for the service executable's ``--qualify-openvino <file>``; never raises
    (the windowed service would wait on an error dialog)."""
    try:
        return qualify(argv[1] if len(argv) > 1 else None)
    except Exception:  # noqa: BLE001
        return 2


if __name__ == "__main__" and sys.argv[1:2] == [QUALIFY_ARG]:
    from video_grouper.inference import openvino_runtime as _package

    sys.exit(_package.command(sys.argv[1:]))
