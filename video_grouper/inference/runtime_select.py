"""Choose which ONNX Runtime build this process imports, before anything imports it.

The installed Windows service carries two builds of ONNX Runtime. Both are imported as
``onnxruntime`` (and both ship ``onnxruntime_providers_shared.dll``), so a
process can use only one of them:

- the CUDA build (the default package), for NVIDIA graphics cards;
- the DirectML build, in ``runtimes/directml`` beside the bundle, for any
  DirectX 12 graphics chip (Intel, AMD, and NVIDIA cards CUDA cannot use).

:func:`select_onnx_runtime` runs once at startup. Without an NVIDIA card, or when
a short test in a child process shows that CUDA cannot run a model on it, it
points ``import onnxruntime`` at the DirectML build. Otherwise the CUDA build is
imported exactly as before. Either build falls back to the CPU on its own. The
choice and its reason go into every detection report (:func:`selection`).

Source checkouts have no DirectML folder unless ``SOCCERCAM_DIRECTML_RUNTIME``
names one, so development and worker machines keep their installed package.

This module must not import ``onnxruntime`` at module level.
"""

import base64
import ctypes
import importlib.abc
import importlib.machinery
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType

logger = logging.getLogger(__name__)

ENV_DIRECTML = "SOCCERCAM_DIRECTML_RUNTIME"
PROBE_ARG = "--probe-cuda-runtime"
PROBE_TIMEOUT_S = 90
PACKAGE = "onnxruntime"

# A one-node model (a 1x1 convolution on an 8x8 three-channel image, weights 0.5),
# small enough to keep inline. A convolution needs cuDNN, whose absence or
# incompatibility is the usual reason CUDA fails on an otherwise working card.
_PROBE_MODEL = base64.b64decode(
    "CAgSCnNvY2Nlci1jYW06bwoPCgF4CgF3EgF5IgRDb252EgVwcm9iZSobCAEIAwgBCAEQAUIBd0oMAAAAPwAA"
    "AD8AAAA/WhsKAXgSFgoUCAESEAoCCAEKAggDCgIICAoCCAhiGwoBeRIWChQIARIQCgIIAQoCCAEKAggICgII"
    "CEIECgAQEQ=="
)


@dataclass(frozen=True)
class Selection:
    """Which build this process imports and why."""

    build: str  # "cuda", "directml" or "installed" (a source checkout's package)
    reason: str
    path: str | None = None  # folder the DirectML build was loaded from

    def as_dict(self) -> dict:
        return asdict(self)


_lock = threading.Lock()
_selection: Selection | None = None


def selection() -> Selection | None:
    """The choice made by :func:`select_onnx_runtime`, or ``None`` before it ran."""
    return _selection


def _windows() -> bool:
    return sys.platform == "win32"


def directml_folder() -> Path | None:
    """The bundled DirectML build's folder (the one holding ``onnxruntime/``).
    Windows only: the build is a Windows binary."""
    if not _windows():
        return None
    configured = os.environ.get(ENV_DIRECTML)
    if configured:
        folder = Path(configured)
    else:
        bundle = getattr(sys, "_MEIPASS", None)
        if bundle is None:
            return None
        folder = Path(bundle) / "runtimes" / "directml"
    return folder if (folder / PACKAGE / "__init__.py").is_file() else None


NVIDIA_COUNT_TIMEOUT_S = 15


def nvidia_device_count() -> int:
    """NVIDIA devices the installed driver reports: 0 without a driver, -1 when
    the driver did not answer in time (a child-process test then decides)."""
    if sys.platform != "win32":
        return 0
    answer: list[int] = []
    worker = threading.Thread(
        target=lambda: answer.append(_count_nvidia()), daemon=True, name="nvidia-count"
    )
    worker.start()
    worker.join(NVIDIA_COUNT_TIMEOUT_S)
    return answer[0] if answer else -1


def _count_nvidia() -> int:
    try:
        cuda = ctypes.WinDLL("nvcuda.dll")
    except OSError:
        return 0
    count = ctypes.c_int(0)
    try:
        if cuda.cuInit(0) != 0 or cuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return 0
    except (AttributeError, OSError):
        return 0
    return count.value


def _write(result: dict, out: str | None) -> None:
    """Write ``result`` as JSON to ``out``, or print it. The installed service is
    a windowed program with no console, so its callers pass a file."""
    text = json.dumps(result, indent=2)
    if out:
        Path(out).write_text(text, encoding="utf-8")
    elif sys.stdout is not None:
        print(text, flush=True)


def probe_cuda(out: str | None = None) -> int:
    """Child-process entry: exit 0 when the CUDA build runs a model on the GPU.

    Writes the providers used, or the error, as JSON for the parent's log."""
    try:
        import numpy as np
        import onnxruntime as ort

        from video_grouper.inference.ort_cuda import create_ort_session
        from video_grouper.inference.ort_privacy import disable_ort_telemetry

        disable_ort_telemetry(ort)
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        session = create_ort_session(ort, _PROBE_MODEL, providers=providers)
        result = session.run(None, {"x": np.ones((1, 3, 8, 8), np.float32)})[0]
        active = list(session.get_providers())
        ok = (
            active[:1] == ["CUDAExecutionProvider"]
            and abs(float(result.max()) - 1.5) < 1e-3
        )
        _write({"providers": active, "ok": ok}, out)
        return 0 if ok else 1
    except Exception as exc:  # noqa: BLE001 -- any failure means "not CUDA"
        _write({"error": f"{type(exc).__name__}: {exc}"}, out)
        return 1


def _probe_command(out: str) -> list[str]:
    if getattr(sys, "frozen", False):
        # The service executable handles the flag before anything else.
        return [sys.executable, PROBE_ARG, out]
    module = "video_grouper.inference.runtime_select"
    return [sys.executable, "-m", module, PROBE_ARG, out]


def cuda_runs() -> tuple[bool, str]:
    """Test the CUDA build in a child process, so a failure leaves this process
    free to import the DirectML build instead."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with tempfile.TemporaryDirectory(prefix="soccer-cam-cuda-test-") as folder:
        out = str(Path(folder) / "result.json")
        try:
            done = subprocess.run(
                _probe_command(out),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=PROBE_TIMEOUT_S,
                check=False,
                creationflags=flags,
            )
        except subprocess.TimeoutExpired:
            return False, f"the CUDA test did not finish in {PROBE_TIMEOUT_S}s"
        except OSError as exc:
            return False, f"the CUDA test could not start: {exc}"
        try:
            detail = " ".join(Path(out).read_text(encoding="utf-8").split())
        except OSError:
            detail = f"the CUDA test exited with code {done.returncode} and no result"
    return done.returncode == 0, detail


class _BuildFinder(importlib.abc.MetaPathFinder):
    """Resolve ``onnxruntime`` and its submodules from one folder, ahead of the
    bundle's own importer."""

    def __init__(self, folder: Path):
        self.folder = str(folder)

    def find_spec(self, fullname, path, target=None):
        if fullname != PACKAGE and not fullname.startswith(PACKAGE + "."):
            return None
        if fullname == PACKAGE:
            spec = importlib.machinery.PathFinder.find_spec(fullname, [self.folder])
            if spec is None:
                # Never fall through to the other build: the report would be wrong.
                raise ImportError(
                    f"the DirectML build is missing from {self.folder}", name=fullname
                )
            return spec
        parent = sys.modules.get(fullname.rpartition(".")[0])
        search = list(getattr(parent, "__path__", None) or [])
        if not search:
            return None
        return importlib.machinery.PathFinder.find_spec(fullname, search)


def _use_directml(folder: Path) -> None:
    sys.meta_path.insert(0, _BuildFinder(folder))


def select_onnx_runtime() -> Selection:
    """Choose the build once per process; later calls return the first choice."""
    global _selection
    with _lock:
        if _selection is not None:
            return _selection
        _selection = _choose()
        log = logger.warning if "could not" in _selection.reason else logger.info
        log(
            "ONNX Runtime: using the %s build (%s)", _selection.build, _selection.reason
        )
        return _selection


def adopt(choice: Selection) -> None:
    """Use the choice the parent process made, instead of choosing again."""
    global _selection
    with _lock:
        if _selection is None:
            if choice.build == "directml" and choice.path:
                _use_directml(Path(choice.path))
            _selection = choice


def loaded_build(module: ModuleType | None = None) -> str:
    """Which build the imported ``onnxruntime`` really is, from where it loaded."""
    module = module or sys.modules.get(PACKAGE)
    where = Path(getattr(module, "__file__", None) or "").resolve().parent.parent
    folder = directml_folder()
    if folder is not None and where == folder.resolve():
        return "directml"
    chosen = _selection
    if chosen is not None and chosen.build == "cuda":
        return "cuda"
    return "installed"


def _choose() -> Selection:
    folder = directml_folder()
    if folder is None:
        return Selection("installed", "no bundled DirectML build")
    loaded: ModuleType | None = sys.modules.get(PACKAGE)
    if loaded is not None:
        # Too late to choose: keep what is loaded and say which it is.
        where = str(Path(getattr(loaded, "__file__", None) or "").parent.parent)
        return Selection(
            loaded_build(loaded), "already imported before the choice", where
        )
    devices = nvidia_device_count()
    if devices == 0:
        _use_directml(folder)
        return Selection("directml", "no NVIDIA graphics card", str(folder))
    ok, detail = cuda_runs()
    if ok:
        return Selection("cuda", "CUDA ran a test model on an NVIDIA card")
    if "did not finish" in detail:
        # A slow first start is not a broken card: keep today's CUDA path.
        return Selection("cuda", f"kept CUDA: {detail}")
    _use_directml(folder)
    return Selection(
        "directml", f"CUDA could not run a test model: {detail}", str(folder)
    )


# ---------------------------------------------------------------------------
# Device names for the report. Best-effort: None when unknown.
# ---------------------------------------------------------------------------


class _GUID(ctypes.Structure):
    _fields_ = [
        ("data1", ctypes.c_uint32),
        ("data2", ctypes.c_uint16),
        ("data3", ctypes.c_uint16),
        ("data4", ctypes.c_ubyte * 8),
    ]


class _AdapterDesc1(ctypes.Structure):
    _fields_ = [
        ("description", ctypes.c_wchar * 128),
        ("vendor_id", ctypes.c_uint),
        ("device_id", ctypes.c_uint),
        ("subsys_id", ctypes.c_uint),
        ("revision", ctypes.c_uint),
        ("dedicated_video_memory", ctypes.c_size_t),
        ("dedicated_system_memory", ctypes.c_size_t),
        ("shared_system_memory", ctypes.c_size_t),
        ("luid", ctypes.c_int64),
        ("flags", ctypes.c_uint),
    ]


_IID_IDXGI_FACTORY1 = "770aae78-f26f-4dba-a829-253c83d1b387"
_ENUM_ADAPTERS1 = 12  # IDXGIFactory1 vtable slots
_GET_DESC1 = 10  # IDXGIAdapter1
_RELEASE = 2


def _com_call(obj: ctypes.c_void_p, slot: int, *argtypes):
    table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    prototype = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)
    return prototype(table[slot])


_CHECK_INTERFACE_SUPPORT = 9  # IDXGIAdapter
_IID_IDXGI_DEVICE = "54ec77fa-1377-44e6-8c32-88fd5f44c84c"
_SOFTWARE_ADAPTER = 2  # DXGI_ADAPTER_FLAG_SOFTWARE
INTEL_VENDOR = 0x8086
NVIDIA_VENDOR = 0x10DE


def _guid(text: str) -> _GUID:
    value = _GUID()
    ctypes.memmove(ctypes.byref(value), uuid.UUID(text).bytes_le, 16)
    return value


def _driver_version(adapter: ctypes.c_void_p) -> str | None:
    version = ctypes.c_int64()
    check = _com_call(
        adapter,
        _CHECK_INTERFACE_SUPPORT,
        ctypes.POINTER(_GUID),
        ctypes.POINTER(ctypes.c_int64),
    )
    if check(adapter, ctypes.byref(_guid(_IID_IDXGI_DEVICE)), ctypes.byref(version)):
        return None
    v = version.value
    return ".".join(str((v >> shift) & 0xFFFF) for shift in (48, 32, 16, 0))


def directx_adapters() -> list[dict]:
    """The computer's DirectX adapters in DirectX's order: index, name, vendor id,
    driver version and whether it is a software adapter. Empty when unknown."""
    if sys.platform != "win32":
        return []
    found: list[dict] = []
    try:
        iid = _guid(_IID_IDXGI_FACTORY1)
        factory = ctypes.c_void_p()
        if ctypes.windll.dxgi.CreateDXGIFactory1(
            ctypes.byref(iid), ctypes.byref(factory)
        ):
            return []
        try:
            enum = _com_call(
                factory, _ENUM_ADAPTERS1, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)
            )
            for index in range(16):
                adapter = ctypes.c_void_p()
                if enum(factory, index, ctypes.byref(adapter)):
                    break
                try:
                    desc = _AdapterDesc1()
                    get = _com_call(adapter, _GET_DESC1, ctypes.POINTER(_AdapterDesc1))
                    if get(adapter, ctypes.byref(desc)):
                        continue
                    found.append(
                        {
                            "index": index,
                            "name": desc.description,
                            "vendor_id": desc.vendor_id,
                            "driver_version": _driver_version(adapter),
                            "software": bool(desc.flags & _SOFTWARE_ADAPTER),
                            "dedicated_mb": desc.dedicated_video_memory >> 20,
                        }
                    )
                finally:
                    _com_call(adapter, _RELEASE)(adapter)
        finally:
            _com_call(factory, _RELEASE)(factory)
    except (OSError, AttributeError, ValueError):
        return found
    return found


def directml_device() -> int:
    """The adapter DirectML should use: the hardware adapter with the most
    dedicated video memory (on a laptop with two graphics chips, the stronger
    one). 0 when unknown, which is DirectML's own default."""
    hardware = [a for a in directx_adapters() if not a["software"]]
    if not hardware:
        return 0
    return max(hardware, key=lambda a: (a["dedicated_mb"], -a["index"]))["index"]


def directx_adapter_name(index: int = 0) -> str | None:
    """Name of the DirectX adapter at ``index``: DirectML's default device is 0."""
    for adapter in directx_adapters():
        if adapter["index"] == index:
            return adapter["name"] or None
    return None


def cpu_name() -> str | None:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            return None
    if sys.platform == "darwin":
        command = ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]
        try:
            done = subprocess.run(
                command, capture_output=True, text=True, timeout=5, check=True
            )
            return done.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None
    import platform

    return platform.processor() or None


REPORT_ARG = "--runtime-report"


def runtime_report(out: str | None = None) -> int:
    """Choose the build as the service does, run a test model on the GPU it
    picks, and write what ran as JSON. Exit 0 when the model ran."""
    chosen = select_onnx_runtime()
    report: dict = {"selection": chosen.as_dict()}
    try:
        import numpy as np

        from video_grouper.inference.ball_detector import create_session

        session = create_session(_PROBE_MODEL, use_gpu=True)
        result = session.run(None, {"x": np.ones((1, 3, 8, 8), np.float32)})[0]
        from video_grouper.inference.ball_detector import execution_status

        report["execution"] = execution_status(session, True)
        import onnxruntime

        report["available_providers"] = list(onnxruntime.get_available_providers())
        report["output_ok"] = abs(float(result.max()) - 1.5) < 1e-3
    except Exception as exc:  # noqa: BLE001 -- reported, not raised
        report["error"] = f"{type(exc).__name__}: {exc}"
    _write(report, out)
    return 0 if report.get("output_ok") else 1


def command(argv: list[str]) -> int:
    """Entry for ``--probe-cuda-runtime [file]`` and ``--runtime-report [file]``."""
    out = argv[1] if len(argv) > 1 else None
    try:
        return probe_cuda(out) if argv[0] == PROBE_ARG else runtime_report(out)
    except Exception as exc:  # noqa: BLE001
        # The installed service is windowed: an uncaught error would open a
        # dialog and leave the process waiting for a click, never exiting.
        try:
            _write({"error": f"{type(exc).__name__}: {exc}"}, out)
        except Exception:  # noqa: BLE001
            pass
        return 2


if __name__ == "__main__" and sys.argv[1:2] in ([PROBE_ARG], [REPORT_ARG]):
    # Run the package's copy of this module, whose choice the report reads.
    from video_grouper.inference import runtime_select as _package

    sys.exit(_package.command(sys.argv[1:]))
