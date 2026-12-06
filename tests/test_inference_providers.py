"""Which execution providers every model session asks for.

The Windows build ships onnxruntime-directml, Linux onnxruntime-gpu. A model path
that hard-codes one provider runs on the CPU under the other build without saying
so, so each path is checked against both.
"""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from video_grouper.inference import providers
from video_grouper.inference import providers as providers_mod

CUDA, DML, CPU = "CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"
DIRECTML_BUILD = [DML, CPU]
CUDA_BUILD = ["TensorrtExecutionProvider", CUDA, CPU]
BOTH = [CUDA, DML, CPU]


@pytest.mark.parametrize(
    ("available", "use_gpu", "expected"),
    [
        (DIRECTML_BUILD, True, [DML, CPU]),
        (CUDA_BUILD, True, [CUDA, CPU]),  # TensorRT is never requested
        (BOTH, True, [CUDA, CPU]),  # one GPU provider: ORT rejects CUDA + DML
        ([CPU], True, [CPU]),
        ([], True, [CPU]),
        (DIRECTML_BUILD, False, [CPU]),
        (BOTH, False, [CPU]),
    ],
)
def test_session_providers(available, use_gpu, expected):
    entries = providers.session_providers(available, use_gpu)
    assert [providers.provider_name(e) for e in entries] == expected


def test_directml_asks_for_the_high_performance_hardware_gpu():
    """Without options DirectML takes adapter 0: the integrated GPU on most laptops
    that also have a discrete one."""
    assert providers.session_providers(DIRECTML_BUILD) == [
        (DML, {"performance_preference": "high_performance", "device_filter": "gpu"}),
        CPU,
    ]
    assert providers.session_providers(CUDA_BUILD) == [CUDA, CPU]


@pytest.mark.parametrize(
    ("available", "active", "use_gpu", "expect"),
    [
        (DIRECTML_BUILD, [DML, CPU], True, None),
        (DIRECTML_BUILD, [CPU], True, "could not start"),
        ([CPU], [CPU], True, "no GPU provider"),
        ([CPU], [CPU], False, None),
    ],
)
def test_fallback_note(available, active, use_gpu, expect):
    session = MagicMock()
    session.get_providers.return_value = active
    note = providers.fallback_note("field detect", session, available, use_gpu)
    assert note is None if expect is None else expect in note


def test_gpu_providers_excludes_cpu_and_unknown():
    assert providers.gpu_providers([CPU, "OpenVINOExecutionProvider", DML]) == [DML]


def _fake_ort(monkeypatch, module, available):
    """Point ``module.ort`` at a runtime offering ``available``; record sessions."""
    calls: list[list[str]] = []

    class _Session:
        def __init__(self, _path, providers, **_kw):
            names = [providers_mod.provider_name(p) for p in providers]
            calls.append(names)
            self._providers = [p for p in names if p in available] or [CPU]

        def get_providers(self):
            return self._providers

    monkeypatch.setattr(module.ort, "get_available_providers", lambda: available)
    monkeypatch.setattr(module.ort, "InferenceSession", _Session)
    return calls


@pytest.mark.parametrize(
    ("available", "gpu"), [(DIRECTML_BUILD, DML), (CUDA_BUILD, CUDA)]
)
def test_every_model_path_asks_for_the_builds_gpu(monkeypatch, available, gpu):
    from video_grouper.ball_tracking import secure_loader
    from video_grouper.inference import ball_detector, field_detector, phase_detector

    calls = _fake_ort(monkeypatch, ball_detector, available)
    ball_detector.create_session(Path("ball.onnx"))
    field_detector.create_field_session(Path("field.onnx"))
    monkeypatch.setattr(phase_detector, "_SESS_CACHE", {})
    phase_detector.sess("person.onnx")
    fake = MagicMock()
    fake.get_available_providers = lambda: available
    monkeypatch.setattr(secure_loader, "_onnxruntime", lambda: fake)
    calls.append(
        [providers.provider_name(p) for p in secure_loader._select_providers()]
    )

    assert calls == [[gpu, CPU]] * 4


def test_field_and_phase_sessions_warn_on_a_cpu_fallback(monkeypatch, caplog):
    """DirectML offered but dropped at session creation: both models say so."""
    from video_grouper.inference import field_detector, phase_detector

    monkeypatch.setattr(
        field_detector.ort, "get_available_providers", lambda: DIRECTML_BUILD
    )
    session = MagicMock()
    session.get_providers.return_value = [CPU]
    monkeypatch.setattr(
        field_detector.ort, "InferenceSession", lambda *_a, **_k: session
    )
    monkeypatch.setattr(phase_detector, "_SESS_CACHE", {})
    with caplog.at_level("WARNING"):
        field_detector.create_field_session(Path("field.onnx"))
        phase_detector.sess("person.onnx")
    notes = [r.message for r in caplog.records if "could not start" in r.message]
    assert any(n.startswith("field detect") for n in notes)
    assert any(n.startswith("phase detect") for n in notes)


def test_directml_build_reports_honest_cpu_fallback(monkeypatch):
    """DirectML loaded but dropped at session creation: the status says CPU."""
    from video_grouper.inference import ball_detector

    monkeypatch.setattr(ball_detector.ort, "get_available_providers", lambda: BOTH[1:])
    session = MagicMock()
    session.get_providers.return_value = [CPU]
    st = ball_detector.execution_status(session)
    assert st["gpu_fallback"] is True
    assert st["requested_gpu"] == [DML] and st["providers"] == [CPU]
    assert "running on CPUExecutionProvider" in st["warning"]


def _onnxruntime_reqs(reqs: list[str]) -> dict[str, str]:
    """onnxruntime requirement name -> its environment marker."""
    out = {}
    for dep in reqs:
        name = dep.split(";")[0].split(">")[0].split("=")[0].split("<")[0].strip()
        if name.startswith("onnxruntime"):
            out[name] = dep.split(";", 1)[1].strip() if ";" in dep else ""
    return out


def test_one_onnxruntime_build_per_environment():
    """Windows ships DirectML (any GPU; a CUDA-only build there leaves every customer
    GPU idle). Linux gets the CPU build by default and the CUDA build only through
    the `cuda` extra, which uv refuses to combine with the CPU build (the builds
    share the onnxruntime folder). A non-uv install has no default group, so the
    `cpu` extra gives it the CPU build."""
    root = Path(__file__).resolve().parents[1]
    py = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert _onnxruntime_reqs(py["project"]["dependencies"]) == {
        "onnxruntime-directml": "sys_platform == 'win32'"
    }
    assert _onnxruntime_reqs(py["dependency-groups"]["ort-cpu"]) == {
        "onnxruntime": "sys_platform == 'linux'"
    }
    assert _onnxruntime_reqs(py["project"]["optional-dependencies"]["cpu"]) == {
        "onnxruntime": "sys_platform == 'linux'"
    }
    assert _onnxruntime_reqs(py["project"]["optional-dependencies"]["cuda"]) == {
        "onnxruntime-gpu": "sys_platform == 'linux'"
    }
    uv = py["tool"]["uv"]
    assert "ort-cpu" in uv["default-groups"]
    assert [{"group": "ort-cpu"}, {"extra": "cuda"}] in uv["conflicts"]
    assert [{"extra": "cpu"}, {"extra": "cuda"}] in uv["conflicts"]


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows runtime")
def test_installed_windows_runtime_offers_directml():
    # conftest stubs onnxruntime in this process; ask the real one in a child.
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import onnxruntime as o; print(o.get_available_providers())",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    ).stdout
    assert DML in out and CUDA not in out


def test_phase_sessions_never_run_concurrently():
    """DirectML allows one ``run`` at a time per session; the pipeline's phase step and
    game-start detection share the cached session from worker threads."""
    import threading
    import time

    import numpy as np

    from video_grouper.inference import phase_detector

    state = {"active": 0, "max": 0}
    guard = threading.Lock()

    class _Session:
        def get_inputs(self):
            return [MagicMock(name="input")]

        def run(self, _outputs, _feeds):
            with guard:
                state["active"] += 1
                state["max"] = max(state["max"], state["active"])
            time.sleep(0.02)
            with guard:
                state["active"] -= 1
            return [np.zeros((1, 0, 6), np.float32)]

    session = _Session()
    frame = np.zeros((64, 128, 3), np.uint8)
    threads = [
        threading.Thread(
            target=lambda: [phase_detector.persons(frame, session) for _ in range(5)]
        )
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert state["max"] == 1
