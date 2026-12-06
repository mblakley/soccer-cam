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
def test_fallback_note(monkeypatch, available, active, use_gpu, expect):
    # Windows rules: a CPU-only runtime there is always a fallback (on Linux it is
    # the CPU image; see the platform test below).
    monkeypatch.setattr(providers_mod.sys, "platform", "win32")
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
    """By default Windows gets DirectML (any GPU; a CUDA-only build there leaves every
    customer GPU idle, and the installer bundles what Windows resolves by default)
    and Linux the CPU build (the default Docker image). The CUDA build comes only
    from the ``cuda`` extra (the ``-cuda`` image, the training tools), which uv
    refuses to combine with another build (they share the onnxruntime folder). A
    non-uv install has no default group, so it names its build with an extra."""
    root = Path(__file__).resolve().parents[1]
    py = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert _onnxruntime_reqs(py["project"]["dependencies"]) == {}
    assert _onnxruntime_reqs(py["dependency-groups"]["ort"]) == {
        "onnxruntime-directml": "sys_platform == 'win32'",
        "onnxruntime": "sys_platform == 'linux'",
    }
    extras = py["project"]["optional-dependencies"]
    assert _onnxruntime_reqs(extras["cpu"]) == {
        "onnxruntime": "sys_platform == 'linux'"
    }
    assert _onnxruntime_reqs(extras["directml"]) == {
        "onnxruntime-directml": "sys_platform == 'win32'"
    }
    assert _onnxruntime_reqs(extras["cuda"]) == {"onnxruntime-gpu": ""}
    uv = py["tool"]["uv"]
    assert "ort" in uv["default-groups"]
    for other in ({"group": "ort"}, {"extra": "cpu"}, {"extra": "directml"}):
        assert [other, {"extra": "cuda"}] in uv["conflicts"]


@pytest.mark.parametrize(
    ("available", "active", "error"),
    [
        (DIRECTML_BUILD, None, "needs the CUDA build"),
        ([CPU], None, "needs the CUDA build"),
        ([CUDA, CPU], [CPU], "could not start"),
        ([CUDA, CPU], [CUDA, CPU], None),
    ],
)
def test_labeling_refuses_anything_but_cuda(monkeypatch, available, active, error):
    """A ``uv sync`` that swaps the GPU server's runtime to DirectML (or a CUDA that
    fails to start) stops labeling instead of quietly changing where labels are made."""
    from training.distributed import label_job

    session = MagicMock()
    session.get_providers.return_value = active
    monkeypatch.setattr(label_job.ort, "get_available_providers", lambda: available)
    monkeypatch.setattr(label_job.ort, "InferenceSession", lambda *_a, **_k: session)
    if error:
        with pytest.raises(RuntimeError, match=error):
            label_job.open_labeling_session("m.onnx")
    else:
        opened = label_job.open_labeling_session("m.onnx")
        session.run.return_value = ["heatmap"]
        assert opened.run(None, {}) == ["heatmap"]
        # ONNX Runtime moves it to the CPU during a later run: labeling stops.
        session.get_providers.return_value = [CPU]
        with pytest.raises(RuntimeError, match="moved the session from CUDA"):
            opened.run(None, {})
    # Asked for the CPU: no CUDA needed.
    assert label_job.open_labeling_session("m.onnx", use_gpu=False) is session


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows runtime")
def test_installed_windows_runtime_offers_directml():
    # conftest stubs onnxruntime in this process; ask the real one in a child.
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json; from video_grouper.inference.providers import "
            "runtime_report; print(json.dumps(runtime_report()))",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    ).stdout
    import json

    report = json.loads(out.strip().splitlines()[-1])
    # The same report the built service writes for CI (--onnx-runtime-report).
    assert DML in report["providers"] and CUDA not in report["providers"]
    assert report["directml_dll"] == "loaded"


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


def _switching_session(start, after, raise_on_run=False):
    """A session on ``start`` whose providers become ``after`` once it has run (ONNX
    Runtime's Python ``run`` resets a session to the CPU after a GPU failure and
    retries without raising)."""
    import numpy as np

    state = {"providers": list(start), "runs": 0}

    class _Session:
        def __init__(self):
            self.after = list(after)

        def get_providers(self):
            return list(state["providers"])

        def get_inputs(self):
            return [MagicMock(name="input")]

        def run(self, _outputs, _feeds):
            state["runs"] += 1
            state["providers"] = list(self.after)
            if raise_on_run:
                raise RuntimeError("provider failed")
            return [np.zeros((1, 0, 6), np.float32)]

    return _Session()


@pytest.mark.parametrize("raise_on_run", [False, True])
def test_phase_session_reset_to_cpu_during_a_run_is_reported_and_dropped(
    monkeypatch, caplog, raise_on_run
):
    import numpy as np

    from video_grouper.inference import phase_detector

    sessions = [
        _switching_session([DML, CPU], [CPU], raise_on_run),
        _switching_session([DML, CPU], [DML, CPU]),
    ]
    made = []

    def make(*_a, **_k):
        made.append(sessions[len(made)])
        return made[-1]

    monkeypatch.setattr(
        phase_detector.ort, "get_available_providers", lambda: DIRECTML_BUILD
    )
    monkeypatch.setattr(phase_detector.ort, "InferenceSession", make)
    monkeypatch.setattr(phase_detector, "_SESS_CACHE", {})

    run: dict = {}
    frame = np.zeros((64, 128, 3), np.uint8)
    with phase_detector.track_execution(run):
        s = phase_detector.sess("person.onnx")
        assert phase_detector.execution_of(run)["gpu_fallback"] is False
        with caplog.at_level("WARNING"):
            if raise_on_run:
                with pytest.raises(RuntimeError):
                    phase_detector.persons(frame, s)
            else:
                phase_detector.persons(frame, s)
    report = phase_detector.execution_of(run)
    assert report["gpu_fallback"] is True and report["providers"] == [CPU]
    assert "failed during inference" in report["warning"]
    assert "available" not in report
    assert any("recreated for the next recording" in r.message for r in caplog.records)
    # The next recording gets a fresh session, back on the GPU.
    nxt: dict = {}
    with phase_detector.track_execution(nxt):
        assert phase_detector.sess("person.onnx") is sessions[1]
    assert phase_detector.execution_of(nxt)["gpu_fallback"] is False


def test_phase_status_is_per_recording_not_per_model(monkeypatch):
    """Two recordings share the cached session (the phase step and game-start
    detection). A reset during B's run after A has finished is B's, and A keeps
    what its own runs saw; a reset on a later frame is caught too."""
    import threading

    import numpy as np

    from video_grouper.inference import phase_detector

    shared = _switching_session([DML, CPU], [DML, CPU])
    monkeypatch.setattr(
        phase_detector.ort, "get_available_providers", lambda: DIRECTML_BUILD
    )
    monkeypatch.setattr(phase_detector.ort, "InferenceSession", lambda *a, **k: shared)
    monkeypatch.setattr(phase_detector, "_SESS_CACHE", {})
    frame = np.zeros((64, 128, 3), np.uint8)
    a_done, b_reset = threading.Event(), threading.Event()
    a_run: dict = {}
    b_run: dict = {}

    def recording_a():
        with phase_detector.track_execution(a_run):
            s = phase_detector.sess("person.onnx")
            phase_detector.persons(frame, s)
            phase_detector.persons(frame, s)
        a_done.set()

    def recording_b():
        with phase_detector.track_execution(b_run):
            s = phase_detector.sess("person.onnx")
            phase_detector.persons(frame, s)  # frame one on the GPU
            a_done.wait(5)
            shared.after = [CPU]  # ONNX Runtime resets it on frame two
            phase_detector.persons(frame, s)
        b_reset.set()

    tb = threading.Thread(target=recording_b)
    ta = threading.Thread(target=recording_a)
    tb.start()
    ta.start()
    ta.join(5)
    tb.join(5)
    assert b_reset.is_set()
    assert phase_detector.execution_of(a_run)["gpu_fallback"] is False
    b = phase_detector.execution_of(b_run)
    assert b["gpu_fallback"] is True and "failed during inference" in b["warning"]


def test_session_status_at_creation_and_after_a_reset():
    session = MagicMock()
    session.get_providers.return_value = [CPU]
    st = providers.session_status("field detect", session, DIRECTML_BUILD)
    assert st == {
        "model": "field detect",
        "providers": [CPU],
        "requested_gpu": [DML],
        "gpu_fallback": True,
        "warning": st["warning"],
    }
    assert "could not start" in st["warning"]
    reset = providers.session_status(
        "field detect", session, DIRECTML_BUILD, reset_during_run=True
    )
    assert "failed during inference" in reset["warning"]
    assert providers.session_status(
        "field detect", session, DIRECTML_BUILD, use_gpu=False
    ) == {
        "model": "field detect",
        "providers": [CPU],
        "requested_gpu": [],
        "gpu_fallback": False,
    }


def test_licensed_models_honour_device_cpu(monkeypatch):
    """``device = cpu`` keeps a licensed model off the GPU too."""
    from video_grouper.ball_tracking import secure_loader

    fake = MagicMock()
    fake.get_available_providers = lambda: DIRECTML_BUILD
    monkeypatch.setattr(secure_loader, "_onnxruntime", lambda: fake)
    assert [
        providers.provider_name(p) for p in secure_loader._select_providers(False)
    ] == [CPU]
    assert [providers.provider_name(p) for p in secure_loader._select_providers()] == [
        DML,
        CPU,
    ]


@pytest.mark.parametrize(
    ("platform", "nvidia", "expect"),
    [
        ("linux", False, None),  # the default (CPU) Docker image: a choice
        ("linux", True, "latest-cuda"),  # an NVIDIA host on the CPU image
        ("win32", False, "no GPU"),  # the Windows build always has DirectML
    ],
)
def test_a_cpu_only_runtime_is_a_fallback_only_where_a_gpu_was_possible(
    monkeypatch, platform, nvidia, expect
):
    monkeypatch.setattr(providers_mod.sys, "platform", platform)
    monkeypatch.setattr(providers_mod, "nvidia_gpu_visible", lambda: nvidia)
    session = MagicMock()
    session.get_providers.return_value = [CPU]
    note = providers.fallback_note("field detect", session, [CPU])
    if expect is None:
        assert note is None
    else:
        assert expect in note


def test_server_entry_points_never_sync_the_environment():
    """A plain ``uv run`` syncs the default groups, which on Windows swap the GPU
    server's CUDA ONNX Runtime for DirectML. Scheduled tasks and subprocesses that
    start training code use ``uv run --no-sync`` or the current interpreter."""
    import re

    root = Path(__file__).resolve().parents[1]
    offenders = []
    for path in (root / "training").rglob("*.ps1"):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r'-Argument\s+"run\b', line) and "--no-sync" not in line:
                offenders.append(f"{path.relative_to(root)}:{n}")
    for path in (root / "training").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r'\[\s*"uv"\s*,\s*"run"\s*,([^\]]*)\]', text):
            if '"--no-sync"' not in m.group(1):
                n = text[: m.start()].count("\n") + 1
                offenders.append(f"{path.relative_to(root)}:{n}")
    # Commands the tools print or document (repair commands, usage lines): an
    # operator pastes them on the server, so they must not sync either.
    for pattern in ("*.py", "*.ps1", "*.sh", "*.bat", "*.toml", "*.yaml", "*.yml"):
        for path in (root / "training").rglob(pattern):
            text = path.read_text(encoding="utf-8", errors="replace")
            for n, line in enumerate(text.splitlines(), 1):
                if re.search(r"\buv run (?!--no-sync)", line):
                    offenders.append(f"{path.relative_to(root)}:{n}")
    assert offenders == []


def test_two_onnxruntime_builds_are_refused(monkeypatch):
    """``pip install ".[cuda,directml]"`` puts two builds in one folder: refused
    before any session is made."""
    providers.check_one_onnxruntime_build(["onnxruntime-directml"])
    with pytest.raises(RuntimeError, match="two ONNX Runtime builds"):
        providers.check_one_onnxruntime_build(
            ["onnxruntime-directml", "onnxruntime-gpu"]
        )
    monkeypatch.setattr(providers_mod, "_checked_builds", False)
    monkeypatch.setattr(
        providers_mod,
        "installed_onnxruntime_builds",
        lambda: ["onnxruntime-directml", "onnxruntime-gpu"],
    )
    with pytest.raises(RuntimeError, match="two ONNX Runtime builds"):
        providers.session_providers(DIRECTML_BUILD)


@pytest.mark.parametrize("standalone", [False, True])
def test_labeling_refuses_two_onnxruntime_builds(monkeypatch, standalone):
    """Labeling makes its own sessions, so it runs the same check, also when
    label_job.py is deployed without the video_grouper package."""
    import builtins
    import importlib.metadata
    from types import SimpleNamespace

    from training.distributed import label_job

    two = [
        SimpleNamespace(metadata={"Name": "onnxruntime-gpu"}),
        SimpleNamespace(metadata={"Name": "onnxruntime_directml"}),
    ]
    monkeypatch.setattr(importlib.metadata, "distributions", lambda: two)
    monkeypatch.setattr(providers_mod, "_checked_builds", False)
    if standalone:
        real_import = builtins.__import__

        def no_package(name, *a, **k):
            if name.startswith("video_grouper"):
                raise ImportError(name)
            return real_import(name, *a, **k)

        monkeypatch.setattr(builtins, "__import__", no_package)
    session = MagicMock()
    session.get_providers.return_value = [CUDA, CPU]
    monkeypatch.setattr(label_job.ort, "get_available_providers", lambda: [CUDA, CPU])
    monkeypatch.setattr(label_job.ort, "InferenceSession", lambda *_a, **_k: session)
    with pytest.raises(RuntimeError, match="two ONNX Runtime builds"):
        label_job.open_labeling_session("m.onnx")


def test_this_environment_has_one_onnxruntime_build():
    assert len(providers.installed_onnxruntime_builds()) == 1
