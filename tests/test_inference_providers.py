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


def _name(entry) -> str:
    """The provider name of a ``session_providers`` entry (a name, or a
    ``(name, options)`` pair)."""
    return entry if isinstance(entry, str) else entry[0]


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
    assert [_name(e) for e in entries] == expected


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
            names = [_name(p) for p in providers]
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
    calls.append([_name(p) for p in secure_loader._select_providers()])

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


def _runtime_requirements(reqs) -> dict[str, str]:
    """onnxruntime requirement name -> its environment marker."""
    out = {}
    for dep in reqs:
        name = dep.split(";")[0].split(">")[0].split("=")[0].split("<")[0].strip()
        if name.startswith("onnxruntime"):
            out[name] = dep.split(";", 1)[1].strip() if ";" in dep else ""
    return out


def test_windows_ships_directml_and_linux_ships_cuda():
    """The installer bundles whatever Windows resolves by default; a CUDA-only build
    there leaves every customer GPU idle (it ships no CUDA libraries). The CUDA
    build on Windows (the training tools) only comes from the ``cuda`` extra, which
    uv refuses to install with the default DirectML group."""
    root = Path(__file__).resolve().parents[1]
    py = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert _runtime_requirements(py["project"]["dependencies"]) == {
        "onnxruntime-gpu": "sys_platform == 'linux'"
    }
    win = {"onnxruntime-directml": "sys_platform == 'win32'"}
    assert _runtime_requirements(py["dependency-groups"]["ort"]) == win
    extras = py["project"]["optional-dependencies"]
    assert _runtime_requirements(extras["directml"]) == win
    assert _runtime_requirements(extras["cuda"]) == {
        "onnxruntime-gpu": "sys_platform == 'win32'"
    }
    uv = py["tool"]["uv"]
    assert "ort" in uv["default-groups"]
    assert [{"group": "ort"}, {"extra": "cuda"}] in uv["conflicts"]
    assert [{"extra": "directml"}, {"extra": "cuda"}] in uv["conflicts"]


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


def test_phase_sessions_never_run_concurrently(monkeypatch):
    """DirectML allows one ``run`` at a time per session; the pipeline's phase step and
    game-start detection share the cached session from worker threads.

    No timing: the first run waits until the second thread has contended for the
    session lock (or, without the lock, has entered ``run`` beside it)."""
    import threading

    import numpy as np

    from video_grouper.inference import phase_detector

    state = {"active": 0, "max": 0}
    guard = threading.Lock()
    contended = threading.Event()

    class _Watched:
        """The session lock, telling the test when a second caller waits on it."""

        def __init__(self):
            self.lock = threading.Lock()

        def __enter__(self):
            if not self.lock.acquire(blocking=False):
                contended.set()
                self.lock.acquire()
            return self

        def __exit__(self, *_exc):
            self.lock.release()

    monkeypatch.setattr(phase_detector, "_SESS_LOCK", _Watched())

    class _Session:
        def get_inputs(self):
            return [MagicMock(name="input")]

        def run(self, _outputs, _feeds):
            with guard:
                state["active"] += 1
                state["max"] = max(state["max"], state["active"])
                if state["active"] > 1:
                    contended.set()
            # Set at once by the other thread; bounded only so a broken lock
            # fails the test instead of hanging it.
            assert contended.wait(5)
            with guard:
                state["active"] -= 1
            return [np.zeros((1, 0, 6), np.float32)]

    session = _Session()
    frame = np.zeros((64, 128, 3), np.uint8)
    threads = [
        # Daemon: a failing run must not leave a worker that blocks the exit.
        threading.Thread(
            target=phase_detector.persons, args=(frame, session), daemon=True
        )
        for _ in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not any(t.is_alive() for t in threads)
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
    import contextvars

    import numpy as np

    from video_grouper.inference import phase_detector

    shared = _switching_session([DML, CPU], [DML, CPU])
    monkeypatch.setattr(
        phase_detector.ort, "get_available_providers", lambda: DIRECTML_BUILD
    )
    monkeypatch.setattr(phase_detector.ort, "InferenceSession", lambda *a, **k: shared)
    monkeypatch.setattr(phase_detector, "_SESS_CACHE", {})
    frame = np.zeros((64, 128, 3), np.uint8)
    a_run: dict = {}
    b_run: dict = {}
    # Each recording in its own context (as its own worker thread has), run in
    # a fixed interleaving: B's first frame, then A, then B's second frame.
    recording_a, recording_b = contextvars.copy_context(), contextvars.copy_context()
    recording_a.run(phase_detector._RUN.set, a_run)
    recording_b.run(phase_detector._RUN.set, b_run)

    def run_frame():
        phase_detector.persons(frame, phase_detector.sess("person.onnx"))

    recording_b.run(run_frame)  # frame one on the GPU
    recording_a.run(run_frame)
    recording_a.run(run_frame)
    shared.after = [CPU]  # ONNX Runtime resets it on B's frame two
    recording_b.run(run_frame)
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
        "cause": "not_started",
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
    assert [_name(p) for p in secure_loader._select_providers(False)] == [CPU]
    assert [_name(p) for p in secure_loader._select_providers()] == [
        DML,
        CPU,
    ]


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
    for pattern in (
        "*.py",
        "*.ps1",
        "*.sh",
        "*.bat",
        "*.toml",
        "*.yaml",
        "*.yml",
        "*.md",
    ):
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


def test_a_registered_gpu_provider_whose_nodes_ran_on_the_cpu_is_a_fallback():
    session = MagicMock()
    session.get_providers.return_value = [DML, CPU]
    on_cpu = {"nodes": {CPU: 30, DML: 2}, "cpu_compute_share": 0.9}
    st = providers.session_status(
        "field detect", session, DIRECTML_BUILD, placement=on_cpu
    )
    assert st["gpu_fallback"] is True and st["cause"] == "nodes_on_cpu"
    assert st["placement"] == on_cpu
    on_gpu = {"nodes": {CPU: 3, DML: 30}, "cpu_compute_share": 0.0}
    assert (
        providers.session_status(
            "field detect", session, DIRECTML_BUILD, placement=on_gpu
        )["gpu_fallback"]
        is False
    )


@pytest.mark.asyncio
async def test_a_fallback_alert_is_sent_per_cause(monkeypatch, tmp_path):
    """A session that could not start the GPU and one reset during a run are
    two causes, so two alerts, even with the same providers."""
    from video_grouper.pipeline.steps import gpu_fallback

    monkeypatch.setattr(gpu_fallback, "_alerted", set())
    sent = []

    async def notify(title, message):
        sent.append(title)
        return True

    base = {"gpu_fallback": True, "requested_gpu": [DML], "providers": [CPU]}
    from video_grouper.pipeline.base import StepContext

    ctx = StepContext(
        group_dir=tmp_path, team_name=None, storage_path=tmp_path, notify=notify
    )
    for cause in ("not_started", "reset_during_run", "reset_during_run"):
        await gpu_fallback.report(ctx, "phase", {**base, "cause": cause}, "rec")
    assert len(sent) == 2


def _fallback_ctx(tmp_path, notify):
    from video_grouper.pipeline.base import StepContext

    return StepContext(
        group_dir=tmp_path, team_name=None, storage_path=tmp_path, notify=notify
    )


_FALLBACK = {
    "gpu_fallback": True,
    "cause": "not_started",
    "requested_gpu": [DML],
    "providers": [CPU],
}


@pytest.mark.asyncio
async def test_a_cancelled_alert_is_sent_again_on_the_next_run(monkeypatch, tmp_path):
    """Cancelled mid-send (a shutdown, or the step's task): the cause is not
    marked as alerted, so the next recording with it sends the alert."""
    import asyncio

    from video_grouper.pipeline.steps import gpu_fallback

    monkeypatch.setattr(gpu_fallback, "_alerted", set())
    started = asyncio.Event()
    sent = []

    async def stuck(title, message):
        started.set()
        await asyncio.Event().wait()  # until cancelled

    task = asyncio.create_task(
        gpu_fallback.report(_fallback_ctx(tmp_path, stuck), "phase", _FALLBACK, "a")
    )
    await asyncio.wait_for(started.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    async def notify(title, message):
        sent.append(title)
        return True

    await gpu_fallback.report(_fallback_ctx(tmp_path, notify), "phase", _FALLBACK, "b")
    assert sent == ["Phase detection is running on the CPU"]


@pytest.mark.asyncio
async def test_an_alert_that_never_completes_is_given_up(monkeypatch, tmp_path):
    """A server that keeps the request alive (trickling its answer) does not
    hold the step: the whole alert is bounded, and a later run tries again."""
    import asyncio

    from video_grouper.pipeline.steps import gpu_fallback

    monkeypatch.setattr(gpu_fallback, "_alerted", set())
    monkeypatch.setattr(gpu_fallback, "ALERT_TIMEOUT_SECONDS", 0.01)
    chunks = []

    async def trickling(title, message):
        while True:  # each chunk well inside a per-read timeout
            chunks.append(1)
            await asyncio.sleep(0)

    await asyncio.wait_for(
        gpu_fallback.report(
            _fallback_ctx(tmp_path, trickling), "phase", _FALLBACK, "a"
        ),
        5,  # only so the old code fails instead of hanging the suite
    )
    assert chunks
    sent = []

    async def notify(title, message):
        sent.append(title)
        return True

    await gpu_fallback.report(_fallback_ctx(tmp_path, notify), "phase", _FALLBACK, "b")
    assert sent == ["Phase detection is running on the CPU"]


@pytest.mark.parametrize("raise_on_run", [False, True])
def test_a_failed_cpu_rebuild_neither_hides_the_error_nor_stays_cached(
    monkeypatch, raise_on_run
):
    """After a GPU failure ONNX Runtime clears the session's providers before it
    rebuilds it on the CPU; if the rebuild fails too, ``get_providers()`` is
    ``None``. That is a fallback, the session is dropped, and the run's own
    error (if any) is what the caller sees."""
    import numpy as np

    from video_grouper.inference import phase_detector

    shared = _switching_session([DML, CPU], [DML, CPU], raise_on_run=raise_on_run)
    real_get = shared.get_providers
    monkeypatch.setattr(
        phase_detector.ort, "get_available_providers", lambda: DIRECTML_BUILD
    )
    monkeypatch.setattr(phase_detector.ort, "InferenceSession", lambda *a, **k: shared)
    monkeypatch.setattr(phase_detector, "_SESS_CACHE", {})
    run: dict = {}
    token = phase_detector._RUN.set(run)
    try:
        s = phase_detector.sess("person.onnx")
        assert real_get() == [DML, CPU]
        shared.get_providers = lambda: None  # the failed rebuild
        frame = np.zeros((64, 128, 3), np.uint8)
        if raise_on_run:
            with pytest.raises(RuntimeError, match="provider failed"):
                phase_detector.persons(frame, s)
        else:
            phase_detector.persons(frame, s)
    finally:
        phase_detector._RUN.reset(token)
    assert phase_detector.execution_of(run)["gpu_fallback"] is True
    assert phase_detector._SESS_CACHE == {}


def test_a_field_session_whose_cpu_rebuild_failed_is_a_fallback(monkeypatch):
    from video_grouper.inference import providers as prov

    class Broken:
        def get_providers(self):
            return None

    status = prov.session_status("field outline", Broken(), DIRECTML_BUILD)
    assert status["gpu_fallback"] is True and status["providers"] == []


@pytest.mark.parametrize("raise_on_run", [False, True])
def test_labeling_stops_cleanly_after_a_failed_cpu_rebuild(raise_on_run):
    """get_providers() is None after ONNX Runtime's CPU rebuild failed: labeling
    stops with its own message, not a TypeError."""
    from training.distributed import label_job

    class _Broken:
        def run(self, *_a, **_k):
            if raise_on_run:
                raise RuntimeError("provider failed")
            return []

        def get_providers(self):
            return None

    with pytest.raises(RuntimeError, match="labeling stopped"):
        label_job.CudaOnlySession(_Broken()).run(None, {})
