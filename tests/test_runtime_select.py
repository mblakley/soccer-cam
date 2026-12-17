"""Choosing the ONNX Runtime build, and running DirectML sessions one at a time."""

import json
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from video_grouper.inference import ort_cuda, runtime_select


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():  # noqa: PT004
    yield None


@pytest.fixture
def fresh(monkeypatch):
    """A clean choice, with the meta path restored afterwards."""
    monkeypatch.setattr(runtime_select, "_selection", None)
    monkeypatch.setattr(runtime_select, "_windows", lambda: True)
    saved = list(sys.meta_path)
    yield
    sys.meta_path[:] = saved


def _fake_build(root):
    package = root / "onnxruntime"
    (package / "capi").mkdir(parents=True)
    (package / "__init__.py").write_text("BUILD = 'directml'\n", encoding="utf-8")
    (package / "capi" / "__init__.py").write_text("", encoding="utf-8")
    (package / "capi" / "probe.py").write_text("WHERE = __file__\n", encoding="utf-8")
    return root


def test_a_source_checkout_keeps_its_installed_package(fresh, monkeypatch):
    monkeypatch.delenv(runtime_select.ENV_DIRECTML, raising=False)
    monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
    chosen = runtime_select.select_onnx_runtime()
    assert chosen.build == "installed"
    assert runtime_select.select_onnx_runtime() is chosen


def test_without_nvidia_the_directml_build_is_imported(tmp_path):
    folder = _fake_build(tmp_path / "directml")
    script = textwrap.dedent(
        """
        import json, sys
        from video_grouper.inference import runtime_select as rs
        rs._windows = lambda: True
        rs.nvidia_device_count = lambda: 0
        rs.cuda_runs = lambda: (_ for _ in ()).throw(AssertionError("no test"))
        chosen = rs.select_onnx_runtime()
        import onnxruntime
        from onnxruntime.capi import probe
        print(json.dumps([chosen.as_dict(), onnxruntime.BUILD, probe.WHERE]))
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={**_env(), runtime_select.ENV_DIRECTML: str(folder)},
        check=True,
    )
    chosen, build, where = json.loads(done.stdout.strip().splitlines()[-1])
    assert chosen["build"] == "directml"
    assert chosen["reason"] == "no NVIDIA graphics card"
    assert build == "directml"
    assert where.startswith(str(folder))


def _env():
    import os

    env = dict(os.environ)
    env.pop(runtime_select.ENV_DIRECTML, None)
    return env


@pytest.mark.parametrize(
    ("works", "build"), [(True, "cuda"), (False, "directml")], ids=["ok", "fails"]
)
def test_nvidia_cards_keep_cuda_unless_it_cannot_run(
    fresh, monkeypatch, tmp_path, works, build
):
    folder = _fake_build(tmp_path / "directml")
    monkeypatch.setenv(runtime_select.ENV_DIRECTML, str(folder))
    monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
    monkeypatch.setattr(runtime_select, "nvidia_device_count", lambda: 1)
    monkeypatch.setattr(
        runtime_select, "cuda_runs", lambda: (works, '{"error": "no cuDNN"}')
    )
    before = len(sys.meta_path)
    chosen = runtime_select.select_onnx_runtime()
    assert chosen.build == build
    assert len(sys.meta_path) == before + (0 if works else 1)
    if not works:
        assert "no cuDNN" in chosen.reason


def test_a_build_imported_before_the_choice_is_kept(fresh, monkeypatch, tmp_path):
    folder = _fake_build(tmp_path / "directml")
    monkeypatch.setenv(runtime_select.ENV_DIRECTML, str(folder))
    fake = type(sys)("onnxruntime")
    fake.__file__ = str(tmp_path / "site" / "onnxruntime" / "__init__.py")
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    chosen = runtime_select.select_onnx_runtime()
    assert chosen.build == "installed"
    assert chosen.reason == "already imported before the choice"


def test_the_cuda_test_result_is_read_from_its_file(monkeypatch):
    def command(out):
        code = f"open({out!r}, 'w').write('{{\"error\": \"driver too old\"}}'); exit(3)"
        return [sys.executable, "-c", code]

    monkeypatch.setattr(runtime_select, "_probe_command", command)
    ok, detail = runtime_select.cuda_runs()
    assert not ok
    assert "driver too old" in detail


def test_a_cuda_test_that_hangs_counts_as_failed(monkeypatch):
    monkeypatch.setattr(runtime_select, "PROBE_TIMEOUT_S", 1)
    monkeypatch.setattr(
        runtime_select,
        "_probe_command",
        lambda out: [sys.executable, "-c", "import time; time.sleep(30)"],
    )
    ok, detail = runtime_select.cuda_runs()
    assert not ok
    assert "did not finish" in detail


class _Overlap:
    """A session that records whether two runs were ever inside it at once."""

    active = 0
    overlapped = False
    lock = threading.Lock()

    def get_providers(self):
        return ["DmlExecutionProvider", "CPUExecutionProvider"]

    def run(self, *_args):
        with _Overlap.lock:
            _Overlap.active += 1
            _Overlap.overlapped |= _Overlap.active > 1
        time.sleep(0.01)
        with _Overlap.lock:
            _Overlap.active -= 1
        return []


def test_directml_sessions_never_run_at_the_same_time():
    class FakeOrt:
        @staticmethod
        def get_available_providers():
            return ["DmlExecutionProvider", "CPUExecutionProvider"]

        InferenceSession = staticmethod(lambda *_a, **_k: _Overlap())

    sessions = [
        ort_cuda.create_ort_session(FakeOrt, b"m", providers=["DmlExecutionProvider"])
        for _ in range(3)
    ]
    assert all(isinstance(s, ort_cuda.OneAtATime) for s in sessions)
    assert sessions[0].get_providers()[0] == "DmlExecutionProvider"
    threads = [
        threading.Thread(target=lambda s=s: [s.run(None, {}) for _ in range(5)])
        for s in sessions
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not _Overlap.overlapped


def test_other_sessions_are_returned_unwrapped():
    class Cpu:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    class FakeOrt:
        get_available_providers = staticmethod(lambda: ["CPUExecutionProvider"])
        InferenceSession = staticmethod(lambda *_a, **_k: Cpu())

    session = ort_cuda.create_ort_session(
        FakeOrt, b"m", providers=["CPUExecutionProvider"]
    )
    assert isinstance(session, Cpu)


def test_the_report_names_the_build_version_and_device(fresh, monkeypatch):
    from video_grouper.inference import ball_detector

    monkeypatch.setattr(
        runtime_select,
        "_selection",
        runtime_select.Selection("directml", "no NVIDIA graphics card", "x"),
    )
    monkeypatch.setattr(runtime_select, "directx_adapter_name", lambda i: "Some GPU")
    monkeypatch.setattr(runtime_select, "loaded_build", lambda module: "directml")
    ball_detector._device_name.cache_clear()
    identity = ball_detector.runtime_identity(["DmlExecutionProvider"])
    assert identity["build"] == "directml"
    assert identity["device"] == "Some GPU"
    assert identity["selected_because"] == "no NVIDIA graphics card"
    assert "version" in identity


def test_steps_open_models_through_the_first_available_runtime(monkeypatch):
    from video_grouper.inference import model_runtime

    opened = []

    class Other:
        name = "other"

        def available(self):
            return True

        def open(self, model, *, use_gpu=True, options=None, **hints):
            opened.append((model, use_gpu, hints))
            return "session"

    class Missing(Other):
        def available(self):
            return False

    monkeypatch.setattr(model_runtime, "_RUNTIMES", list(model_runtime._RUNTIMES))
    model_runtime.register_runtime(Other())
    model_runtime.register_runtime(Missing())
    assert model_runtime.open_model(b"m", False, graph_replay=True) == "session"
    assert opened == [(b"m", False, {"graph_replay": True})]


def test_report_and_probe_write_their_result_file(tmp_path):
    """Run as the service runs them: in their own process, results in a file
    (the test session replaces onnxruntime with a stub)."""
    module = "video_grouper.inference.runtime_select"
    out = tmp_path / "report.json"
    done = subprocess.run(
        [sys.executable, "-m", module, runtime_select.REPORT_ARG, str(out)],
        env=_env(),
        check=False,
    )
    report = json.loads(out.read_text(encoding="utf-8"))
    assert done.returncode == 0, report
    assert report["output_ok"] is True
    assert report["execution"]["runtime"]["name"] == "onnxruntime"
    assert report["selection"]["build"] == "installed"
    out = tmp_path / "probe.json"
    done = subprocess.run(
        [sys.executable, "-m", module, runtime_select.PROBE_ARG, str(out)],
        env=_env(),
        check=False,
    )
    probe = json.loads(out.read_text(encoding="utf-8"))
    assert ("providers" in probe) or ("error" in probe)
    assert done.returncode in (0, 1)


def test_a_failing_command_still_exits_with_a_result(tmp_path, monkeypatch):
    def broken(_out):
        raise RuntimeError("boom")

    monkeypatch.setattr(runtime_select, "runtime_report", broken)
    out = tmp_path / "r.json"
    assert runtime_select.command([runtime_select.REPORT_ARG, str(out)]) == 2
    assert "boom" in out.read_text(encoding="utf-8")


def test_every_session_is_opened_through_create_ort_session():
    """Sessions opened elsewhere would skip the DirectML lock and device choice."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "video_grouper"
    offenders = [
        str(path.relative_to(root))
        for path in root.rglob("*.py")
        if path.name != "ort_cuda.py"
        and "InferenceSession(" in path.read_text(encoding="utf-8", errors="ignore")
    ]
    assert not offenders


def test_directml_runs_on_the_chosen_adapter(monkeypatch):
    seen = {}

    class Cpu:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    def opened(_model, providers, **_kwargs):
        seen["providers"] = providers
        return Cpu()

    class FakeOrt:
        get_available_providers = staticmethod(lambda: ["DmlExecutionProvider"])
        InferenceSession = staticmethod(opened)

    monkeypatch.setattr(runtime_select, "directml_device", lambda: 1)
    ort_cuda.create_ort_session(
        FakeOrt, b"m", providers=["DmlExecutionProvider", "CPUExecutionProvider"]
    )
    assert seen["providers"] == [
        ("DmlExecutionProvider", {"device_id": "1"}),
        "CPUExecutionProvider",
    ]


def test_the_stronger_adapter_is_chosen(monkeypatch):
    adapters = [
        {"index": 0, "software": False, "dedicated_mb": 128},
        {"index": 1, "software": False, "dedicated_mb": 6144},
        {"index": 2, "software": True, "dedicated_mb": 0},
    ]
    monkeypatch.setattr(runtime_select, "directx_adapters", lambda: adapters)
    assert runtime_select.directml_device() == 1
    monkeypatch.setattr(runtime_select, "directx_adapters", lambda: [])
    assert runtime_select.directml_device() == 0


def test_the_device_is_looked_up_once(monkeypatch):
    from video_grouper.inference import ball_detector

    calls = []
    monkeypatch.setattr(ball_detector, "_gpu_name", lambda: calls.append(1) or "GPU")
    ball_detector._device_name.cache_clear()
    try:
        for _ in range(3):
            ball_detector.runtime_identity(["CUDAExecutionProvider"])
    finally:
        ball_detector._device_name.cache_clear()
    assert calls == [1]


def test_a_slow_cuda_test_keeps_cuda(fresh, monkeypatch, tmp_path):
    folder = _fake_build(tmp_path / "directml")
    monkeypatch.setenv(runtime_select.ENV_DIRECTML, str(folder))
    monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
    monkeypatch.setattr(runtime_select, "nvidia_device_count", lambda: -1)
    monkeypatch.setattr(
        runtime_select,
        "cuda_runs",
        lambda: (False, "the CUDA test did not finish in 90s"),
    )
    before = len(sys.meta_path)
    chosen = runtime_select.select_onnx_runtime()
    assert chosen.build == "cuda"
    assert len(sys.meta_path) == before


def test_a_broken_bundle_never_falls_back_to_the_other_build(tmp_path):
    folder = tmp_path / "directml"
    folder.mkdir()
    script = textwrap.dedent(
        f"""
        import sys
        from pathlib import Path
        from video_grouper.inference import runtime_select as rs
        rs._windows = lambda: True
        rs._use_directml(Path({str(folder)!r}))
        try:
            import onnxruntime
        except ImportError as exc:
            print("refused:", exc)
        else:
            print("imported", onnxruntime.__file__)
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=_env()
    )
    assert "refused: the DirectML build is missing" in done.stdout, done.stdout


@pytest.mark.skipif(sys.platform != "win32", reason="the service is Windows-only")
def test_the_service_hands_its_flags_to_the_runtime_commands(monkeypatch):
    pytest.importorskip("servicemanager")
    from video_grouper.service import main as service_main

    seen = []
    monkeypatch.setattr(runtime_select, "command", lambda argv: seen.append(argv) or 7)
    for flag in (runtime_select.PROBE_ARG, runtime_select.REPORT_ARG):
        monkeypatch.setattr(sys, "argv", ["SoccerCamService.exe", flag, "out.json"])
        with pytest.raises(SystemExit) as stopped:
            service_main.main()
        assert stopped.value.code == 7
    assert seen == [
        [runtime_select.PROBE_ARG, "out.json"],
        [runtime_select.REPORT_ARG, "out.json"],
    ]


def test_the_frozen_service_tests_cuda_with_its_own_executable(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", "C:/SoccerCam/SoccerCamService.exe")
    assert runtime_select._probe_command("r.json") == [
        "C:/SoccerCam/SoccerCamService.exe",
        runtime_select.PROBE_ARG,
        "r.json",
    ]
