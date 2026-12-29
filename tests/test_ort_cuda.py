import contextlib
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from training.tools import gpu_stage_bench
from video_grouper.inference import (
    ball_detector,
    detr_detector,
    memory_model_mac,
    ort_cuda,
)

CUDA = "CUDAExecutionProvider"
DML = "DmlExecutionProvider"
CPU = "CPUExecutionProvider"


def test_ball_session_preloads_windows_cuda_before_opening_the_model(monkeypatch):
    monkeypatch.setattr(ort_cuda, "sys", SimpleNamespace(platform="win32"))
    events = []
    session = SimpleNamespace(get_providers=lambda: [CUDA, CPU])

    def preload():
        events.append("preload")

    def open_model(model, *, providers, sess_options):
        events.append((model, providers, sess_options))
        return session

    fake_ort = SimpleNamespace(
        get_available_providers=lambda: [CUDA, DML, CPU],
        preload_dlls=preload,
        InferenceSession=open_model,
    )
    monkeypatch.setattr(ball_detector, "ort", fake_ort)
    options = object()
    for model in ("first.onnx", "second.onnx"):
        assert (
            ball_detector.create_session(Path(model), sess_options=options) is session
        )
    assert events == [
        "preload",
        ("first.onnx", [CUDA, DML, CPU], options),
        ("second.onnx", [CUDA, DML, CPU], options),
    ]


@pytest.mark.parametrize("eligible", [False, True])
def test_ball_session_uses_cuda_graph_only_for_static_box_models(monkeypatch, eligible):
    model = Path("test.onnx")
    stock = SimpleNamespace(get_providers=lambda: [CUDA, CPU])
    floating = "tensor(float)"
    graph = SimpleNamespace(
        get_providers=lambda: [CUDA, CPU],
        get_provider_options=lambda: {
            CUDA: {"enable_cuda_graph": "1", "device_id": "0"}
        },
        get_inputs=lambda: [SimpleNamespace(shape=[1, 3, 512, 512], type=floating)],
        get_outputs=lambda: [
            SimpleNamespace(shape=[1, 300, 4], type=floating),
            SimpleNamespace(
                shape=[1, 300, 1 if eligible else "classes"], type=floating
            ),
        ],
    )
    graph_open = Mock(return_value=graph)
    stock_open = Mock(return_value=stock)
    monkeypatch.setattr(
        ball_detector.ort, "get_available_providers", lambda: [CUDA, CPU]
    )
    monkeypatch.setattr(detr_detector, "create_ort_session", graph_open)
    monkeypatch.setattr(ball_detector, "create_ort_session", stock_open)

    assert ball_detector.create_session(model, cuda_graph=True) is (
        graph if eligible else stock
    )
    graph_open.assert_called_once_with(
        ball_detector.ort,
        str(model),
        providers=[(CUDA, {"enable_cuda_graph": "1"}), CPU],
        sess_options=None,
    )
    if eligible:
        stock_open.assert_not_called()
    else:
        stock_open.assert_called_once_with(
            ball_detector.ort, str(model), providers=[CUDA, CPU]
        )


@pytest.mark.parametrize(
    ("platform", "requested", "available"),
    [
        ("linux", [CUDA, CPU], [CUDA, CPU]),
        ("win32", [CPU], [CUDA, CPU]),
        ("win32", [DML, CPU], [CUDA, DML, CPU]),
        ("win32", [CUDA, DML, CPU], [DML, CPU]),
    ],
)
def test_preload_only_for_an_available_windows_cuda_provider(
    monkeypatch, platform, requested, available
):
    monkeypatch.setattr(ort_cuda, "sys", SimpleNamespace(platform=platform))
    ort = SimpleNamespace(
        get_available_providers=lambda: available,
        preload_dlls=Mock(),
        InferenceSession=Mock(),
    )
    model = b"model bytes"
    assert ort_cuda.create_ort_session(ort, model, providers=requested) is (
        ort.InferenceSession.return_value
    )
    ort.preload_dlls.assert_not_called()
    ort.InferenceSession.assert_called_once_with(model, providers=requested)


@pytest.mark.parametrize("preload_api", [False, True])
def test_windows_preload_failure_keeps_optional_fallback(
    monkeypatch, caplog, preload_api
):
    monkeypatch.setattr(ort_cuda, "sys", SimpleNamespace(platform="win32"))
    session = SimpleNamespace(get_providers=lambda: [DML, CPU])
    ort = SimpleNamespace(
        get_available_providers=lambda: [CUDA, DML, CPU],
        InferenceSession=Mock(return_value=session),
    )
    if preload_api:
        ort.preload_dlls = Mock(side_effect=OSError("DLL load failed"))

    opened = ort_cuda.create_ort_session(ort, b"model", providers=[CUDA, DML, CPU])
    # DirectML sessions come back wrapped so their runs never overlap.
    assert isinstance(opened, ort_cuda.OneAtATime)
    assert opened._session is session
    if preload_api:
        ort.preload_dlls.assert_called_once_with()
        assert "DLL load failed" in caplog.text
    assert "could not activate Windows CUDA" in caplog.text
    assert "onnxruntime-gpu build" in caplog.text


@pytest.mark.parametrize("has_shared_bootstrap", [True, False])
def test_windows_bench_checks_fallback_with_cuda_options(
    monkeypatch, has_shared_bootstrap
):
    monkeypatch.setattr(ort_cuda, "sys", SimpleNamespace(platform="win32"))
    ort = ball_detector.ort
    monkeypatch.setattr(ort, "get_available_providers", lambda: [CUDA, CPU])
    preload = Mock()
    monkeypatch.setattr(ort, "preload_dlls", preload, raising=False)
    if not has_shared_bootstrap:
        monkeypatch.delattr(ball_detector, "create_ort_session")

    def fallback(model, *, providers):
        if has_shared_bootstrap:
            preload.assert_called_once_with()
        else:
            preload.assert_not_called()
        assert model == "model.onnx"
        assert providers == [(CUDA, {"use_tf32": "0"}), CPU]
        return SimpleNamespace(get_providers=lambda: [CPU])

    monkeypatch.setattr(ort, "InferenceSession", fallback)
    with pytest.raises(SystemExit, match="refusing"):
        gpu_stage_bench.open_session(
            Path("model.onnx"), cpu=False, cuda_options={"use_tf32": "0"}
        )


COREML = "CoreMLExecutionProvider"


def _core_ml_ort(ours, theirs, opened):
    """An ONNX Runtime whose Core ML gives *ours* and whose CPU gives *theirs*."""

    def open_model(model, *, providers):
        names = [p if isinstance(p, str) else p[0] for p in providers]
        opened.append(providers)
        value = SimpleNamespace(name="x", shape=[1, 4], type="tensor(float)")
        return SimpleNamespace(
            get_providers=lambda: names,
            get_inputs=lambda: [value],
            run=lambda wanted, feed: [ours if COREML in names else theirs],
            end_profiling=lambda: None,
        )

    return SimpleNamespace(
        __version__="1",
        get_available_providers=lambda: [COREML, CPU],
        InferenceSession=open_model,
    )


@pytest.mark.parametrize("right", [True, False])
def test_core_ml_is_used_only_when_it_agrees_with_the_cpu(
    tmp_path, monkeypatch, caplog, right
):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(ort_cuda.platform, "mac_ver", lambda: ("27.0", (), ""))
    theirs = np.arange(40, dtype=np.float32).reshape(1, 10, 4) + 1
    ours = theirs.copy()
    ours[0, :2] *= 2  # near-equal rows may change places
    if not right:
        ours[0, :6] *= 2
    model = tmp_path / "model.onnx"
    model.write_bytes(b"a model")
    opened = []
    ort = _core_ml_ort(ours, theirs, opened)

    session = ort_cuda.create_ort_session(ort, str(model), providers=[COREML, CPU])

    assert (COREML in session.get_providers()) is right
    name, options = opened[0][0]
    assert name == COREML
    # Other settings were measured to give wrong player boxes without an error.
    assert options["ModelFormat"] == "MLProgram"
    assert options["MLComputeUnits"] == "CPUAndGPU"
    assert Path(options["ModelCacheDirectory"]).is_dir() is right
    assert ("Core ML" in caplog.text) is not right


def _in_folder(monkeypatch, folder):
    """A model from memory is opened in *folder*, on every system."""

    @contextlib.contextmanager
    def private_folder():
        folder.mkdir()
        yield folder
        shutil.rmtree(folder)

    monkeypatch.setattr(memory_model_mac, "private_folder", private_folder)


@pytest.mark.parametrize("right", [True, False])
def test_a_model_from_memory_leaves_no_copy(tmp_path, monkeypatch, right):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    _in_folder(monkeypatch, tmp_path / "private")
    result = np.ones((1, 10, 4), np.float32)
    opened = []
    ort = _core_ml_ort(result if right else result * 2, result, opened)
    session = ort_cuda.create_ort_session(ort, b"a model", providers=[COREML, CPU])
    assert (COREML in session.get_providers()) is right
    used = Path(opened[0][0][1]["ModelCacheDirectory"])
    assert used == tmp_path / "private" / "model"
    assert not list(tmp_path.iterdir())


def test_a_broken_compiled_copy_is_removed_and_the_model_opened_without(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(ort_cuda.platform, "mac_ver", lambda: ("27.0", (), ""))
    result = np.ones((1, 10, 4), np.float32)
    ort = _core_ml_ort(result, result, [])
    working = ort.InferenceSession

    def open_model(model, *, providers):
        if any("ModelCacheDirectory" in p[1] for p in providers if len(p) == 2):
            raise RuntimeError("half a model")
        return working(model, providers=providers)

    ort.InferenceSession = open_model
    model = tmp_path / "model.onnx"
    model.write_bytes(b"a model")
    session = ort_cuda.create_ort_session(ort, str(model), providers=[COREML, CPU])
    assert COREML in session.get_providers()
    assert not list((tmp_path / "Library/Caches/Soccer-Cam/models").iterdir())


def test_a_model_core_ml_cannot_compile_runs_on_the_cpu(tmp_path, monkeypatch):
    _in_folder(monkeypatch, tmp_path / "private")
    result = np.ones((1, 10, 4), np.float32)
    ort = _core_ml_ort(result, result, [])
    working = ort.InferenceSession

    def open_model(model, *, providers):
        if providers != [CPU]:
            raise RuntimeError("Error compiling model")
        return working(model, providers=providers)

    ort.InferenceSession = open_model
    session = ort_cuda.create_ort_session(ort, b"a model", providers=[COREML, CPU])
    assert session.get_providers() == [CPU]


def test_a_model_core_ml_cannot_run_runs_on_the_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(ort_cuda.platform, "mac_ver", lambda: ("27.0", (), ""))
    result = np.ones((1, 10, 4), np.float32)
    ort = _core_ml_ort(result, result, [])
    working = ort.InferenceSession

    def open_model(model, *, providers):
        session = working(model, providers=providers)
        if providers != [CPU]:
            session.run = Mock(side_effect=RuntimeError("prediction failed"))
        return session

    ort.InferenceSession = open_model
    model = tmp_path / "model.onnx"
    model.write_bytes(b"a model")
    session = ort_cuda.create_ort_session(ort, str(model), providers=[COREML, CPU])
    assert session.get_providers() == [CPU]
    assert not list((tmp_path / "Library/Caches/Soccer-Cam/models").iterdir())


@pytest.mark.parametrize("asked", [True, False])
def test_the_cpu_is_a_fault_on_a_mac_only_when_core_ml_was_asked(monkeypatch, asked):
    """A licensed model is not given to Core ML: nothing went wrong."""
    monkeypatch.setattr(
        ball_detector.ort, "get_available_providers", lambda: [COREML, CPU]
    )
    session = SimpleNamespace(get_providers=lambda: [CPU])
    if asked:
        session.core_ml_asked = True
    assert ball_detector.execution_status(session)["gpu_fallback"] is asked
