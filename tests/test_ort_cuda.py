from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training.tools import gpu_stage_bench
from video_grouper.inference import ball_detector, detr_detector, ort_cuda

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
