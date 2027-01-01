"""The container images: which GPU provider a session asks for in each, and what
their build checks."""

import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from video_grouper.ball_tracking import secure_loader
from video_grouper.inference import (
    ball_detector,
    field_detector,
    image_check,
    ort_cuda,
    phase_detector,
)

CUDA = "CUDAExecutionProvider"
DML = "DmlExecutionProvider"
MIGRAPHX = "MIGraphXExecutionProvider"
OPENVINO = "OpenVINOExecutionProvider"
CPU = "CPUExecutionProvider"
REPO = Path(__file__).resolve().parents[1]


class FakeOrt:
    """An ONNX Runtime build offering one GPU provider; records what was asked."""

    def __init__(self, gpu: str):
        self.gpu = gpu
        self.asked: list = []

    def get_available_providers(self):
        return [self.gpu, CPU]

    def InferenceSession(self, model, *, providers, **kwargs):  # noqa: N802
        self.asked.append(providers)
        names = [p if isinstance(p, str) else p[0] for p in providers]
        return SimpleNamespace(get_providers=lambda: names)


@pytest.fixture
def linux(monkeypatch, tmp_path):
    """A Linux container with no GPU device; call ``add`` to pass one in."""
    dev, sys_class = tmp_path / "dri", tmp_path / "drm"
    dev.mkdir()
    sys_class.mkdir()
    monkeypatch.setattr(ort_cuda, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(ort_cuda, "_DRM_DEVICES", dev)
    monkeypatch.setattr(ort_cuda, "_DRM_CLASS", sys_class)
    monkeypatch.setattr(ort_cuda, "_AMD_COMPUTE_DEVICE", tmp_path / "kfd")

    def add(vendor: str | None = None, kfd: bool = False) -> None:
        if kfd:
            (tmp_path / "kfd").touch()
        if vendor:
            (dev / "renderD128").touch()
            device = sys_class / "renderD128" / "device"
            device.mkdir(parents=True)
            (device / "vendor").write_text(f"{vendor}\n")

    return SimpleNamespace(add=add)


def _names(providers):
    return [p if isinstance(p, str) else p[0] for p in providers]


@pytest.mark.parametrize("gpu", [CUDA, DML, MIGRAPHX, OPENVINO])
def test_every_model_path_asks_for_the_builds_gpu(monkeypatch, gpu):
    fake = FakeOrt(gpu)
    for module in (ball_detector, field_detector):
        monkeypatch.setattr(module, "ort", fake)
    monkeypatch.setattr(secure_loader, "_onnxruntime", lambda: fake)

    ball_detector.create_session(Path("ball.onnx"))
    field_detector.create_field_session(Path("field.onnx"))

    assert [_names(p)[-1] for p in fake.asked] == [CPU, CPU]
    assert secure_loader._select_providers() == [gpu, CPU]
    assert ort_cuda.gpu_providers(fake) == [gpu]


@pytest.mark.parametrize(
    ("gpu", "present"),
    [(CUDA, {}), (OPENVINO, {"vendor": "0x8086"}), (MIGRAPHX, {"kfd": True})],
)
def test_the_person_model_asks_for_the_containers_gpu(monkeypatch, linux, gpu, present):
    linux.add(**present)
    fake = FakeOrt(gpu)
    monkeypatch.setattr(phase_detector, "ort", fake)
    monkeypatch.setattr(phase_detector, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(phase_detector, "_SESS_CACHE", {})

    phase_detector.sess("person.onnx")

    assert _names(fake.asked[0]) == [gpu, CPU]


def test_the_person_model_on_windows_still_asks_for_directml(monkeypatch):
    monkeypatch.setattr(phase_detector, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(ort_cuda, "sys", SimpleNamespace(platform="linux"))
    fake = FakeOrt(CUDA)
    monkeypatch.setattr(phase_detector, "ort", fake)
    monkeypatch.setattr(phase_detector, "_SESS_CACHE", {})

    phase_detector.sess("person.onnx")

    assert _names(fake.asked[0]) == [DML, CPU]


def test_openvino_is_told_to_use_the_gpu_at_the_models_precision(linux):
    linux.add(vendor="0x8086")
    fake = FakeOrt(OPENVINO)

    ort_cuda.create_ort_session(fake, "m.onnx", providers=[OPENVINO, CPU])

    assert fake.asked[0] == [
        (OPENVINO, {"device_type": "GPU", "precision": "ACCURACY"}),
        CPU,
    ]


@pytest.mark.parametrize(
    ("gpu", "present"),
    [
        (OPENVINO, {}),
        (OPENVINO, {"vendor": "0x1002"}),  # an AMD card in the Intel image
        (MIGRAPHX, {}),
        (MIGRAPHX, {"vendor": "0x1002"}),  # the display device, but no compute
    ],
)
def test_without_its_device_a_provider_is_not_asked_for_and_that_is_reported(
    monkeypatch, linux, gpu, present
):
    linux.add(**present)
    fake = FakeOrt(gpu)
    monkeypatch.setattr(ball_detector, "ort", fake)

    session = ball_detector.create_session(Path("ball.onnx"))

    assert fake.asked[0] == [CPU]
    status = ball_detector.execution_status(session, True)
    assert status["gpu_fallback"] is True
    assert "--device /dev/" in status["warning"]
    assert "DirectML" not in status["warning"]


def test_the_cpu_image_offers_no_gpu(monkeypatch):
    fake = SimpleNamespace(get_available_providers=lambda: ["Azure", CPU])
    assert ort_cuda.gpu_providers(fake) == []


@pytest.mark.parametrize("card", [True, False], ids=["gpu", "no gpu"])
def test_the_cpu_image_says_when_it_was_handed_an_nvidia_gpu(monkeypatch, card):
    fake = SimpleNamespace(get_available_providers=lambda: [CPU])
    monkeypatch.setattr(ball_detector, "ort", fake)
    monkeypatch.setattr(ball_detector, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(ball_detector, "_lists_an_nvidia_gpu", lambda: card)
    session = SimpleNamespace(get_providers=lambda: [CPU])

    status = ball_detector.execution_status(session, True)

    assert status["gpu_fallback"] is card
    assert ("latest-cuda" in status.get("warning", "")) is card
    assert ball_detector.execution_status(session, False)["gpu_fallback"] is False


@pytest.mark.parametrize(
    ("code", "output", "listed"),
    [
        (0, b"GPU 0: NVIDIA card (UUID: GPU-1)\n", True),
        (9, b"NVIDIA-SMI has failed\n", False),
        (0, b"No devices were found\n", False),
    ],
)
def test_an_installed_nvidia_smi_is_not_by_itself_a_card(
    monkeypatch, code, output, listed
):
    monkeypatch.setattr(ball_detector.shutil, "which", lambda _name: "nvidia-smi")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=code, stdout=output),
    )
    assert ball_detector._lists_an_nvidia_gpu.__wrapped__() is listed


@pytest.mark.parametrize(
    "builds", [[], ["onnxruntime", "onnxruntime-openvino"]], ids=["none", "two"]
)
def test_the_image_check_wants_exactly_one_onnx_runtime(monkeypatch, builds):
    monkeypatch.setattr(
        image_check.importlib.metadata,
        "distributions",
        lambda: [SimpleNamespace(metadata={"Name": name}) for name in builds],
    )
    with pytest.raises(AssertionError, match="exactly one|one ONNX Runtime"):
        image_check.check_runtime("cpu")


def test_each_image_pins_an_onnx_runtime_in_the_projects_range():
    """pyproject.toml holds ONNX Runtime below 1.25; the images must not drift."""
    project = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert '"onnxruntime-gpu>=1.24.4,<1.25"' in project
    for variant in image_check.VARIANT_PROVIDERS:
        pins = (REPO / "video_grouper" / "docker" / f"ort-{variant}.txt").read_text()
        versions = re.findall(r"^onnxruntime[\w-]*==([\d.]+)", pins, re.M)
        assert len(versions) == 1 and versions[0].startswith("1.24."), variant
        assert "--hash=sha256:" in pins
