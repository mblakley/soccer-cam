"""Check a container image holds what its variant promises, without a GPU.

``python -m video_grouper.inference.image_check VARIANT`` runs while the image is
built: one ONNX Runtime, the variant's GPU provider with every library it links,
and the Google API descriptions the uploads need. ``--run-model`` also runs the
bundled person model the way the pipeline opens a model, which on a computer
without the GPU shows the fallback to the CPU.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import os
from pathlib import Path

#: The GPU provider each variant's ONNX Runtime must offer.
VARIANT_PROVIDERS = {
    "cpu": None,
    "cuda": "CUDAExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "rocm": "MIGraphXExecutionProvider",
}
_PROVIDER_LIBRARIES = {
    "cuda": "libonnxruntime_providers_cuda.so",
    "openvino": "libonnxruntime_providers_openvino.so",
    "rocm": "libonnxruntime_providers_migraphx.so",
}
# cuDNN opens these itself, at the first model that needs them.
_CUDNN_LIBRARIES = (
    "libcudnn_ops.so.9",
    "libcudnn_cnn.so.9",
    "libcudnn_adv.so.9",
    "libcudnn_graph.so.9",
    "libcudnn_engines_precompiled.so.9",
    "libcudnn_engines_runtime_compiled.so.9",
    "libcudnn_heuristic.so.9",
    "libnvrtc.so.12",
)


def _load(library: str) -> None:
    """Load ``library`` with every symbol bound, so a missing one fails now."""
    # getattr: the type check reads this as Windows, where these do not exist.
    mode = getattr(os, "RTLD_NOW") | getattr(os, "RTLD_GLOBAL")  # noqa: B009
    ctypes.CDLL(library, mode=mode)
    print(f"loaded {library}")


def check_runtime(variant: str) -> None:
    builds = sorted(
        {
            name
            for dist in importlib.metadata.distributions()
            if (name := dist.metadata["Name"].lower()).startswith("onnxruntime")
        }
    )
    assert len(builds) == 1, f"expected one ONNX Runtime build, found {builds}"

    import onnxruntime as ort

    from video_grouper.inference.ort_cuda import gpu_providers

    expected = VARIANT_PROVIDERS[variant]
    offered = gpu_providers(ort)
    assert offered == ([expected] if expected else []), (
        f"{builds[0]} offers {offered}, not {expected}"
    )
    print(f"{builds[0]} {ort.__version__}: {', '.join(ort.get_available_providers())}")

    if variant == "cpu":
        return
    capi = Path(ort.__file__).parent / "capi"
    _load(str(capi / "libonnxruntime_providers_shared.so"))
    _load(str(capi / _PROVIDER_LIBRARIES[variant]))
    if variant == "cuda":
        for library in _CUDNN_LIBRARIES:
            _load(library)
    if variant == "openvino":
        drivers = list(Path("/etc/OpenCL/vendors").glob("*.icd"))
        assert drivers, "no OpenCL driver is registered"
        for driver in drivers:
            _load(driver.read_text().strip())


def check_google_apis() -> None:
    """Build both clients from the descriptions in the package (no network)."""
    from googleapiclient.discovery import build

    for service in ("youtube", "drive"):
        build(service, "v3", developerKey="none", static_discovery=True)
    print("google api descriptions: youtube v3, drive v3")


def run_model(variant: str) -> None:
    import numpy as np

    from video_grouper.inference.ball_detector import create_session, execution_status
    from video_grouper.inference.phase_detector import resolve_person_model

    model = resolve_person_model()
    assert model, "the bundled person model is missing"
    session = create_session(Path(model), use_gpu=True)
    blob = np.zeros((1, 3, 1280, 1280), np.float32)
    outputs = session.run(None, {session.get_inputs()[0].name: blob})
    status = execution_status(session, True)
    print(f"ran {Path(model).name}: output {outputs[0].shape} on {status['providers']}")
    if status["gpu_fallback"]:
        print(f"GPU fallback reported: {status['warning']}")
    if variant == "openvino":
        _run_openvino_on_cpu(model, blob)


def _run_openvino_on_cpu(model: str, blob) -> None:
    """OpenVINO itself runs the model, on its CPU device: no GPU is needed."""
    import onnxruntime as ort

    from video_grouper.inference.ort_cuda import open_openvino_on_cpu

    session = open_openvino_on_cpu(ort, model)
    assert session.get_providers()[0] == "OpenVINOExecutionProvider", (
        f"OpenVINO did not take the model: {session.get_providers()}"
    )
    session.run(None, {session.get_inputs()[0].name: blob})
    print("ran the model through OpenVINO on its CPU device")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("variant", choices=sorted(VARIANT_PROVIDERS))
    parser.add_argument("--run-model", action="store_true")
    args = parser.parse_args(argv)
    check_runtime(args.variant)
    check_google_apis()
    if args.run_model:
        run_model(args.variant)


if __name__ == "__main__":
    main()
