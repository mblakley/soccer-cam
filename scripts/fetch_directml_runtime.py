"""Fetch the DirectML build of ONNX Runtime for the Windows bundle.

Downloads one pinned wheel from PyPI, checks its SHA-256, and unpacks its
``onnxruntime`` package (licence and notices included; the model-conversion
tools, which need other libraries, left out) into
``build/runtimes/directml``. ``SoccerCam.spec`` bundles that folder
as ``runtimes/directml``; ``video_grouper.inference.runtime_select`` imports it
on computers without a working NVIDIA card.

Run before PyInstaller:  uv run python scripts/fetch_directml_runtime.py
"""

import hashlib
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

VERSION = "1.24.4"
WHEEL = f"onnxruntime_directml-{VERSION}-cp313-cp313-win_amd64.whl"
URL = (
    "https://files.pythonhosted.org/packages/60/53/"
    "2bd2696fac19cf8ca55496a0bcfe431f3aff9579eabbb0e231dc238acf6f/" + WHEEL
)
SHA256 = "2f1031cb2281e5b27cca9efe0b9399317c7286e4d226f7a79d4ab79bbd94d19e"
ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "build" / "runtimes" / "directml"
KEEP = "onnxruntime/"
LEAVE_OUT = tuple(
    f"onnxruntime/{folder}/"
    for folder in ("datasets", "quantization", "tools", "transformers")
)


def main() -> int:
    marker = TARGET / "SOURCE.txt"
    if marker.is_file() and SHA256 in marker.read_text(encoding="utf-8"):
        print(f"DirectML runtime already unpacked in {TARGET}")
        return 0
    with urllib.request.urlopen(URL, timeout=120) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        print(f"{WHEEL}: SHA-256 {digest} is not the pinned {SHA256}", file=sys.stderr)
        return 1
    if TARGET.exists():
        shutil.rmtree(TARGET)
    TARGET.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(data)) as wheel:
        for name in wheel.namelist():
            if (
                name.startswith(KEEP)
                and not name.startswith(LEAVE_OUT)
                and not name.endswith("/")
            ):
                wheel.extract(name, TARGET)
    for required in ("LICENSE", "ThirdPartyNotices.txt", "__init__.py"):
        if not (TARGET / "onnxruntime" / required).is_file():
            print(f"{WHEEL} has no onnxruntime/{required}", file=sys.stderr)
            return 1
    marker.write_text(f"{URL}\nsha256 {SHA256}\n", encoding="utf-8")
    print(f"unpacked {WHEEL} into {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
