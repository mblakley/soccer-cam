"""The small model of the fast ball search on a Mac's Neural Engine.

The Neural Engine only calculates with 16-bit numbers and fixed sizes, so the Mac app comes with a copy of the model
made that way (``scripts/make_neural_engine_copy.py``). It is used only when it finds the same drawn balls as the
original does on the processor. Otherwise the original runs on the graphics chip, checked in the same way, and when
that fails too the caller opens it as on any other computer.
"""

import logging
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from video_grouper.inference.hare_search import BATCH, crop_input
from video_grouper.inference.ort_cuda import compiled_copy_folder

logger = logging.getLogger(__name__)

COPY_FILE = "hare-neural-engine.onnx"
SOURCE_KEY = "source_sha256"  # the copy says which original it was made from
COPY_BATCH = 32  # crops a run; the Neural Engine is a third faster than with 8
#: how far a result may be from the original's, for scores and positions from 0 to 1. Measured on real pictures:
#: 0.004 on the Neural Engine, 0 on the graphics chip.
TOLERANCE = 0.02
CUT_THREADS = 4  # more were not faster on an M5
_PROVIDER = "CoreMLExecutionProvider"
_OUTPUTS = ["heat", "offset"]


def drawn_balls(spec: dict, count: int) -> np.ndarray:
    """Model input: a white disc moving over noisy grass in every crop, somewhere else in each."""
    random, size = np.random.default_rng(0), spec["crop"]
    offsets = list(spec["offsets"])
    crops = np.empty(
        (count, 3 + 2 * sum(o != 0 for o in offsets), size, size), np.float32
    )
    for crop in crops:
        noise = random.integers(-12, 13, (size, size, 3))
        grass = (np.array((60, 120, 70)) + noise).astype(np.uint8)
        x, y = random.uniform(size / 4, size * 3 / 4, 2)
        step = random.uniform(-6, 6, 2)
        radius = int(random.integers(3, 9))
        views = {}
        for offset in offsets:
            place = int(x + offset * step[0]), int(y + offset * step[1])
            views[offset] = grass.copy()
            cv2.circle(views[offset], place, radius, (235, 240, 238), -1, cv2.LINE_AA)
        crop_input(views, offsets, crop)
    return crops


def open_on_mac(folder: Path, spec: dict) -> tuple[Any, int] | None:
    """The model of ``folder`` on one of the Mac's chips and the crops it takes a run, or None."""
    if sys.platform != "darwin":
        return None
    import onnxruntime as ort

    if _PROVIDER not in ort.get_available_providers():
        return None
    model = folder / "hare.onnx"
    crops = drawn_balls(spec, COPY_BATCH)
    original = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    expected = original.run(_OUTPUTS, {"crops": crops})
    for path, units, batch in (
        (folder / COPY_FILE, "CPUAndNeuralEngine", COPY_BATCH),
        (model, "CPUAndGPU", BATCH),
    ):
        chip = "Neural Engine" if path != model else "graphics chip"
        if not path.is_file():
            continue
        try:
            session = _open(ort, path, units, batch, spec["crop"])
            made_from = session.get_modelmeta().custom_metadata_map.get(SOURCE_KEY)
            if path != model and made_from != sha256(model.read_bytes()).hexdigest():
                raise ValueError("the copy was made from another model")
            for at in range(0, COPY_BATCH, batch):
                got = session.run(_OUTPUTS, {"crops": crops[at : at + batch]})
                for ours, theirs in zip(got, expected, strict=True):
                    apart = float(np.abs(ours - theirs[at : at + batch]).max())
                    if not apart <= TOLERANCE:
                        raise ValueError(f"a result is {apart:.3f} from the original's")
        except Exception as exc:  # noqa: BLE001 -- ONNX Runtime has its own errors
            logger.warning(
                "detect: the small model cannot use the %s: %s", chip, str(exc)[:300]
            )
            continue
        logger.info("detect: the small model runs on the %s", chip)
        return session, batch
    return None


def _open(ort: Any, path: Path, units: str, batch: int, size: int) -> Any:
    options = ort.SessionOptions()
    for name, length in (("n", batch), ("h", size), ("w", size)):
        options.add_free_dimension_override_by_name(name, length)
    settings = {
        "ModelFormat": "MLProgram",
        "MLComputeUnits": units,
        "RequireStaticInputShapes": "1",
        "ModelCacheDirectory": str(compiled_copy_folder(ort, str(path))),
    }
    return ort.InferenceSession(
        str(path), options, providers=[(_PROVIDER, settings), "CPUExecutionProvider"]
    )
