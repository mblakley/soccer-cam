"""Turn off ONNX Runtime's platform telemetry.

Official ONNX Runtime builds on Windows emit trace events through Windows'
own tracing (ETW), which can reach Microsoft depending on the computer's
diagnostic-data settings; ONNX Runtime documents this as on by default.
Soccer-Cam turns it off at startup and in each of the app's model-session
factories, before any session is created. ``disable_telemetry_events`` is a no-op on builds
without telemetry.
"""

from __future__ import annotations

import importlib
import logging
from types import ModuleType

logger = logging.getLogger(__name__)

_done = False


def disable_ort_telemetry(ort: ModuleType | None = None) -> bool:
    """Disable ONNX Runtime telemetry events once per process.

    Pass the imported ``onnxruntime`` module, or None to import it here.
    Returns False (and logs) when the runtime is missing or refuses, so a
    caller never fails because of it.
    """
    global _done
    if _done:
        return True
    try:
        module = ort if ort is not None else importlib.import_module("onnxruntime")
        module.disable_telemetry_events()
    except Exception as exc:  # noqa: BLE001 -- missing or broken runtime
        logger.debug("could not disable ONNX Runtime telemetry: %s", exc)
        return False
    _done = True
    logger.debug("ONNX Runtime telemetry events disabled")
    return True
