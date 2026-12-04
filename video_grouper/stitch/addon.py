"""The optional camera add-on for seam calibration.

Reading the camera's live warp mesh, writing a calibration to it and pulling
the pre-blend sensor layers all go through a root shell that only the custom
Reolink Duo 3 firmware opens. That code lives with the firmware
(https://github.com/mblakley/reolink-duo3-tweaks), not in Soccer Cam, and is
not installed with it. It is loaded from a checkout of that repository only
when ``SOCCERCAM_CAMERA_ADDON`` names one. Without it, the seam page still
measures a snapshot and proposes a correction; it cannot apply it.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType

ENV_VAR = "SOCCERCAM_CAMERA_ADDON"
FIRMWARE_REPO_URL = "https://github.com/mblakley/reolink-duo3-tweaks"

#: What the page shows when the add-on is off.
HOW_TO_ENABLE = (
    "Applying a calibration to the camera needs the camera add-on, which works "
    "only on the custom Duo 3 firmware. To enable it, clone "
    f"{FIRMWARE_REPO_URL} and set the environment variable {ENV_VAR} to that "
    "folder for the Soccer Cam service, then restart it."
)


class AddonUnavailable(RuntimeError):
    """The camera add-on is off or incomplete; the message says how to enable it."""


def addon_dir() -> Path | None:
    """The firmware checkout named by ``SOCCERCAM_CAMERA_ADDON``, or None."""
    value = os.environ.get(ENV_VAR, "").strip()
    return Path(value) if value else None


def _search_dirs(root: Path) -> list[Path]:
    return [root / "vpe", root / "runtime"]


def check() -> str | None:
    """None when the add-on can be loaded, else why not (with how to enable it)."""
    root = addon_dir()
    if root is None:
        return HOW_TO_ENABLE
    missing = [
        str(p)
        for p in (
            root / "vpe" / "stitch_apply.py",
            root / "vpe" / "seam_capture.py",
            root / "runtime" / "camsh.py",
        )
        if not p.is_file()
    ]
    if missing:
        return (
            f"{ENV_VAR} is set to {root}, but it is not a firmware checkout "
            f"(missing {', '.join(missing)}). {HOW_TO_ENABLE}"
        )
    return None


def load(name: str) -> ModuleType:
    """Import one add-on module (``stitch_apply``, ``seam_capture``, ``camsh``)."""
    problem = check()
    if problem is not None:
        raise AddonUnavailable(problem)
    root = addon_dir()
    assert root is not None
    for d in reversed(_search_dirs(root)):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    return importlib.import_module(name)
