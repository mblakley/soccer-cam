"""Whether the Soccer-Cam tray app is running on this install.

The tray holds ``tray_agent.lock`` (beside ``config.ini``) for its whole life
and writes its PID into it; a clean exit removes the file. The service uses this
to tell a step handed to the tray that no tray will ever pick up (a
service-only install, nobody signed in to Windows) from one waiting its turn.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from video_grouper.utils.config import Config

logger = logging.getLogger(__name__)

TRAY_LOCK_FILENAME = "tray_agent.lock"


def tray_lock_path(config_path: Path) -> Path:
    return Path(config_path).parent / TRAY_LOCK_FILENAME


def tray_is_running(lock_path: Path) -> bool | None:
    """True if the tray that wrote *lock_path* is still running; None if unknown.

    Windows refuses to read what another program has locked, and the tray's lock
    may or may not cover the PID. A refusal is the lock itself, which ends with
    the tray. Otherwise the PID in the file must be a live process that started before the file
    was written: a PID reused by a later process doesn't count.
    """
    try:
        import psutil
    except ImportError:
        return None
    try:
        with open(lock_path) as lock:
            written = Path(lock_path).stat().st_mtime
            try:
                text = lock.read().strip()
            except PermissionError:
                return True
    except FileNotFoundError:
        return False
    except OSError as exc:
        logger.debug("tray presence: cannot read %s: %s", lock_path, exc)
        return None
    if not text.isdigit():
        return False
    try:
        process = psutil.Process(int(text))
        return process.create_time() <= written + 1.0
    except (psutil.NoSuchProcess, FileNotFoundError, ProcessLookupError):
        # Gone. (On Linux a process that has just exited can surface as its
        # missing /proc entry rather than NoSuchProcess.)
        return False
    except psutil.Error as exc:
        logger.debug("tray presence: cannot inspect PID %s: %s", text, exc)
        return None


def tray_runs_pipeline(config: Config) -> bool:
    """Whether the tray must run a pipeline processor for this install.

    When a configured step runs in the tray, or when AutoCam is set up
    ([AUTOCAM] executable): Team Tech Tools can then ask for any game to be
    re-run with AutoCam, which the service hands to the tray. Cheap metadata
    only: registering the built-in steps in the tray bundle drops the heavy
    ONNX/cv2 ones that fail to import, and nothing here imports them.
    """
    if (config.autocam.executable or "").strip():
        return True
    try:
        import video_grouper.pipeline.register_steps  # noqa: F401
        from video_grouper.pipeline import get_step_meta
    except Exception:
        logger.warning("Tray: could not load pipeline step registry", exc_info=True)
        return False
    for spec in config.pipeline.ordered_steps():
        try:
            meta = get_step_meta(spec.type)
        except ValueError:
            continue
        if meta.runtime == "tray":
            return True
    return False
