"""A model from memory, such as a decrypted licensed one, on a Mac's chips.

Core ML only reads models from files, so for the time of opening it the model lies unencrypted in a folder that only
this user can read. macOS also keeps the model as compiled for the graphics chip, with its weights, in the program's
cache folder. Both copies are deleted as soon as the model is open; it goes on running without them. What a program
that was killed in between left behind is deleted at the next start and before the next such model is opened.
"""

import contextlib
import logging
import os
import shutil
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

logger = logging.getLogger(__name__)

_PREFIX = "soccer-cam-model-"


def allowed() -> bool:
    """Whether licensed models may use Core ML. Only in the built app: a Python started from source shares macOS's
    cache folder with every other Python program, so what is ours in it is not known."""
    return sys.platform == "darwin" and getattr(sys, "frozen", False)


def _compiled_by_macos() -> list[Path]:
    """What macOS keeps of the models the built app has opened."""
    if not allowed():
        return []
    import pwd

    from video_grouper.mac.main import BUNDLE_ID

    # Not Path.home(): macOS does not go by the HOME setting here.
    home = Path(pwd.getpwuid(os.getuid()).pw_dir)  # type: ignore[attr-defined]
    cache = home / "Library" / "Caches" / BUNDLE_ID / "com.apple.e5rt.e5bundlecache"
    return list(cache.glob("*/*"))


@contextlib.contextmanager
def private_folder() -> Iterator[Path]:
    """A folder for one model while it is opened. It and macOS's copy are gone afterwards."""
    import fcntl

    remove_leftovers()
    folder = Path(tempfile.mkdtemp(prefix=_PREFIX))  # only this user can open it
    # Held while the folder is in use, and let go by macOS however the program ends.
    lock = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)  # type: ignore[attr-defined]
        yield folder
    finally:
        _remove(folder)
        os.close(lock)


def remove_leftovers() -> None:
    """Delete the folders of programs that ended while they opened a model."""
    if sys.platform != "darwin":
        return
    import fcntl

    for folder in Path(tempfile.gettempdir()).glob(f"{_PREFIX}*"):
        try:
            lock = os.open(folder, os.O_RDONLY)
        except OSError:  # just removed by its own program, or not ours
            continue
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:  # in use
            continue
        else:
            logger.info("Removing a model that an ended program left in %s", folder)
            _remove(folder)
        finally:
            os.close(lock)


def _remove(folder: Path) -> None:
    """Delete the folder, and before it what macOS compiled since it was made: should this be cut short, the folder
    is still there for the next start to find."""
    with contextlib.suppress(FileNotFoundError):
        made = folder.stat().st_birthtime
        for entry in _compiled_by_macos():
            with contextlib.suppress(FileNotFoundError):
                if entry.stat().st_mtime >= made - 1:  # another model's is made anew
                    _delete(entry)
        _delete(folder)


def _delete(folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)
    if folder.exists():
        logger.warning("A model's unencrypted copy could not be deleted: %s", folder)
