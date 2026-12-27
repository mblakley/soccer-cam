"""Let the person who installed Soccer-Cam rename, change and delete their games.

The service makes the game folders, so they are its own, and in ``C:\\ProgramData``
other accounts may only read them. This adds that person to the access list of each
game folder and of what is in it; what is made there later inherits it.

Only the game folders: the folder around them also holds passwords and sign-ins,
which stay as ``private_files.py`` keeps them.

The service does this for what it owns. The installer does it too, for games an
earlier version saved as SYSTEM. It has administrator rights, so every change goes
through a handle that is checked first (``service_access.opened_in_place``).
"""

import contextlib
import logging
import os
import re
import shutil
import sys
import uuid
from collections.abc import Iterable, Iterator
from pathlib import Path

from video_grouper.utils import private_files, service_access

logger = logging.getLogger(__name__)

# "2026.12.26-10.00.00" while a game is new, "2026.12.26 - vs Fairport (home)" among
# the finished ones, and the highlight reels.
_GAMES = re.compile(r"\d{4}\.\d{2}\.\d{2}\b.*|highlights", re.IGNORECASE)
# What a signed-in person belongs to: Everyone, Authenticated Users, Users, Interactive.
_THEIR_GROUPS = {"S-1-1-0", "S-1-5-11", "S-1-5-32-545", "S-1-5-4"}


def let_person_in(folders: Iterable[Path], *, everything: bool = False) -> bool:
    """Give the person the games in *folders*, which must have their links resolved.
    A game folder that is theirs already is only looked into with *everything*.
    False while it is not known who the person is. Never raises."""
    if sys.platform != "win32":
        return True
    person = private_files._recorded_user()
    if person is None:
        return False
    for folder in folders:
        try:
            if not service_access.keeps_access_lists(folder):
                continue
            entries = list(os.scandir(folder))
        except OSError as exc:  # a drive that is not plugged in
            logger.debug("No games in %s: %s", folder, exc)
            continue
        # To see the games and give one another name. Mostly every user may.
        if _add(folder, person, service_access.NEW_FOLDERS, inherited="") is None:
            continue
        for entry in entries:
            if _GAMES.fullmatch(entry.name) and entry.is_dir(follow_symlinks=False):
                _give(Path(entry.path), person, everything)
    return True


def _give(folder: Path, person: str, everything: bool) -> None:
    # The folder first: what is made in it from now on inherits the entry.
    added = _add(folder, person, service_access.MODIFY, inherited="OICI")
    if added is None or not (added or everything):
        return
    try:
        entries = list(os.scandir(folder))
    except OSError as exc:
        logger.debug("Could not look into %s: %s", folder, exc)
        return
    for entry in entries:
        if entry.is_dir(follow_symlinks=False):
            _give(Path(entry.path), person, True)
        else:
            _add(Path(entry.path), person, service_access.MODIFY, inherited="")


def _add(path: Path, person: str, rights: int, inherited: str) -> bool | None:
    """Add the person to one access list, unless they have *rights* already. Whether
    it was changed; None for a link, which is not followed."""
    import pywintypes

    try:
        with service_access.opened_in_place(path, path) as handle:
            if service_access.allows(
                handle, bool(inherited), {person, *_THEIR_GROUPS}, rights
            ):
                return False
            service_access.add_entry(handle, f"(A;{inherited};{rights:#x};;;{person})")
            return True
    except service_access.NotInPlace:
        return None
    except (OSError, pywintypes.error) as exc:  # not the service's own, or gone
        logger.debug("Could not give the person %s: %s", path, exc)
        return False


@contextlib.contextmanager
def scratch_folder(parent: Path, prefix: str) -> Iterator[Path]:
    """A temporary folder for a file that is then moved into *parent*. A file keeps
    its access list when it moves, and Python's own temporary folders are closed to
    everyone but their maker."""
    folder = parent / f"{prefix}{uuid.uuid4().hex}"
    folder.mkdir()
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)
