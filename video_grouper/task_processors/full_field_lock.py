"""One lock per game for its full-field (``-raw.mp4``) video.

An upload reads the file for an hour or more, and Windows cannot replace a file
that is being read. The upload holds the game's lock; trimming the game again,
or rebuilding a damaged video (see ``corrupt_recovery``), takes it only to put
the new file in place. Other games are never held up.
"""

import asyncio
import filecmp
import logging
import os
from contextlib import asynccontextmanager
from weakref import WeakValueDictionary

from video_grouper.models import DirectoryState
from video_grouper.utils.paths import resolve_path

logger = logging.getLogger(__name__)

# Weak: a game's lock is gone once nobody holds it or waits for it.
_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


def full_field_lock(group_dir: str, storage_path: str) -> asyncio.Lock:
    """The lock for the full-field video of the game in *group_dir*."""
    key = os.path.normcase(os.path.abspath(resolve_path(group_dir, storage_path)))
    lock = _locks.get(key)
    if lock is None:
        lock = _locks[key] = asyncio.Lock()
    return lock


def _same_video(new_path: str, old_path: str) -> bool:
    try:
        return filecmp.cmp(new_path, old_path, shallow=False)
    except OSError:
        return False


@asynccontextmanager
async def replacing_full_field(
    group_dir: str,
    storage_path: str,
    new_path: str,
    old_path: str,
    *,
    rebuilt: bool = False,
):
    """Hold the game's lock while the caller puts *new_path* at *old_path*.

    What was uploaded came from the old file, so its receipt is forgotten and
    the new file uploads; the replaced video stays on YouTube, and its id is
    logged. The receipt stays when a re-trim made the same video again, or when
    the game's tracked video is uploaded too: that pair came from one cut. A
    *rebuilt* video always replaces the damaged one. If the file cannot be
    replaced, the receipt is put back.
    """
    group_dir = str(resolve_path(group_dir, storage_path))
    state = DirectoryState(group_dir, storage_path)
    unchanged = (
        not rebuilt
        and "raw" in state.get_uploaded_videos()
        and await asyncio.to_thread(_same_video, new_path, old_path)
    )
    async with full_field_lock(group_dir, storage_path):
        forgotten = (
            None
            if unchanged
            else state.forget_replaced_full_field(keep_beside_tracked=not rebuilt)
        )
        try:
            yield
        except BaseException:
            if forgotten:
                state.restore_full_field(forgotten)
            raise
    if forgotten:
        logger.warning(
            "UPLOAD: %s has a new full-field video, which uploads in place of "
            "YouTube video %s (still on YouTube; remove it there if unwanted)",
            os.path.basename(group_dir),
            forgotten["uploaded_videos"]["raw"],
        )
