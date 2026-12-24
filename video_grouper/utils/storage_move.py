"""When the video folder changes: what Soccer-Cam remembers comes along.

The videos stay where they are. But the folder also holds the YouTube, Google
Drive and Team Tech Tools connections, and which recordings each camera has
already given; without those the service would download everything on the card
again. The service does this as it starts, however the folder was changed. It
notes the folder it uses in ``service_state``, so only the installed Windows
service does it.
"""

import contextlib
import json
import logging
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from video_grouper.api_integrations.ttt_api import (
    read_saved_session,
    resolve_api_base_url,
    saved_session_path,
)
from video_grouper.utils import older_recordings, service_state
from video_grouper.utils.locking import FileLock
from video_grouper.utils.paths import get_camera_state_path
from video_grouper.utils.private_files import write_private

if TYPE_CHECKING:
    from video_grouper.utils.config import Config

logger = logging.getLogger(__name__)

# Copied when the new folder has none of its own.
_COPIED = (
    "older_recordings.json",
    "home_cleanup_state.json",
    "ntfy_service_state.json",
    "ntfy_processed.jsonl",
    "machine_id",
    "ttt/recording-publications.json",
    "ttt/cameras.json",
    "ttt/license_state.json",
)
_COPIED_FOLDERS = ("stitch_calibrations", "plugins/community")
# Moved: a sign-in is not left behind on a drive nobody looks at any more.
_MOVED = ("worker_state.json", "workers/registry.json")
_MOVED_FOLDERS = ("youtube", "google_drive")


def follow(storage: Path, config: "Config") -> None:
    """The service is about to use *storage*. Never raises."""
    try:
        before = service_state.read(service_state.STORAGE_IN_USE)
        if before and not _same(Path(before), storage):
            logger.info("The video folder changed from %s to %s", before, storage)
            _carry_over(Path(before), storage, config)
        if before != str(storage):
            service_state.write(service_state.STORAGE_IN_USE, str(storage))
        note_progress(storage)
    except Exception as exc:  # noqa: BLE001 -- recording goes on without it
        logger.error("Could not take everything over to %s: %s", storage, exc)


def note_progress(storage: str | Path) -> None:
    """Note outside the folder how far each camera was downloaded. Never raises."""
    # OSError: no such note here, or not allowed (only the installed service is).
    with contextlib.suppress(OSError, ValueError, AttributeError):
        text = Path(get_camera_state_path(str(storage))).read_text(encoding="utf-8")
        reached = {
            camera: entry["latest_video_time"]
            for camera, entry in json.loads(text).items()
            if isinstance(entry, dict) and entry.get("latest_video_time")
        }
        service_state.write(service_state.CAMERA_PROGRESS, json.dumps(reached))


def _noted_progress() -> dict[str, str]:
    try:
        noted = json.loads(service_state.read(service_state.CAMERA_PROGRESS) or "{}")
    except ValueError:
        return {}
    return noted if isinstance(noted, dict) else {}


def _same(one: Path, other: Path) -> bool:
    return os.path.normcase(os.path.realpath(one)) == os.path.normcase(
        os.path.realpath(other)
    )


def _carry_over(old: Path, new: Path, config: "Config") -> None:
    if not _take_camera_state(old, new):
        logger.warning(
            "%s can't be read. Going on after the last recording that was "
            "downloaded; earlier ones can be chosen on the dashboard",
            old,
        )
        older_recordings.go_on_from(str(new), config, _noted_progress())
        return
    for name in _COPIED:
        _each(old / name, new / name, _copy)
    for name in _COPIED_FOLDERS:
        _each(old / name, new / name, _copy_folder)
    moved = [old / name for name in _MOVED]
    for name in _MOVED_FOLDERS:
        moved += sorted(p for p in (old / name).glob("*") if p.suffix != ".lock")
    for path in moved:
        _each(path, new / path.relative_to(old), _move_private)
    move_ttt_session(str(old), str(new), resolve_api_base_url(config.ttt.api_base_url))


def _each(source: Path, target: Path, action: Any) -> None:
    """One that fails does not keep the others back."""
    try:
        if source.exists() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            action(source, target)
    except OSError as exc:
        logger.error("Could not take %s over: %s", source, exc)


def _copy(source: Path, target: Path) -> None:
    if source.is_file():
        shutil.copyfile(source, target)


def _copy_folder(source: Path, target: Path) -> None:
    shutil.copytree(source, target, copy_function=shutil.copyfile)


def _move_private(source: Path, target: Path) -> None:
    if source.is_file():
        write_private(target, source.read_bytes())
        source.unlink()


def _take_camera_state(old: Path, new: Path) -> bool:
    """Merge the old folder's camera state into the new one's: for each camera, the
    one that got further. False when the old one can't be read."""
    try:
        if not old.is_dir():
            return False
        text = Path(get_camera_state_path(str(old))).read_text(encoding="utf-8")
        ours = json.loads(text)
    except FileNotFoundError:
        return True  # nothing recorded yet
    except (OSError, ValueError) as exc:
        logger.error("Could not read the camera state in %s: %s", old, exc)
        return False
    path = Path(get_camera_state_path(str(new)))
    with FileLock(str(path)):
        state: dict[str, Any] = {}
        if path.exists():
            state = json.loads(path.read_text(encoding="utf-8"))
        for camera, entry in ours.items():
            there = state.get(camera)
            if not isinstance(there, dict) or _reached(entry) > _reached(there):
                state[camera] = entry
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=4), encoding="utf-8")
        os.replace(temporary, path)
    return True


def _reached(entry: Any) -> str:
    """Sorts as text: "2026-12-24 09:51:42"."""
    return str((entry or {}).get("latest_video_time") or "")


def move_ttt_session(old_storage: str, new_storage: str, api_base_url: str) -> None:
    """Move the Team Tech Tools sign-in to another storage folder, unless there
    already is one for this endpoint.

    A move, not a copy, under the session's refresh lock: TTT rotates refresh
    tokens, so two copies would let one install spend the token the other
    still holds and be signed out on its next refresh.
    """
    src = saved_session_path(old_storage, api_base_url)
    dst = saved_session_path(new_storage, api_base_url)
    if dst.exists() or src.resolve() == dst.resolve():
        return
    try:
        with FileLock(str(src), timeout=30):
            session = read_saved_session(src, api_base_url)
            if session is None:
                return
            dst.parent.mkdir(parents=True, exist_ok=True)
            with dst.open("x", encoding="utf-8") as output:
                json.dump(session, output)
            src.unlink(missing_ok=True)
    except FileExistsError:
        return
    except (OSError, TimeoutError) as exc:
        logger.warning("Could not move the TTT sign-in to %s: %s", dst, exc)
