"""Recordings a camera already held when it was set up here.

A new install does not download what is already on the camera. Setup stores the
moment it finished, per camera, in ``camera_state.json`` (:func:`remember_setup`);
until the camera has a watermark, the poller takes only recordings made after it.
The older ones are listed in ``older_recordings.json``, where the dashboard marks
those the person picks and the poller queues them.

A camera with no stored moment is one set up before this existed (or written into
config.ini by hand): everything on it is fetched, as it always was.

Times are naive and in the camera's own clock, like the watermark.
"""

import json
import logging
import os
from datetime import UTC, datetime, timedelta
from typing import Any

import pytz

from video_grouper.models import DirectoryState
from video_grouper.utils.config import CameraConfig, Config
from video_grouper.utils.locking import FileLock
from video_grouper.utils.paths import get_camera_state_path, get_older_recordings_path

logger = logging.getLogger(__name__)

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
# Files this close together are one recording: the poller's grouping rule.
GROUP_GAP_SECONDS = 5
# A recording in progress when setup finished is taken from its start, which is
# looked for at most this far back: longer than a game, but not all of what an
# always-recording camera has filmed since it was plugged in.
IN_PROGRESS_REACH = timedelta(hours=4)

# A listed file's ``status``.
AVAILABLE = "available"
PICKED = "picked"  # chosen on the dashboard, not yet taken up by the poller
QUEUED = "queued"


# ── The moment setup finished ─────────────────────────────────────────


def _load(path: str) -> dict[str, Any]:
    """The file's JSON object; {} when it is missing or is not one."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return {}
    except ValueError:
        logger.error("%s is not valid JSON", path)
        return {}
    return data if isinstance(data, dict) else {}


def _read(path: str) -> dict[str, Any]:
    """:func:`_load` under the file's lock. Raises OSError (TimeoutError
    included) when it could not be looked at."""
    if not os.path.exists(path):
        return {}
    with FileLock(path):
        return _load(path)


def _write(path: str, data: dict[str, Any]) -> None:
    """Replace the file whole. The caller holds its FileLock."""
    temp_path = path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    os.replace(temp_path, path)


def _update_camera_state(storage_path: str, camera: str, **values: Any) -> None:
    path = get_camera_state_path(storage_path)
    with FileLock(path):
        state: dict[str, Any] = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                state = json.load(f)
        state.setdefault(camera, {}).update(values)
        _write(path, state)


def _used_before(storage_path: str, name: str, *, only_camera: bool) -> bool:
    """Whether this storage folder holds anything this camera recorded: then
    nothing may be left out of what it has always fetched. For the only camera,
    anything at all counts, as an earlier install may have named it otherwise."""
    state = _read(get_camera_state_path(storage_path))
    seen = {
        camera.lower()
        for camera, entry in state.items()
        if isinstance(entry, dict) and entry.get("latest_video_time")
    }
    for entry in os.listdir(storage_path):
        group = os.path.join(storage_path, entry)
        if os.path.isfile(os.path.join(group, "state.json")):
            if only_camera:
                return True
            seen |= {owner.lower() for owner in DirectoryState(group).camera_names}
    return bool(seen) if only_camera else name.lower() in seen


def _moment_now(config: Config) -> dict[str, str]:
    utc = datetime.now(UTC)
    # The poller compares camera times with this computer's clock and, elsewhere,
    # with [APP] timezone. They differ in a container running in UTC: the earlier
    # one never leaves out a recording made after setup.
    moments = [datetime.now()]
    try:
        zone = pytz.timezone(config.app.timezone)
        moments.append(utc.astimezone(zone).replace(tzinfo=None))
    except pytz.UnknownTimeZoneError:
        pass
    return {
        "first_recording_time": min(moments).strftime(TIME_FORMAT),
        "setup_finished_at": utc.isoformat(),
    }


def remember_setup(
    storage_path: str, config: Config, name: str, configured: list[CameraConfig]
) -> None:
    """Setup is finishing for camera ``name``: store this moment, unless the
    camera was used here before. ``configured`` is the cameras there were.

    Never raises: with nothing stored, everything on the camera is fetched."""
    camera = next((c for c in config.cameras if c.name.lower() == name.lower()), None)
    if camera is None or any(c.name.lower() == name.lower() for c in configured):
        return
    try:
        os.makedirs(storage_path, exist_ok=True)
        state = _read(get_camera_state_path(storage_path))
        if (state.get(camera.name) or {}).get("first_recording_time"):
            return
        moment = _moment_now(config)
        for other in configured:
            if other.device_ip == camera.device_ip or (
                camera.serial and other.serial == camera.serial
            ):
                # The same camera under a new name: its own moment, if any.
                known = state.get(other.name) or {}
                if not known.get("first_recording_time"):
                    return
                moment = {key: known[key] for key in moment}
        if not _used_before(storage_path, name, only_camera=not configured):
            _update_camera_state(storage_path, camera.name, **moment)
    except Exception as exc:  # noqa: BLE001 -- must not fail setup
        logger.error("Could not store when %s was set up: %s", name, exc)


def go_on_from(storage_path: str, config: Config, reached: dict[str, str]) -> None:
    """The folder with the earlier recordings is gone. Take up each camera where it
    was (*reached*: name -> latest_video_time), or from now when that is not known.
    What came before may already be online, so it is only offered on the dashboard.
    Cameras this folder already knows keep what is stored."""
    known = _read(get_camera_state_path(storage_path))
    for camera in config.cameras:
        entry = known.get(camera.name) or {}
        if entry.get("latest_video_time") or entry.get("first_recording_time"):
            continue
        values: dict[str, Any] = dict(_moment_now(config))
        if parse_time(reached.get(camera.name)):
            # In the camera's own clock already.
            values["latest_video_time"] = reached[camera.name]
            values["first_recording_time"] = reached[camera.name]
            values["clock_compared"] = True
        _update_camera_state(storage_path, camera.name, **values)


def first_recording_time(storage_path: str, camera: str) -> datetime | None:
    """Recordings that ended by this are left on the camera. None: no limit.
    Raises when the state could not be looked at, so that a poll is missed
    rather than everything fetched."""
    entry = _read(get_camera_state_path(storage_path)).get(camera) or {}
    try:
        return datetime.strptime(entry["first_recording_time"], TIME_FORMAT)
    except (KeyError, TypeError, ValueError):
        return None


def needs_camera_clock(storage_path: str, camera: str) -> bool:
    """Whether the stored moment has yet to be compared with the camera's clock."""
    entry = _read(get_camera_state_path(storage_path)).get(camera) or {}
    return bool(entry.get("first_recording_time")) and not entry.get("clock_compared")


def compare_camera_clock(
    storage_path: str, camera: str, camera_now: datetime, furthest: timedelta
) -> None:
    """A camera whose clock is behind stamps new recordings before the stored
    moment: move it back to what the camera's clock said then. It is never moved
    forward, nor back by more than ``furthest`` (a clock that was never set)."""
    entry = _read(get_camera_state_path(storage_path)).get(camera) or {}
    start = first_recording_time(storage_path, camera)
    if start is None:
        return
    since = datetime.now(UTC) - datetime.fromisoformat(entry["setup_finished_at"])
    by_camera = camera_now - since
    if start - furthest <= by_camera < start:
        logger.info(
            "%s: the camera's clock is behind; taking recordings made after %s",
            camera,
            by_camera,
        )
        start = by_camera
    _update_camera_state(
        storage_path,
        camera,
        first_recording_time=start.strftime(TIME_FORMAT),
        clock_compared=True,
    )


# ── Telling older recordings from new ones ────────────────────────────


def parse_time(value: Any) -> datetime | None:
    try:
        return datetime.strptime(value, TIME_FORMAT)
    except (TypeError, ValueError):
        return None


def recordings_of(files: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """The files as recordings: each a run of back-to-back files, in order.
    Files whose start can't be read are left out."""
    timed = []
    for file in files:
        start = parse_time(file.get("startTime"))
        if start is not None:
            timed.append((start, parse_time(file.get("endTime")) or start, file))
    timed.sort(key=lambda t: t[0])
    recordings: list[list[dict[str, Any]]] = []
    last_end: datetime | None = None
    for start, end, file in timed:
        if last_end is None or (start - last_end).total_seconds() > GROUP_GAP_SECONDS:
            recordings.append([])
            last_end = end
        recordings[-1].append(file)
        last_end = max(last_end or end, end)
    return recordings


def older_than(files: list[dict[str, Any]], moment: datetime) -> list[dict[str, Any]]:
    """The files made before ``moment``. A recording that was in progress then
    is not older, nor (as far as IN_PROGRESS_REACH) is any earlier part of it.
    A file whose end is not known may still have been recording."""
    reach = moment - IN_PROGRESS_REACH
    older = []
    for recording in recordings_of(files):
        ends = [parse_time(file.get("endTime")) for file in recording]
        starts = [parse_time(file["startTime"]) or moment for file in recording]
        went_on = any(
            end > moment if end is not None and end > start else start > reach
            for start, end in zip(starts, ends, strict=True)
        )
        older += [
            file
            for file, start, end in zip(recording, starts, ends, strict=True)
            if not went_on or max(start, end or start) <= reach
        ]
    return older


# ── The list, shared by the poller and the dashboard ──────────────────


def older_recordings(storage_path: str) -> dict[str, list[dict[str, Any]]]:
    """Camera name -> the older files listed for it."""
    try:
        return _read(get_older_recordings_path(storage_path))
    except OSError as exc:  # TimeoutError included
        logger.warning("Could not read the older recordings: %s", exc)
        return {}


def save_listing(storage_path: str, camera: str, files: list[dict[str, Any]]) -> None:
    """Replace what is listed for the camera, keeping what was picked."""
    path = get_older_recordings_path(storage_path)
    if not files and not os.path.exists(path):
        return
    with FileLock(path):
        listed = _load(path)
        kept = [f for f in listed.get(camera, []) if f.get("status") != AVAILABLE]
        known = {f["path"] for f in kept}
        listed[camera] = kept + [
            {
                **{k: file.get(k) for k in ("path", "startTime", "endTime")},
                **{k: file[k] for k in ("size", "listed_size") if file.get(k)},
                "status": AVAILABLE,
            }
            for file in files
            if file["path"] not in known
        ]
        _write(path, listed)


def set_status(storage_path: str, camera: str, paths: set[str], status: str) -> int:
    """Mark the camera's files with these paths; returns how many changed."""
    path = get_older_recordings_path(storage_path)
    if not os.path.exists(path):
        return 0
    with FileLock(path):
        listed = _load(path)
        changed = 0
        for file in listed.get(camera, []):
            before = file.get("status")
            # A second press, or a page left open, must not queue it again.
            if file["path"] in paths and before not in (status, QUEUED):
                file["status"] = status
                changed += 1
        if changed:
            _write(path, listed)
    return changed
