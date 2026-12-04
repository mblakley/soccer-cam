"""Locate a local recording group dir + its source video from a TTT-supplied
``recording_group_dir``.

Clips and reels are cut from the trimmed timeline: the broadcast ``<slug>.mp4``
once it has finished rendering from the current trim
(:func:`ready_broadcast_for`), else the trimmed full-field ``<slug>-raw.mp4``.
``combined.mp4`` is untrimmed and is never a clip/reel source.

Used by any processor that needs to resolve a TTT-side recording reference
(e.g., a clip request's ``game_session.recording_group_dir``, a highlight reel
game-clip's ``recording_group_dir``) back to a local file path on this
soccer-cam install.

The resolution strategy mirrors what ``ClipRequestProcessor`` has done since
clip requests existed: TTT sends a directory string; try it as an absolute
path first, then fall back to joining it under ``storage_path``. Once the
dir is resolved, a clip source is :func:`trimmed_raw_for` (the trimmed
full-field video at the exact path the game's match info names) passed through
:func:`ready_broadcast_for`. The ``find_*`` helpers scan the directory and one
level of subdirectory instead; they do not check that a broadcast has finished
rendering, and :func:`find_combined_video` returns the untrimmed panorama.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Iterable
from pathlib import Path

from video_grouper.models import MatchInfo
from video_grouper.utils.paths import get_trimmed_video_path

logger = logging.getLogger(__name__)
_GROUP_NAME = re.compile(r"[0-9]{4}\.[0-9]{2}\.[0-9]{2}-[0-9]{2}\.[0-9]{2}\.[0-9]{2}")


def resolve_recording_dir(
    storage_path: str, recording_group_dir: str | None
) -> str | None:
    """Resolve a TTT-supplied recording_group_dir to a local absolute path.

    Returns the absolute directory path if it exists locally, else ``None``.
    """
    if not recording_group_dir:
        return None

    if os.path.isabs(recording_group_dir) and os.path.isdir(recording_group_dir):
        return recording_group_dir

    abs_path = os.path.join(storage_path, recording_group_dir)
    if os.path.isdir(abs_path):
        return abs_path

    logger.debug("Recording dir not found: %s", recording_group_dir)
    return None


def find_combined_video(recording_dir: str) -> str | None:
    """Find ``combined.mp4`` in a recording directory tree.

    Looks for ``combined.mp4`` directly inside ``recording_dir``, then one
    level of subdirectory deep. Returns the absolute path or ``None``.
    """
    combined = os.path.join(recording_dir, "combined.mp4")
    if os.path.isfile(combined):
        return combined

    try:
        entries = os.listdir(recording_dir)
    except OSError:
        return None

    for entry in entries:
        subdir = os.path.join(recording_dir, entry)
        if os.path.isdir(subdir):
            combined = os.path.join(subdir, "combined.mp4")
            if os.path.isfile(combined):
                return combined

    return None


def _processed_video_in(directory: str) -> str | None:
    """Return the ``<slug>.mp4`` paired with a ``<slug>-raw.mp4`` in ``directory``.

    The pipeline writes the trimmed full-field input as ``<slug>-raw.mp4`` and
    the dewarped, ball-following AutoCam output as ``<slug>.mp4`` (same pairing
    the YouTube upload task uses to tell processed from raw). Returns the
    processed sibling's absolute path, or ``None`` if no such pair is here.
    """
    try:
        names = os.listdir(directory)
    except OSError:
        return None
    for name in names:
        if name.endswith("-raw.mp4"):
            processed = os.path.join(directory, name[: -len("-raw.mp4")] + ".mp4")
            if os.path.isfile(processed):
                return processed
    return None


def _raw_video_in(directory: str) -> str | None:
    """Return the trimmed full-field ``<slug>-raw.mp4`` in ``directory``."""
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return None
    for name in names:
        if name.endswith("-raw.mp4"):
            return os.path.join(directory, name)
    return None


def find_trimmed_raw_video(recording_dir: str) -> str | None:
    """Find the trimmed full-field ``<slug>-raw.mp4`` (the AutoCam input).

    Same timeline as the processed broadcast video (game-clock), unlike
    ``combined.mp4`` (the untrimmed concatenation). Looks directly inside
    ``recording_dir`` then one level of subdirectory deep.
    """
    hit = _raw_video_in(recording_dir)
    if hit:
        return hit
    try:
        entries = sorted(os.listdir(recording_dir))
    except OSError:
        return None
    for entry in entries:
        subdir = os.path.join(recording_dir, entry)
        if os.path.isdir(subdir):
            hit = _raw_video_in(subdir)
            if hit:
                return hit
    return None


def trimmed_raw_for(recording_dir: str, *, group_name: str | None = None) -> str | None:
    """The game's trimmed ``<slug>-raw.mp4`` at the exact path its match info
    names -- the same path the trim step writes and clip discovery reads -- or
    None when there is no match info or no file there yet.

    Read only (no directory is created), and never a directory scan: a re-trim
    after a team/opponent fix can leave an older game subdirectory beside the
    current one, and :func:`find_trimmed_raw_video` could pick it.
    """
    ini = os.path.join(recording_dir, "match_info.ini")
    info = MatchInfo.from_file(ini) if os.path.exists(ini) else None
    if info is None:
        return None
    raw = get_trimmed_video_path(
        recording_dir,
        info,
        os.path.dirname(os.path.abspath(recording_dir)),
        create_dir=False,
        group_name=group_name,
    )
    return raw if os.path.isfile(raw) else None


def resolve_registered_source(
    storage_path: str,
    archive_roots: Iterable[str],
    endpoint: str,
    source: dict,
) -> str | None:
    """Find retained video only where the saved binding proves this capture."""
    from .tasks.archive.archive_task import ARCHIVE_MARKER

    group = source.get("recording_group_dir")
    recording_id = source.get("recording_id")
    team_id = source.get("team_id")
    camera_id = source.get("camera_id")
    if (
        not isinstance(group, str)
        or not _GROUP_NAME.fullmatch(group)
        or not all(
            isinstance(value, str) and value
            for value in (recording_id, team_id, camera_id)
        )
    ):
        return None
    scope = {"endpoint": endpoint, "team_id": team_id, "camera_id": camera_id}

    def matches(root: Path, candidate: Path, *, archived: bool) -> str | None:
        try:
            folder = candidate.resolve(strict=True)
            if folder.parent != root or not folder.is_dir():
                return None
            state_path = (folder / "state.json").resolve(strict=True)
            match_path = (folder / "match_info.ini").resolve(strict=True)
            if state_path.parent != folder or match_path.parent != folder:
                return None
            if archived:
                # The marker binds the folder to one capture: the same group name
                # can come from another install archiving into this root.
                marker = (folder / ARCHIVE_MARKER).resolve(strict=True)
                claimed = json.loads(marker.read_text())
                if (
                    marker.parent != folder
                    or claimed["source_group"] != group
                    or claimed.get("ttt_recording_id") != recording_id
                ):
                    return None
            data = json.loads(state_path.read_text())
            if (
                data.get("ttt_recording_id") != recording_id
                or data.get("ttt_recording_scope") != scope
            ):
                return None
            raw = trimmed_raw_for(str(folder), group_name=group)
            if raw is None or not Path(raw).resolve(strict=True).is_relative_to(folder):
                return None
            video = Path(ready_broadcast_for(raw, str(folder))).resolve(strict=True)
            return str(video) if video.is_relative_to(folder) else None
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
            return None

    storage = Path(storage_path).resolve()
    active = matches(storage, storage / group, archived=False)
    if active:
        return active
    for entry in dict.fromkeys(path.strip() for path in archive_roots if path.strip()):
        try:
            root = Path(entry).resolve(strict=True)
            for candidate in root.glob(f"{group[:10]}*"):
                retained = matches(root, candidate, archived=True)
                if retained:
                    return retained
        except (OSError, ValueError, RuntimeError):
            continue
    return None


# Group statuses at which the broadcast render has finished. ``archived`` is
# only ever reached from ``complete``; with ``[ARCHIVE] after_upload = copy``
# the local files stay, so an archived game keeps its broadcast as the source
# rather than falling back to the full-field file.
_RENDER_DONE_STATUSES = (
    "pipeline_complete",
    "ball_tracking_complete",
    "complete",
    "archived",
    # Reached only after the render step, when YouTube refuses the upload.
    "upload_blocked",
)


def _render_finished(group_dir: str) -> bool:
    try:
        with open(os.path.join(group_dir, "state.json"), encoding="utf-8") as f:
            return json.load(f).get("status") in _RENDER_DONE_STATUSES
    except (OSError, ValueError):
        return False


def ready_broadcast_for(raw_path: str, group_dir: str) -> str:
    """The broadcast ``<slug>.mp4`` beside a trimmed ``<slug>-raw.mp4`` when it
    is finished and current, else the raw path itself (same trimmed timeline,
    so the same clip offsets apply to either).

    Finished: the group's render step has completed (its status), so a file
    still being written by the render or AutoCam is never used. Current: it is
    at least as new as the raw file, so after a re-trim an old broadcast on
    the old timeline is never used.
    """
    if raw_path.endswith("-raw.mp4"):
        processed = raw_path[: -len("-raw.mp4")] + ".mp4"
        try:
            current = os.path.getmtime(processed) >= os.path.getmtime(raw_path)
        except OSError:
            current = False
        if current and _render_finished(group_dir):
            return processed
    return raw_path


def find_processed_video(recording_dir: str) -> str | None:
    """Find the processed (AutoCam) broadcast video in a recording dir tree.

    The processed video is the dewarped, ball-following output the pipeline
    uploads as the game video; its timeline is game-clock (0:00 = kickoff), so
    clip-request offsets line up directly. It lives as ``<slug>.mp4`` beside its
    raw full-field input ``<slug>-raw.mp4`` — usually inside the
    ``"<date> - <team> vs <opp> (<loc>)"`` subdirectory.

    Looks directly inside ``recording_dir`` then one level of subdirectory deep
    (mirroring :func:`find_combined_video`). Returns the absolute path or ``None``.
    """
    hit = _processed_video_in(recording_dir)
    if hit:
        return hit

    try:
        entries = os.listdir(recording_dir)
    except OSError:
        return None

    for entry in entries:
        subdir = os.path.join(recording_dir, entry)
        if os.path.isdir(subdir):
            hit = _processed_video_in(subdir)
            if hit:
                return hit

    return None
