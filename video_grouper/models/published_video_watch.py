"""Published YouTube videos that are still watched for a late block.

A game is published only once YouTube plays its videos, but a Content ID
claim can still block a video afterwards. The group's folder (and its
state.json) is archived and removed soon after publication, so the videos
are watched from one small file in the storage folder instead:
``youtube_published_watch.json``.

Each entry is one group, by folder name::

    {"group_dir": "<abs path>", "recording_ref": "<sink's id or null>",
     "recorded_at": "<iso>", "next_check": <ts>,
     "videos": {"processed": {"id": "...", "published_at": <ts>,
                              "blocked": null | "<reason>",
                              "reported": false, "notified": false},
                "raw": {...}}}

``blocked`` is what the last check found; ``reported`` says the recording
sink recorded it, ``notified`` that the camera manager was told. A video is
watched for 7 days after it was published; one found blocked is watched until
it plays again (and the game page is told), since TTT may already show it as
unavailable and nothing else would ever undo that.

The upload processor writes entries when it publishes and updates them
when the state auditor asks for due checks
(UploadProcessor.check_published_videos). Updates merge per video under the
file lock, so a check never overwrites a video published meanwhile.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from datetime import datetime
from typing import Any

from ..utils.locking import FileLock

logger = logging.getLogger(__name__)

WATCH_FILE_NAME = "youtube_published_watch.json"
# How long after publication a video is checked for a late block, and how often.
PUBLISHED_WATCH_SECONDS = 7 * 24 * 60 * 60
PUBLISHED_RECHECK_SECONDS = 6 * 60 * 60
# Sooner when YouTube could not be asked (signed out, network): a block found
# late in the week still gets reported.
UNREADABLE_RECHECK_SECONDS = 30 * 60


def _new_video(video_id: str, now: float) -> dict[str, Any]:
    return {
        "id": video_id,
        "published_at": now,
        "blocked": None,
        "reported": False,
        "notified": False,
    }


class PublishedVideoWatch:
    def __init__(self, storage_path: str):
        self.path = os.path.join(storage_path, WATCH_FILE_NAME)

    def _load(self) -> dict[str, Any]:
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            groups = data.get("groups") if isinstance(data, dict) else None
            return groups if isinstance(groups, dict) else {}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            logger.warning("YOUTUBE_WATCH: unreadable %s: %s", self.path, e)
            return {}

    def _save(self, groups: dict[str, Any]) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "groups": groups}, f, indent=1)
        os.replace(tmp, self.path)

    def entries(self) -> dict[str, Any]:
        with FileLock(self.path):
            return self._load()

    def add(
        self,
        group_dir: str,
        videos: dict[str, str],
        recorded_at: datetime | None,
        recording_ref: str | None,
        now: float,
    ) -> None:
        """Watch the group's published ``videos`` (kind -> id) from ``now``.

        A video published again (the group path publishes it once it plays)
        starts a fresh watch: whatever was blocked before plays now."""
        if not videos:
            return
        key = os.path.basename(os.path.normpath(group_dir))
        with FileLock(self.path):
            groups = self._load()
            entry = groups.get(key) or {
                "group_dir": group_dir,
                "next_check": now + PUBLISHED_RECHECK_SECONDS,
                "videos": {},
            }
            entry["recording_ref"] = recording_ref or entry.get("recording_ref")
            if recorded_at is not None:
                entry["recorded_at"] = recorded_at.isoformat()
            for kind, video_id in videos.items():
                entry["videos"][kind] = _new_video(video_id, now)
            groups[key] = entry
            self._save(groups)

    def due(self, now: float) -> dict[str, Any]:
        """Copies of the entries whose next check is due. Videos past their
        watch are dropped first, and groups with none left."""
        with FileLock(self.path):
            groups = self._load()
            changed = False
            for key in list(groups):
                videos = groups[key].get("videos") or {}
                alive = {k: v for k, v in videos.items() if not _expired(v, now)}
                if len(alive) != len(videos):
                    changed = True
                if alive:
                    groups[key]["videos"] = alive
                else:
                    del groups[key]
            if changed:
                self._save(groups)
        return {
            k: copy.deepcopy(e)
            for k, e in groups.items()
            if _as_float(e.get("next_check")) <= now
        }

    def apply(
        self, key: str, changes: dict[str, dict[str, Any]], next_check: float
    ) -> None:
        """Merge one check's findings: per video, only the fields in
        ``changes[kind]``, and only if that video is still the publication
        that was checked (same ``id`` and ``published_at``)."""
        with FileLock(self.path):
            groups = self._load()
            entry = groups.get(key)
            if entry is None:
                return
            videos = entry.get("videos") or {}
            for kind, fields in changes.items():
                current = videos.get(kind)
                if current is None or any(
                    current.get(k) != fields.get(k) for k in ("id", "published_at")
                ):
                    continue  # published again meanwhile: its fresh watch wins
                current.update(fields)
            entry["next_check"] = next_check
            self._save(groups)


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _expired(video: dict[str, Any], now: float) -> bool:
    if video.get("blocked"):
        # TTT may have been told it's unavailable (even without acknowledging
        # it): keep watching until it plays again and that is undone.
        return False
    window = PUBLISHED_WATCH_SECONDS
    # One more check interval after the window, so the last check is due and
    # runs (a block that starts in the window's last hours is still found).
    grace = PUBLISHED_RECHECK_SECONDS
    return now > _as_float(video.get("published_at")) + window + grace
