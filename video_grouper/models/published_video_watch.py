"""Published YouTube videos that are still watched for a late block.

A game is published only once YouTube plays its videos, but a Content ID
claim can still block a video afterwards. The group's folder (and its
state.json) is archived and removed soon after publication, so the videos
are watched from one small file in the storage folder instead:
``youtube_published_watch.json``.

Each entry is one group, by folder name::

    {"group_dir": "<abs path>", "recording_ref": "<sink's id or null>",
     "recorded_at": "<iso>", "watch_until": <ts>, "next_check": <ts>,
     "videos": {"processed": {"id": "...", "unavailable": null | "<reason>"},
                "raw": {...}}}

The upload processor writes it when it publishes and reads it when the
state auditor asks for due checks (UploadProcessor.check_published_videos).
"""

from __future__ import annotations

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
# A video already reported unavailable is checked this long after publication,
# so a claim released within it publishes the video again.
UNAVAILABLE_WATCH_SECONDS = 30 * 24 * 60 * 60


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
        """Start (or extend) watching the group's published ``videos`` (kind -> id).

        A video published again (a released claim) keeps its entry and loses
        its unavailable mark."""
        if not videos:
            return
        key = os.path.basename(os.path.normpath(group_dir))
        with FileLock(self.path):
            groups = self._load()
            entry = groups.get(key) or {
                "group_dir": group_dir,
                "watch_until": now + PUBLISHED_WATCH_SECONDS,
                "next_check": now + PUBLISHED_RECHECK_SECONDS,
                "videos": {},
            }
            entry["recording_ref"] = recording_ref or entry.get("recording_ref")
            if recorded_at is not None:
                entry["recorded_at"] = recorded_at.isoformat()
            for kind, video_id in videos.items():
                entry["videos"][kind] = {"id": video_id, "unavailable": None}
            groups[key] = entry
            self._save(groups)

    def due(self, now: float) -> dict[str, Any]:
        """Entries whose next check is due; expired entries are dropped."""
        with FileLock(self.path):
            groups = self._load()
            kept = {k: e for k, e in groups.items() if not _expired(e, now)}
            if len(kept) != len(groups):
                self._save(kept)
        return {k: e for k, e in kept.items() if float(e.get("next_check", 0)) <= now}

    def update(self, key: str, entry: dict[str, Any]) -> None:
        with FileLock(self.path):
            groups = self._load()
            if key in groups:
                groups[key] = entry
                self._save(groups)


def _expired(entry: dict[str, Any], now: float) -> bool:
    try:
        until = float(entry.get("watch_until", 0))
    except (TypeError, ValueError):
        return True
    if any(v.get("unavailable") for v in (entry.get("videos") or {}).values()):
        until += UNAVAILABLE_WATCH_SECONDS - PUBLISHED_WATCH_SECONDS
    return now > until
