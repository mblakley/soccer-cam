"""Game videos imported from other sources, for highlight reels.

A reel can include clips cut from a game video that wasn't recorded by
Soccer-Cam: a video on YouTube, Veo, Hudl, Trace and so on. Soccer-Cam never
downloads those videos. The user downloads the video themselves, with the
provider's own download feature, and imports the file here (the
``/imports`` page). Soccer-Cam keeps a copy under ``<storage>/imports/`` and
cuts the reel's clips from it like its own footage.

Each import is keyed by the TTT video id it stands in for, and reported to
TTT so the reel and game pages show what is still missing.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path

from video_grouper.utils.ffmpeg_utils import media_duration_seconds

logger = logging.getLogger(__name__)

#: File types accepted for import (what PyAV reads here without a probe).
IMPORT_EXTENSIONS = (".mp4", ".m4v", ".mov", ".mkv")

_VIDEO_ID = re.compile(r"^[0-9a-fA-F-]{36}$")


class VideoImportError(ValueError):
    """An import was refused; the message is for the user."""


class VideoImportStore:
    """The imported game videos under ``<storage>/imports``."""

    def __init__(self, storage_path: str | os.PathLike):
        self.root = Path(storage_path) / "imports"

    def path_for(self, video_id: str) -> Path:
        if not _VIDEO_ID.match(video_id or ""):
            raise VideoImportError(f"Not a video id: {video_id!r}")
        return self.root / f"{video_id.lower()}.mp4"

    def get(self, video_id: str) -> Path | None:
        """The imported file for ``video_id``, if there is one."""
        try:
            path = self.path_for(video_id)
        except VideoImportError:
            return None
        return path if path.is_file() else None

    def import_file(self, source: str | os.PathLike, video_id: str) -> float:
        """Check ``source`` is a readable video and copy it in as ``video_id``'s
        import, replacing any earlier one. Returns its length in seconds.

        The copy goes to a temporary name first, so a failed or interrupted
        copy never leaves a half file that a reel would be cut from.
        """
        src = Path(source).expanduser()
        if not src.is_file():
            raise VideoImportError(f"No file at {src}")
        if src.suffix.lower() not in IMPORT_EXTENSIONS:
            raise VideoImportError(
                f"{src.name} isn't a video file Soccer-Cam can import "
                f"({', '.join(IMPORT_EXTENSIONS)})"
            )
        try:
            duration = media_duration_seconds(str(src))
        except Exception as exc:  # PyAV raises a family of errors
            raise VideoImportError(
                f"{src.name} can't be read as a video: {exc}"
            ) from exc
        if not duration or duration <= 0:
            raise VideoImportError(f"{src.name} has no video in it")

        dest = self.path_for(video_id)
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        try:
            shutil.copyfile(src, tmp)
            os.replace(tmp, dest)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        logger.info("Imported %s as %s (%.0f s)", src.name, dest.name, duration)
        return duration

    def remove(self, video_id: str) -> bool:
        path = self.get(video_id)
        if path is None:
            return False
        path.unlink(missing_ok=True)
        return True


def game_label(clip: dict) -> str:
    """How a reel clip's game is named in messages: date and opponent."""
    parts = [str(clip.get("game_date") or ""), ""]
    if clip.get("opponent_name"):
        parts[1] = f"vs {clip['opponent_name']}"
    label = " ".join(p for p in parts if p)
    return label or "its game"


def missing_import_reason(clip: dict) -> str:
    """Why an external clip was left out of a render. TTT recognises the
    opening words ("Import the video for") and shows its own guidance."""
    return (
        f"Import the video for {game_label(clip)} in Soccer-Cam to include this clip."
    )
