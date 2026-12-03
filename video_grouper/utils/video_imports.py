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
import shutil
import uuid
from pathlib import Path

from video_grouper.utils.ffmpeg_utils import media_duration_seconds

logger = logging.getLogger(__name__)

#: File types accepted for import: MP4-family containers, which the stored
#: ``.mp4`` copy is read back as. (Matroska would need remuxing first; the
#: providers' downloads are MP4.)
IMPORT_EXTENSIONS = (".mp4", ".m4v", ".mov")


class VideoImportError(ValueError):
    """An import was refused; the message is for the user."""


def canonical_video_id(video_id: str) -> str:
    """The video id as a canonical UUID string, or :class:`VideoImportError`."""
    try:
        return str(uuid.UUID(str(video_id or "").strip()))
    except ValueError:
        raise VideoImportError(f"Not a video id: {video_id!r}") from None


class VideoImportStore:
    """The imported game videos under ``<storage>/imports``.

    An import is staged (checked and copied under a unique temporary name),
    then published over any earlier one only once the server has accepted it,
    so a refused replacement leaves the working copy in place.
    """

    def __init__(self, storage_path: str | os.PathLike):
        self.root = Path(storage_path) / "imports"

    def path_for(self, video_id: str) -> Path:
        return self.root / f"{canonical_video_id(video_id)}.mp4"

    def get(self, video_id: str) -> Path | None:
        """The imported file for ``video_id``, if there is one."""
        try:
            path = self.path_for(video_id)
        except VideoImportError:
            return None
        return path if path.is_file() else None

    def stage(self, source: str | os.PathLike) -> tuple[Path, float]:
        """Check ``source`` is a readable local video and copy it in under a
        temporary name. Returns the staged copy and its length in seconds."""
        raw = str(source).strip()
        if raw.startswith(("\\\\", "//")):
            raise VideoImportError(
                "Copy the video to this computer first: network paths aren't imported"
            )
        src = Path(raw).expanduser()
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
        self.root.mkdir(parents=True, exist_ok=True)
        staged = self.root / f".import-{uuid.uuid4().hex}.part"
        try:
            shutil.copyfile(src, staged)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
        return staged, duration

    def publish(self, staged: Path, video_id: str) -> Path:
        """Make a staged copy ``video_id``'s import, replacing any earlier one."""
        dest = self.path_for(video_id)
        os.replace(staged, dest)
        logger.info("Imported %s", dest.name)
        return dest

    @staticmethod
    def discard(staged: Path) -> None:
        staged.unlink(missing_ok=True)

    def import_file(self, source: str | os.PathLike, video_id: str) -> float:
        """Stage and publish in one step. Returns the file's length in seconds."""
        self.path_for(video_id)  # refuse a bad id before copying anything
        staged, duration = self.stage(source)
        try:
            self.publish(staged, video_id)
        except BaseException:
            self.discard(staged)
            raise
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
