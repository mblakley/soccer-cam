"""Clips from a tag file someone opened on the web page (``utils/tag_file.py``).

All of it happens on this computer, with no account. The clips go in the recording's
``clips`` folder; the recording itself is only read.
"""

import json
import logging
import unicodedata
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from video_grouper.integrations.ttt_recording_time import recording_time_iso
from video_grouper.pipeline.resources import ResourceManager
from video_grouper.utils.config import Config
from video_grouper.utils.disk_space import check_disk_space
from video_grouper.utils.tag_file import Tag
from video_grouper.web.game_details import GROUP_NAME

from .base_queue_processor import QueueProcessor
from .clip_discovery_processor import (
    AWAITING_RENDER_STATUSES,
    SETTLED_STATUSES,
    archive_hold,
)
from .queue_type import QueueType
from .recording_locator import ready_broadcast_for, trimmed_raw_for
from .services.clip_timeline import (
    ClipTimeline,
    read_clip_timeline,
    recording_files_of,
)
from .services.timestamp_matcher import compute_clip_boundaries
from .tasks.base_task import BaseTask
from .tasks.clips.clip_extraction_task import source_version
from .tasks.clips.tag_clip_task import MAX_MBIT, TagClipTask

logger = logging.getLogger(__name__)

# A tag this long before or after a recording can still be its: clocks differ.
MARGIN = timedelta(minutes=5)

NOT_READY = "This game isn't ready yet. Try again when it's processed."
ARCHIVED = (
    "This game's videos are in your archive, or on their way there, so Soccer-Cam "
    "can't make clips from them."
)


@dataclass(frozen=True)
class Recording:
    name: str
    end: datetime  # the camera's local time
    tags: int  # how many of the file's tags were made during it
    problem: str  # why no clips can be made from it, "" when they can


@dataclass(frozen=True)
class GameVideo:
    """The video a recording's clips are cut from, and what was filmed when."""

    path: str
    timeline: ClipTimeline

    @property
    def full_field(self) -> bool:
        return self.path.endswith("-raw.mp4")

    def position(self, tag: Tag, shift: float = 0.0) -> float | None:
        """Where the tag is in the video, in seconds; None when it isn't."""
        found = self.timeline.offsets(tag.at + timedelta(seconds=shift))
        return None if found is None else found[2]


def _in_name(text: str) -> str:
    """*text* as part of a file name: letters, digits, spaces and hyphens only."""
    kept = (
        c if c.isalnum() or c == "-" else " "
        for c in unicodedata.normalize("NFC", text)
    )
    return " ".join("".join(kept).split())[:40].strip()


def clip_name(tag: Tag, position: float) -> str:
    minutes, seconds = divmod(int(position), 60)
    parts = (f"{minutes:03d}-{seconds:02d}", _in_name(tag.label), _in_name(tag.player))
    return " ".join([*filter(None, parts), tag.code]) + ".mp4"


def megabytes(seconds: float) -> float:
    """How big clips of that length can get."""
    return seconds * (MAX_MBIT + 0.2) / 8


class TagClipProcessor(QueueProcessor):
    def __init__(
        self,
        storage_path: str,
        config: Config,
        resource_manager: ResourceManager | None = None,
    ):
        super().__init__(storage_path, config)
        self.storage = Path(storage_path)
        self.resource_manager = resource_manager
        # For the page: where the last clips went, and how many could not be made.
        self.folder: Path | None = None
        self.failed = 0

    @property
    def queue_type(self) -> QueueType:
        return QueueType.TAG_CLIPS

    def get_item_key(self, item: BaseTask) -> str:
        assert isinstance(item, TagClipTask)
        return f"{Path(item.output).parent}|{item.code}"

    def waiting(self) -> int:
        """Clips still to make, the one in progress included."""
        return len(self._queued_items)

    async def process_item(self, item: BaseTask) -> None:
        assert isinstance(item, TagClipTask)
        self.folder = Path(item.output).parent
        if self.existing(item.code, self.folder):
            return
        manager = self.resource_manager
        async with manager.acquire(("ram_heavy",)) if manager else nullcontext():
            # Looked at after the wait: a game may be on its way to the archive by now.
            name = self.folder.parent.name
            if problem := self._problem(name, self._state(name).get("status")):
                raise RuntimeError(problem)
            needed = megabytes(item.end - item.start) / 1e3
            spare = self.config.storage.min_free_gb
            if not check_disk_space(self.storage_path, needed + spare)[0]:
                raise RuntimeError("the disk is too full")
            await item.execute()

    async def on_item_permanently_failed(self, item: BaseTask) -> None:
        self.failed += 1

    @staticmethod
    def existing(code: str, folder: Path) -> bool:
        return any(folder.glob(f"*{code}.mp4"))

    def clips_folder(self, name: str) -> Path:
        return self.storage / name / "clips"

    def has(self, tag: Tag, name: str) -> bool:
        """The tag's clip is there, or on its way."""
        folder = self.clips_folder(name)
        return f"{folder}|{tag.code}" in self._queued_items or self.existing(
            tag.code, folder
        )

    def _state(self, name: str) -> dict:
        try:
            state = json.loads((self.storage / name / "state.json").read_text("utf-8"))
        except (OSError, ValueError):
            return {}
        return state if isinstance(state, dict) else {}

    def _problem(self, name: str, status: str | None) -> str:
        if archive_hold(self.config, status):
            copying = self.config.archive.after_upload == "copy"
            return NOT_READY if copying else ARCHIVED
        if status not in AWAITING_RENDER_STATUSES | SETTLED_STATUSES:
            return NOT_READY
        if trimmed_raw_for(str(self.storage / name)) is None:
            return ARCHIVED if status == "archived" else NOT_READY
        return ""

    def recordings(self, tags: list[Tag]) -> list[Recording]:
        """The recordings during which any of the tags were made, most tags first."""
        found = []
        for folder in self.storage.iterdir() if self.storage.is_dir() else ():
            if not GROUP_NAME.fullmatch(folder.name):
                continue
            state = self._state(folder.name)
            times = [
                (f.start_time, f.end_time or f.start_time)
                for f in recording_files_of(state)
                if f.start_time and not f.skip and f.status != "skipped"
            ]
            if not times:
                continue
            first, last = min(t[0] for t in times), max(t[1] for t in times)
            start, end = (
                datetime.fromisoformat(
                    recording_time_iso(at, self.config.app.timezone) or ""
                ).astimezone(UTC)
                for at in (first, last)
            )
            inside = sum(start - MARGIN <= tag.at <= end + MARGIN for tag in tags)
            if inside:
                problem = self._problem(folder.name, state.get("status"))
                found.append(Recording(folder.name, last, inside, problem))
        return sorted(found, key=lambda r: (-r.tags, r.name))

    async def video(self, name: str) -> GameVideo | None:
        """The ball-following video when it is finished, else the full field. None when
        no clips can be made from this recording now."""
        state = self._state(name)
        folder = str(self.storage / name)
        if self._problem(name, state.get("status")):
            return None
        raw = trimmed_raw_for(folder)
        files = recording_files_of(state)
        if raw is None or not files:
            return None
        path = ready_broadcast_for(raw, folder)
        timeline = await read_clip_timeline(
            folder, files, path, source_version(path), self.config.app.timezone
        )
        return None if timeline is None else GameVideo(path, timeline)

    async def make(
        self, name: str, video: GameVideo, tags: list[Tag], shift: float
    ) -> int:
        """Queue a clip for each tag that has none. Returns how many."""
        folder = self.clips_folder(name)
        if not self.waiting():
            self.failed = 0
        made = 0
        for tag in tags:
            position = video.position(tag, shift)
            if position is None or self.has(tag, name):
                continue
            start, end = self.bounds(video, position)
            await self.add_work(
                TagClipTask(
                    source=video.path,
                    source_stamp=video.timeline.source_stamp,
                    start=start,
                    end=end,
                    output=str(folder / clip_name(tag, position)),
                    code=tag.code,
                )
            )
            made += 1
        self.folder = folder
        return made

    @staticmethod
    def bounds(video: GameVideo, position: float) -> tuple[float, float]:
        return compute_clip_boundaries(
            position, video_duration=video.timeline.video_duration
        )
