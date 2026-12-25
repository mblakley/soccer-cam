"""Cut one clip for a tag from a file someone opened here."""

from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from video_grouper.utils.ffmpeg_utils import extract_clip

from ...queue_type import QueueType
from ..base_task import BaseTask
from .clip_extraction_task import source_version

# These clips are sent to families: 30 seconds are at most 54 MB. From a 7680-wide
# recording a player at the far side looks the same as without the limit (206 MB).
MAX_WIDTH = 3840
MAX_MBIT = 14


@dataclass(unsafe_hash=True)
class TagClipTask(BaseTask):
    source: str
    source_stamp: tuple[int, ...]  # the video the times are for
    start: float
    end: float
    output: str
    code: str  # Tag.code

    @classmethod
    def queue_type(cls) -> QueueType:
        return QueueType.TAG_CLIPS

    @property
    def task_type(self) -> str:
        return "tag_clip"

    def get_item_path(self) -> str:
        return self.output

    async def execute(self) -> bool:
        if source_version(self.source) != self.source_stamp:
            raise RuntimeError("the game's video changed or is gone")
        output = Path(self.output)
        output.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=".moment-") as scratch:
            staged = Path(scratch) / "clip.mp4"
            await extract_clip(
                self.source,
                self.start,
                self.end,
                str(staged),
                max_width=MAX_WIDTH,
                max_mbit=MAX_MBIT,
            )
            staged.replace(output)
        return True

    def serialize(self) -> dict[str, Any]:
        return {"task_type": self.task_type, **asdict(self)}

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> "TagClipTask":
        return cls(
            source=data["source"],
            source_stamp=tuple(data["source_stamp"]),
            start=float(data["start"]),
            end=float(data["end"]),
            output=data["output"],
            code=data["code"],
        )

    def __str__(self) -> str:
        return f"TagClipTask({Path(self.output).parent.parent.name}, {self.code})"
