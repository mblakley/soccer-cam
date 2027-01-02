"""Show the field of a recording to someone who is not at this computer.

Once the field was looked for, a picture of it and its outline go to the recording sink, so that
the team's camera managers can agree with the outline or correct it there. The sink says how long
to wait for that: not at all, unless the team asked for it. See ``docs/FIELD_AND_GAMES.md``.
"""

import asyncio
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from video_grouper.integrations.recordings.base import FieldLook
from video_grouper.pipeline import field_outline
from video_grouper.pipeline.field_setup import SETUP_FILENAME
from video_grouper.utils.atomic_json import read_json, update_json
from video_grouper.utils.video_rotation import refuse_rotated

if TYPE_CHECKING:
    from video_grouper.integrations.recordings import IRecordingSink

logger = logging.getLogger(__name__)

#: Wide enough to see a corner flag in a 7680-pixel panorama, small enough for a phone.
WIDTH = 2560
#: Odd, so that the middle one of each pixel is a real one.
MOMENTS = 15


def video_size(video: Path) -> tuple[int, int]:
    import av

    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        return stream.width, stream.height


def picture(video: Path) -> bytes:
    """A JPEG of the field, put together from moments all through *video*: each pixel as it is
    most of the time, so whoever moves drops out and the lines of the field stay."""
    import av
    import cv2

    seen: list[np.ndarray] = []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        length = (container.duration or 0) / av.time_base
        for share in np.linspace(0.05, 0.95, MOMENTS):
            try:
                if stream.time_base and length:
                    container.seek(
                        int(share * length / float(stream.time_base)),
                        stream=stream,
                        backward=True,
                    )
                frame = next(container.decode(stream))
            except (av.FFmpegError, StopIteration):
                continue  # a damaged moment: the others will do
            refuse_rotated(frame, video)
            whole = frame.to_ndarray(format="bgr24")
            height, width = whole.shape[:2]
            shown = (min(width, WIDTH), round(height * min(width, WIDTH) / width))
            seen.append(cv2.resize(whole, shown, interpolation=cv2.INTER_AREA))
    if not seen:
        raise ValueError(f"no picture could be read from {video.name}")
    # In strips: sorting them all at once would hold up everything else.
    rows = range(0, seen[0].shape[0], 64)
    middle = [
        np.sort(np.stack([one[y : y + 64] for one in seen]), axis=0)[len(seen) // 2]
        for y in rows
    ]
    ok, jpeg = cv2.imencode(
        ".jpg", np.concatenate(middle), [cv2.IMWRITE_JPEG_QUALITY, 82]
    )
    if not ok:
        raise ValueError(f"no picture could be made from {video.name}")
    return jpeg.tobytes()


async def show(
    group_dir: Path, sink: "IRecordingSink", *, asked: bool = False, settled=False
) -> bool:
    """Send the sink what is known about the field of this recording. *asked*: someone there
    wants to see it now. *settled*: someone answered, so no picture is needed. Returns whether
    the sink has it; never raises."""
    try:
        state = field_outline.state(group_dir)
        video = field_outline.video_of(group_dir)
        if video is None or not state or (state == "done" and not (asked or settled)):
            return False
        width, height = await asyncio.to_thread(video_size, video)
        look = FieldLook(
            state=state,
            points=field_outline.outline_of(group_dir),
            width=width,
            height=height,
            asked=asked,
        )
        wait = await sink.field(
            str(group_dir), look, None if settled else lambda: picture(video)
        )
        if wait is None:
            return False
        if not asked:  # a new picture is for whoever is answering: the wait goes on
            until = time.time() + wait if wait else None
            await asyncio.to_thread(_note, group_dir, "wait_until", until)
        return True
    except Exception as exc:  # noqa: BLE001 -- the game is processed all the same
        logger.warning("the field of %s could not be shown: %s", group_dir, exc)
        return False


def _notes(group_dir: Path) -> dict:
    return read_json(str(Path(group_dir) / SETUP_FILENAME), {}) or {}


def _note(group_dir: Path, key: str, value: float | bool | None) -> None:
    def keep(data: dict) -> None:
        data.pop(key, None)
        if value:
            data[key] = value

    if value or key in _notes(group_dir):
        update_json(str(Path(group_dir) / SETUP_FILENAME), keep, strict=True)


def set_to_show(group_dir: Path, still: bool) -> None:
    """Kept from before the field step counts as done until it was shown, so that a restart in
    between doesn't skip it. Without it the game goes on all the same."""
    try:
        _note(group_dir, "to_show", still)
    except Exception as exc:
        logger.warning("could not note that %s is to be shown: %s", group_dir, exc)


def still_to_show(group_dir: Path) -> bool:
    return bool(_notes(group_dir).get("to_show"))


def waits(group_dir: Path) -> bool:
    """Someone was asked to check the field first, and there is still time. An answer, given here
    or there, ends it."""
    until = _notes(group_dir).get("wait_until")
    return (
        isinstance(until, int | float)
        and time.time() < until
        and field_outline.state(group_dir) == "check"
    )
