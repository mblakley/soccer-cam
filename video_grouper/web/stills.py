"""One picture out of a recording, for the pages where someone points at something."""

import logging
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException, Response

from video_grouper.utils.video_rotation import RotatedVideoError, refuse_rotated

logger = logging.getLogger(__name__)

#: Wide enough to see a corner flag in a 7680-pixel panorama, small enough for a phone.
WIDTH = 2560


def video_size(video: Path) -> tuple[int, int]:
    import av

    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        return stream.width, stream.height


def still(video: Path, share: float) -> bytes:
    """A JPEG of the moment at *share* (0 to 1) of *video*: the closest frame before it
    that can be read by itself."""
    stat = video.stat()
    return _still(video, round(share, 4), None, stat.st_size, stat.st_mtime_ns)


def still_at(video: Path, seconds: float) -> bytes:
    """The same for a moment given in seconds. After the end: the last such frame."""
    stat = video.stat()
    return _still(video, 1.0, max(0.0, seconds), stat.st_size, stat.st_mtime_ns)


def response(video: Path, picture: Callable[[], bytes]) -> Response:
    """*picture* of *video* for the browser, or why there is none."""
    try:
        jpeg = picture()
    except RotatedVideoError as exc:
        raise HTTPException(415, str(exc)) from exc
    except (OSError, ValueError, StopIteration) as exc:
        logger.warning("no still from %s: %s", video, exc)
        raise HTTPException(415, "No picture could be read there.") from exc
    return Response(
        jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"}
    )


@lru_cache(maxsize=8)
def _still(
    video: Path, share: float, seconds: float | None, _size: int, _changed: int
) -> bytes:
    import av
    import cv2

    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        length = (container.duration or 0) / av.time_base
        if stream.time_base and length:
            at = share * length if seconds is None else min(seconds, length)
            container.seek(
                int(at / float(stream.time_base)),
                stream=stream,
                backward=True,
            )
        frame = next(container.decode(stream))
        refuse_rotated(frame, video)
        picture = frame.to_ndarray(format="bgr24")
    height, width = picture.shape[:2]
    shown = (min(width, WIDTH), round(height * min(width, WIDTH) / width))
    ok, jpeg = cv2.imencode(
        ".jpg",
        cv2.resize(picture, shown, interpolation=cv2.INTER_AREA),
        [cv2.IMWRITE_JPEG_QUALITY, 82],
    )
    if not ok:
        raise ValueError(f"no picture could be made from {video.name}")
    return jpeg.tobytes()
