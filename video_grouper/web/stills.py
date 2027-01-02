"""One picture out of a recording, for the pages where someone points at something."""

from functools import lru_cache
from pathlib import Path

from video_grouper.utils.video_rotation import refuse_rotated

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
    return _still(video, round(share, 4), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=8)
def _still(video: Path, share: float, _size: int, _changed: int) -> bytes:
    import av
    import cv2

    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        length = (container.duration or 0) / av.time_base
        if stream.time_base and length:
            container.seek(
                int(share * length / float(stream.time_base)),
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
