"""Video input, output and colour planes for the render step.

Hardware video goes through interfaces Windows offers for every graphics vendor:
D3D11 video decoding and Media Foundation encoding. ``av`` and ``cv2`` are imported
inside the functions so the tray bundle, which has neither, can import the step.
"""

import logging
import os
import queue
import sys
import threading
from collections.abc import Iterator
from fractions import Fraction
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np

from video_grouper.utils.video_rotation import refuse_rotated

if TYPE_CHECKING:
    from av.container import InputContainer, OutputContainer
    from av.packet import Packet
    from av.video.frame import VideoFrame
    from av.video.stream import VideoStream

logger = logging.getLogger(__name__)

WARP_THREADS = 2
# Output pictures in progress. Each can hold one decoded panorama.
FRAMES_AHEAD = 4
_POLL_SECONDS = 0.2
_HARDWARE_DECODER = "d3d11va"
_HARDWARE_ENCODER = "h264_mf"
_LIMITED_RANGE = (0, 1)  # unspecified, or tagged limited
_UNSPECIFIED_COLORSPACE = 2


def hardware_decode_available() -> bool:
    if sys.platform != "win32":
        return False
    from av.codec.hwaccel import hwdevices_available

    return _HARDWARE_DECODER in hwdevices_available()


def hardware_encode_available() -> bool:
    if sys.platform != "win32":
        return False
    import av

    return _HARDWARE_ENCODER in av.codecs_available


def hardware_decode_suitable(path: str) -> bool:
    """Whether the hardware decoder's pictures can stand in for the CPU's.

    The copy back from the graphics chip keeps only the timestamp: the rotation
    tag and the colour range and matrix are lost. So the first picture is read on
    the CPU, a rotated source is refused, and only untagged limited-range 4:2:0
    sources are decoded on the chip."""
    import av

    with av.open(path) as container:
        video = container.streams.video[0]
        for packet in container.demux(video):
            for frame in native_frames(packet, path):
                return (
                    frame.format.name in ("yuv420p", "nv12")
                    and frame.color_range in _LIMITED_RANGE
                    and frame.colorspace == _UNSPECIFIED_COLORSPACE
                )
    return False


def open_render_source(path: str, hardware: bool) -> "InputContainer":
    """Open the source, refusing (by raising) when the hardware cannot decode it."""
    import av

    if hardware:
        from av.codec.hwaccel import HWAccel

        container = av.open(
            path, hwaccel=HWAccel(_HARDWARE_DECODER, allow_software_fallback=False)
        )
        logger.info("render: decoding on the graphics chip (%s)", _HARDWARE_DECODER)
        return container
    container = av.open(path)
    video = container.streams.video[0]
    if video.codec_context.name in {"h264", "hevc"}:
        video.thread_type = "AUTO"
        # A frame thread retains decoded panorama buffers. Use the same
        # per-process budget as detection when workers run concurrent jobs.
        video.thread_count = min(8, os.cpu_count() or 1)
    return container


def add_render_stream(
    container: "OutputContainer",
    rate: Fraction | None,
    time_base: Fraction,
    size: tuple[int, int],
    bitrate_text: str,
    bitrate: int,
    hardware: bool,
) -> "VideoStream":
    """The H.264 output stream, on the source's own time base."""
    stream = cast(
        "VideoStream",
        container.add_stream(_HARDWARE_ENCODER if hardware else "h264", rate=rate),
    )
    stream.width, stream.height = size
    # Media Foundation encoders take NV12; PyAV converts each frame for them.
    stream.pix_fmt = "nv12" if hardware else "yuv420p"
    # Match source time_base — PyAV's default mis-budgets the bitrate
    # (output ~13× too large) and corrupts duration metadata.
    stream.codec_context.time_base = time_base
    stream.codec_context.bit_rate = bitrate
    if hardware:
        # Media Foundation defaults to the weakest H.264 profile.
        stream.codec_context.profile = "High"
        stream.options = {"hw_encoding": "1", "compression_level": "100"}
    else:
        stream.options = {"maxrate": bitrate_text, "bufsize": str(bitrate * 2)}
    return stream


def native_frames(packet: "Packet", path: str) -> "Iterator[VideoFrame]":
    """The packet's pictures. A display-rotation tag is refused, not ignored."""
    # A mixed-stream demux types decode() as a frame union; the caller passes
    # only the video stream's packets.
    for frame in cast("list[VideoFrame]", packet.decode()):
        refuse_rotated(frame, path)
        yield frame


class YuvPlanes(NamedTuple):
    """A 4:2:0 picture: full-size luma, and one interleaved or two planar chroma."""

    luma: np.ndarray
    chroma: tuple[np.ndarray, ...]


def yuv_planes(
    frame: "VideoFrame", out_size: tuple[int, int], *, writable: bool
) -> YuvPlanes | None:
    """The decoder's own planes, or None when the picture needs the RGB path.

    Only limited-range 4:2:0 without a tagged colour matrix qualifies: for those
    the RGB path converts there and back with the same matrix, so warping the
    planes gives the same colours. ``writable`` copies them, because the decoder
    still reads its frames as references."""
    if (
        frame.format.name not in ("yuv420p", "nv12")
        or frame.color_range not in _LIMITED_RANGE
        or frame.colorspace != _UNSPECIFIED_COLORSPACE
        or any(n % 2 for n in (frame.width, frame.height, *out_size))
    ):
        return None
    w, h = frame.width, frame.height

    def view(index: int, rows: int, row_bytes: int) -> np.ndarray:
        plane = frame.planes[index]
        pixels = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)
        pixels = pixels[:rows, :row_bytes]
        return pixels.copy() if writable else pixels

    luma = view(0, h, w)
    if frame.format.name == "nv12":
        return YuvPlanes(luma, (view(1, h // 2, w).reshape(h // 2, w // 2, 2),))
    return YuvPlanes(luma, (view(1, h // 2, w // 2), view(2, h // 2, w // 2)))


def warp_yuv(planes: YuvPlanes, map_x: np.ndarray, map_y: np.ndarray) -> "VideoFrame":
    """Sample a 4:2:0 picture through full-size source maps into a yuv420p frame."""
    import av
    import cv2

    out_h, out_w = map_x.shape
    map_x, map_y = map_x.astype(np.float32), map_y.astype(np.float32)
    half = (out_w // 2, out_h // 2)
    # An output chroma sample sits in the middle of its four luma samples, and so
    # does a source chroma sample: luma 2c + 0.5 is chroma c.
    chroma_x = cv2.resize(map_x, half, interpolation=cv2.INTER_AREA) / 2 - 0.25
    chroma_y = cv2.resize(map_y, half, interpolation=cv2.INTER_AREA) / 2 - 0.25
    luma = cv2.remap(
        planes.luma,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=16,
    )
    chroma = [
        cv2.remap(
            plane,
            chroma_x,
            chroma_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(128, 128),
        )
        for plane in planes.chroma
    ]
    if len(chroma) == 1:
        chroma = list(cv2.split(chroma[0]))
    picture = np.concatenate([luma.ravel(), *(c.ravel() for c in chroma)])
    return av.VideoFrame.from_ndarray(
        picture.reshape(out_h * 3 // 2, out_w), format="yuv420p"
    )


class ReadAhead[T](Iterator[T]):
    """Run ``source`` on its own thread, at most ``limit`` items ahead.

    An error in the source is raised here, after the items before it. ``close``
    stops the thread and waits for it, so what the source reads may be closed
    afterwards."""

    def __init__(self, source: Iterator[T], limit: int):
        self._queue: queue.Queue[tuple[bool, T | BaseException | None]] = queue.Queue(
            limit
        )
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._fill, args=(source,), name="render-decode", daemon=True
        )
        self._thread.start()

    def _put(self, item: tuple[bool, T | BaseException | None]) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=_POLL_SECONDS)
                return True
            except queue.Full:
                continue
        return False

    def _fill(self, source: Iterator[T]) -> None:
        try:
            for item in source:
                if not self._put((True, item)):
                    return
        except BaseException as exc:  # noqa: BLE001 - raised in the reader's thread
            self._put((False, exc))
        else:
            self._put((False, None))

    def __next__(self) -> T:
        if self._stop.is_set():
            raise StopIteration
        is_item, value = self._queue.get()
        if is_item:
            return value  # type: ignore[return-value]
        self._stop.set()
        if value is None:
            raise StopIteration
        raise value  # type: ignore[misc]

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
