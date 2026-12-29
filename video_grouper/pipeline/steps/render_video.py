"""Video input, output and colour planes for the render step.

Hardware video goes through Intel's own decoder and encoder (QSV) where the PC has
them, and otherwise through interfaces Windows offers for every graphics vendor:
D3D11 video decoding and Media Foundation encoding. On a Mac it goes through Apple's
VideoToolbox. ``av`` and ``cv2`` are imported inside the functions so the tray bundle,
which has neither, can import the step.
"""

import functools
import logging
import os
import queue
import sys
import threading
from collections import deque
from collections.abc import Iterator
from fractions import Fraction
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np

from video_grouper.utils import intel_video
from video_grouper.utils.intel_video import IntelDecoder
from video_grouper.utils.video_rotation import refuse_rotated

if TYPE_CHECKING:
    from av.container import InputContainer, OutputContainer
    from av.packet import Packet
    from av.video.codeccontext import VideoCodecContext
    from av.video.frame import VideoFrame
    from av.video.stream import VideoStream

logger = logging.getLogger(__name__)

WARP_THREADS = 2
# Output pictures in progress. Each can hold one decoded panorama.
FRAMES_AHEAD = 4
_POLL_SECONDS = 0.2
APPLE = sys.platform == "darwin"
_HARDWARE_DECODER = "videotoolbox" if APPLE else "d3d11va"
_HARDWARE_ENCODER = "h264_videotoolbox" if APPLE else "h264_mf"
_INTEL_ENCODER = "h264_qsv"
# Do not add look_ahead: together with mbbrc it wrote an unusable film without an
# error (Iris Xe, FFmpeg 8).
_INTEL_ENCODER_OPTIONS = {
    "preset": "veryslow",
    "mbbrc": "1",
    "rdo": "1",
    "b_strategy": "1",
    "bf": "3",
    "refs": "4",
    "g": "250",
}
# How many pictures shown later can come before one in the file, with "bf" 3.
_INTEL_REORDER = 2
# Needs about a quarter more data than libx264 for the same PSNR and SSIM.
_INTEL_BITRATE_PERCENT = 125
_APPLE_BITRATE_PERCENT = 125
_TRIAL_PICTURES = 60
_TRIAL_BITRATE = 900_000
_TRIAL_MAX_ERROR = 8.0  # mean levels
_LIMITED_RANGE = (0, 1)  # unspecified, or tagged limited
_UNSPECIFIED_COLORSPACE = 2


def hardware_decode_available() -> bool:
    if sys.platform not in ("win32", "darwin"):
        return False
    from av.codec.hwaccel import hwdevices_available

    return _HARDWARE_DECODER in hwdevices_available()


def hardware_encode_available() -> bool:
    if sys.platform not in ("win32", "darwin"):
        return False
    import av

    return _HARDWARE_ENCODER in av.codecs_available


def _set_intel_encoder(context: "VideoCodecContext", bitrate: int) -> dict[str, object]:
    """Set the bitrate and profile; returns the options to open the encoder with."""
    bitrate = bitrate * _INTEL_BITRATE_PERCENT // 100
    context.bit_rate = bitrate
    context.profile = "High"
    return {
        "maxrate": str(bitrate),
        "bufsize": str(bitrate * 2),
        **_INTEL_ENCODER_OPTIONS,
    }


@functools.cache
def intel_encode_available() -> bool:
    """Whether Intel's encoder works on this PC and gives usable pictures.

    A missing chip or an old driver usually fails to open. A bad combination of
    driver and options can also write black pictures without any error, seen only on
    detailed pictures with too little data. So a noisy moving pattern is encoded with
    the film's options and decoded again to compare. It takes about a second."""
    if sys.platform != "win32":
        return False
    import av

    intel_video.keep_d3d12_loaded()
    width, height = 640, 360
    y, x = np.mgrid[0:height, 0:width]
    pattern = 128 + 60 * np.sin(x / 9) * np.cos(y / 7)
    pattern += np.random.default_rng(0).integers(-25, 25, pattern.shape)
    pattern = pattern.astype(np.uint8)
    chroma = np.full((height // 2, width), 128, np.uint8)
    try:
        encoder = cast("VideoCodecContext", av.CodecContext.create(_INTEL_ENCODER, "w"))
        encoder.width, encoder.height, encoder.pix_fmt = width, height, "nv12"
        encoder.time_base, encoder.framerate = Fraction(1, 20), Fraction(20)
        options = _set_intel_encoder(encoder, _TRIAL_BITRATE)
        encoder.options = cast("dict[str, str]", options)
        packets: list[Packet] = []
        for i in range(_TRIAL_PICTURES):
            shown = np.concatenate([np.roll(pattern, 3 * i, axis=1), chroma])
            frame = av.VideoFrame.from_ndarray(shown, format="nv12")
            frame.pts = i
            packets += encoder.encode(frame)
        packets += encoder.encode(None)
        decoder = cast("VideoCodecContext", av.CodecContext.create("h264", "r"))
        decoded = [f for packet in packets for f in decoder.decode(packet)]
        decoded += decoder.decode(None)
        errors = [
            np.abs(
                f.to_ndarray(format="yuv420p")[:height].astype(np.int16)
                - np.roll(pattern, 3 * i, axis=1)
            ).mean()
            for i, f in enumerate(decoded)
        ]
    except (av.error.FFmpegError, ValueError) as exc:
        logger.info("render: no Intel encoder on this PC (%s)", exc)
        return False
    good = len(errors) == _TRIAL_PICTURES and max(errors) < _TRIAL_MAX_ERROR
    if not good:
        logger.warning("render: Intel's encoder gave wrong pictures; not using it")
    return good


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


def intel_decode_suitable(path: str) -> bool:
    """Whether Intel's decoder works here and gives the CPU's first picture exactly."""
    return (
        sys.platform == "win32"
        and hardware_decode_suitable(path)
        and _same_first_picture(path, intel=True)
    )


def apple_decode_suitable(path: str) -> bool:
    """Whether VideoToolbox works here and gives the CPU's first picture exactly."""
    return (
        APPLE
        and hardware_decode_available()
        and hardware_decode_suitable(path)
        and _same_first_picture(path, intel=False)
    )


def _same_first_picture(path: str, *, intel: bool) -> bool:
    import av

    def first_picture(chip: bool) -> "VideoFrame | None":
        with open_render_source(path, chip and not intel) as container:
            video = container.streams.video[0]
            decoder = IntelDecoder(video) if chip and intel else None
            try:
                for packet in container.demux(video):
                    for frame in native_frames(packet, path, decoder):
                        return frame
            finally:
                if decoder is not None:
                    decoder.close()
        return None

    try:
        ours, chip = first_picture(False), first_picture(True)
    except (av.error.FFmpegError, OSError, ValueError) as exc:
        logger.info("render: no graphics chip decoder for this video (%s)", exc)
        return False
    return (
        ours is not None
        and chip is not None
        and ours.pts == chip.pts
        and np.array_equal(
            ours.to_ndarray(format="nv12"), chip.to_ndarray(format="nv12")
        )
    )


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
    intel: bool = False,
) -> "VideoStream":
    """The H.264 output stream, on the source's own time base."""
    encoder = _INTEL_ENCODER if intel else _HARDWARE_ENCODER if hardware else "h264"
    stream = cast("VideoStream", container.add_stream(encoder, rate=rate))
    stream.width, stream.height = size
    # The chips' encoders take NV12; PyAV converts each frame for them.
    stream.pix_fmt = "nv12" if hardware or intel else "yuv420p"
    # Match source time_base — PyAV's default mis-budgets the bitrate
    # (output ~13× too large) and corrupts duration metadata.
    stream.codec_context.time_base = time_base
    stream.codec_context.bit_rate = bitrate
    if intel:
        stream.options = _set_intel_encoder(stream.codec_context, bitrate)
    elif hardware and APPLE:
        stream.codec_context.bit_rate = bitrate * _APPLE_BITRATE_PERCENT // 100
        stream.options = {"profile": "high", "realtime": "0"}
    elif hardware:
        # Media Foundation defaults to the weakest H.264 profile.
        stream.codec_context.profile = "High"
        stream.options = {"hw_encoding": "1", "compression_level": "100"}
    else:
        # As good as the default preset ("medium") at this bitrate, and quicker.
        stream.options = {
            "maxrate": bitrate_text,
            "bufsize": str(bitrate * 2),
            "preset": "fast",
        }
    return stream


class DecodeTimes:
    """Decode times for Intel's encoder, from the pictures' own times.

    Its own are estimates. Where the camera left out a picture they can go backwards
    by a fraction of a millisecond, and the file refuses the packet. Here each packet
    gets the time of the picture ``_INTEL_REORDER`` places earlier: that always rises,
    and is never after the packet's own picture."""

    def __init__(self, rate: Fraction | None, time_base: Fraction):
        self._step = max(1, round(1 / (rate * time_base))) if rate else 1
        self._times: deque[int] = deque()
        self._started = False

    def picture(self, pts: int) -> None:
        """A picture goes to the encoder; they come in the order they are shown."""
        if not self._started:
            self._started = True
            early = range(_INTEL_REORDER, 0, -1)
            self._times.extend(pts - i * self._step for i in early)
        self._times.append(pts)

    def stamp(self, packet: "Packet") -> None:
        """The encoder's next packet."""
        packet.dts = self._times.popleft()


def native_frames(
    packet: "Packet", path: str, decoder: IntelDecoder | None = None
) -> "Iterator[VideoFrame]":
    """The packet's pictures, from ``decoder`` or else from the stream's own.
    A display-rotation tag is refused, not ignored."""
    # A mixed-stream demux types decode() as a frame union; the caller passes only
    # the video stream's packets.
    frames = (
        decoder.decode(packet)
        if decoder is not None
        else cast("list[VideoFrame]", packet.decode())
    )
    for frame in frames:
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
        chroma = view(1, h // 2, w).reshape(h // 2, w // 2, 2)
        if writable:
            # The stitch correction works on planar chroma.
            return YuvPlanes(luma, (chroma[..., 0].copy(), chroma[..., 1].copy()))
        return YuvPlanes(luma, (chroma,))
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
