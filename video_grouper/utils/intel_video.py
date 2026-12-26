"""Video decoding on an Intel graphics chip through Intel's own interface (QSV).

QSV writes each picture to ordinary memory itself, with the CPU's pixels. The D3D11
decoder copies pictures back afterwards, which takes several times as long as the
decoding. ``av`` is imported inside the functions: the tray bundle does not have it.
"""

import heapq
import sys
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from av.packet import Packet
    from av.video.codeccontext import VideoCodecContext
    from av.video.frame import VideoFrame
    from av.video.stream import VideoStream

DECODERS = {"hevc": "hevc_qsv", "h264": "h264_qsv"}


class IntelDecodeError(OSError):
    """The chip left out a picture. Later ones would get the wrong number."""


class IntelDecoder:
    """Decodes one video stream's packets on the chip.

    The pictures are NV12 with the packets' timestamps. The rotation tag is lost, so
    the caller checks the first picture on the CPU. Raises ``ValueError`` when this
    build has no decoder for the stream. Whether the PC has the chip shows only when
    packets are decoded: then FFmpeg's error is raised."""

    def __init__(self, stream: "VideoStream"):
        import av

        name = DECODERS.get(stream.codec_context.name)
        if sys.platform != "win32" or name is None:
            raise ValueError("no Intel decoder for this video")
        self.name = name
        self._context = cast("VideoCodecContext", av.CodecContext.create(name, "r"))
        self._context.extradata = stream.codec_context.extradata
        self._time_base = stream.time_base
        self._waiting: list[int] = []

    def decode(self, packet: "Packet") -> "Iterator[VideoFrame]":
        """The pictures ready after this packet. The demuxer's last packet is empty
        and asks for those still held."""
        last = not packet.size
        if not last:
            if packet.pts is None:
                raise IntelDecodeError("a packet has no timestamp")
            if not packet.is_discard:
                heapq.heappush(self._waiting, packet.pts)
        for frame in self._context.decode(None if last else packet):
            # The last pictures come without their packet's clock.
            frame.time_base = cast("Any", self._time_base)
            if not self._waiting or frame.pts != heapq.heappop(self._waiting):
                raise IntelDecodeError("the graphics chip left out a picture")
            yield frame
        if last and self._waiting:
            raise IntelDecodeError("the graphics chip left out the last pictures")


class IntelContainer:
    """An open input whose first video stream is decoded on the chip. It stands in
    for the PyAV container where only that stream is read, and owns it."""

    def __init__(self, container: Any):
        self._container = container
        self.streams = container.streams
        try:
            self._decoder = IntelDecoder(container.streams.video[0])
        except BaseException:
            container.close()
            raise

    def decode(self, video: int = 0) -> "Iterator[VideoFrame]":
        for packet in self._container.demux(self.streams.video[video]):
            yield from self._decoder.decode(packet)

    def close(self) -> None:
        self._container.close()

    def __enter__(self) -> "IntelContainer":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
