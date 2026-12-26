"""A stand-in for Intel's video decoder, so its tests run on any computer."""

import av

from video_grouper.utils import intel_video


def install(monkeypatch, *, fail_at=None, fail_open=False, change=None):
    """FFmpeg's own H.264 decoder plays the chip: NV12 pictures without colour tags.

    ``fail_at`` loses the device at that picture, in every pass that gets so far;
    ``fail_open`` has no chip; ``change`` edits a picture's luma. Returns the list of
    the timestamps handed over."""
    given = []
    real = intel_video.IntelDecoder.decode

    def decode(self, packet):
        if fail_open:
            raise av.error.ExternalError(-1, "no such device")
        for frame in real(self, packet):
            self.pictures = getattr(self, "pictures", 0) + 1
            if fail_at is not None and self.pictures > fail_at:
                raise av.error.ExternalError(-1, "device lost")
            planes = frame.to_ndarray(format="nv12")
            if change is not None:
                planes[0, 0] ^= change
            chip = av.VideoFrame.from_ndarray(planes, format="nv12")
            chip.colorspace, chip.color_range = 2, 0
            chip.pts, chip.time_base = frame.pts, frame.time_base
            given.append(frame.pts)
            yield chip

    monkeypatch.setattr(intel_video.sys, "platform", "win32")
    monkeypatch.setattr(intel_video, "DECODERS", {"h264": "h264"})
    monkeypatch.setattr(intel_video.IntelDecoder, "decode", decode)
    return given
