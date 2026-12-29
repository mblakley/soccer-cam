"""The render step's decode-ahead thread, plane warp and hardware fallback."""

import json
import logging
import re
import sys
import threading
from fractions import Fraction

import av
import cv2
import numpy as np
import pytest

from video_grouper.pipeline.steps import render, render_stitch, render_video
from video_grouper.pipeline.steps.render import RenderStepConfig
from video_grouper.pipeline.steps.render_video import ReadAhead, warp_yuv, yuv_planes
from video_grouper.utils import intel_video

W, H = 640, 360


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():  # noqa: PT004
    yield None


def _scene():
    """Smooth colour everywhere, so chroma subsampling loses nothing."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    rgb = np.stack([60 + x / 5, 70 + y / 4, 150 - x / 8 + y / 8], axis=-1)
    return rgb.astype(np.uint8)


def _maps():
    y, x = np.mgrid[0:180, 0:320].astype(np.float32)
    return 37.3 + 1.4 * x + 0.05 * y, 21.8 + 1.3 * y - 0.04 * x


@pytest.mark.parametrize("pixel_format", ["yuv420p", "nv12"])
def test_plane_warp_matches_the_rgb_warp(pixel_format):
    frame = av.VideoFrame.from_ndarray(_scene(), format="rgb24")
    native = frame.reformat(format=pixel_format)
    map_x, map_y = _maps()
    want = av.VideoFrame.from_ndarray(
        cv2.remap(native.to_ndarray(format="rgb24"), map_x, map_y, cv2.INTER_LINEAR),
        format="rgb24",
    ).to_ndarray(format="yuv420p")
    planes = yuv_planes(native, (320, 180), writable=False)
    assert planes is not None
    got = warp_yuv(planes, map_x, map_y).to_ndarray(format="yuv420p")
    assert np.abs(got.astype(int) - want).max() <= 3


def test_plane_warp_fills_outside_the_source_with_black():
    native = av.VideoFrame.from_ndarray(_scene(), format="rgb24").reformat(
        format="nv12"
    )
    outside = np.full((180, 320), -50, np.float32)
    planes = yuv_planes(native, (320, 180), writable=False)
    got = warp_yuv(planes, outside, outside).to_ndarray(format="rgb24")
    assert got.max() == 0


@pytest.mark.parametrize("change", ["full range", "tagged matrix", "odd output"])
def test_pictures_the_plane_warp_cannot_match_use_rgb(change):
    native = av.VideoFrame.from_ndarray(_scene(), format="rgb24").reformat(
        format="yuv420p"
    )
    size = (320, 180)
    if change == "full range":
        native.color_range = 2
    elif change == "tagged matrix":
        native.colorspace = 1
    else:
        size = (321, 180)
    assert yuv_planes(native, size, writable=False) is None


def test_writable_planes_leave_the_decoded_frame_alone():
    native = av.VideoFrame.from_ndarray(_scene(), format="rgb24").reformat(
        format="yuv420p"
    )
    before = native.to_ndarray()
    planes = yuv_planes(native, (320, 180), writable=True)
    for plane in (planes.luma, *planes.chroma):
        plane[:] = 0
    np.testing.assert_array_equal(native.to_ndarray(), before)


@pytest.mark.parametrize("pixel_format", ["yuv420p", "nv12"])
def test_stitch_map_on_planes_matches_rgb(pixel_format):
    mapping = render_stitch.StitchMap(
        seam_x=320,
        half_width=55,
        join_width=3,
        rows=(105, 255),
        edge_taper=(12, 12),
        right_minus_left_px=[(105, 11, -6), (254, 13, -4)],
    )
    native = av.VideoFrame.from_ndarray(_scene(), format="rgb24").reformat(
        format=pixel_format
    )
    rgb = native.to_ndarray(format="rgb24")
    before = rgb.copy()
    render_stitch._Rejoin(mapping, W, H).apply_in_place(rgb, 1.0)
    assert np.abs(rgb.astype(int) - before).max() > 0
    planes = yuv_planes(native, (320, 180), writable=True)
    render_stitch._Rejoin(mapping, W, H).apply_in_place(planes.luma, 1.0)
    half = render_stitch._Rejoin(mapping, W, H, subsample=2)
    for plane in planes.chroma:
        half.apply_in_place(plane, 1.0)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    got = warp_yuv(planes, x, y).to_ndarray(format="yuv420p")
    want = av.VideoFrame.from_ndarray(rgb, format="rgb24").to_ndarray(format="yuv420p")
    assert np.abs(got.astype(int) - want).max() <= 3


def test_read_ahead_keeps_order_then_raises():
    def source():
        yield from range(20)
        raise OSError("bad packet")

    ahead = ReadAhead(source(), 3)
    seen = []
    with pytest.raises(OSError, match="bad packet"):
        for item in ahead:
            seen.append(item)
    assert seen == list(range(20))
    ahead.close()


def test_read_ahead_close_stops_a_waiting_source():
    closed = threading.Event()

    def source():
        try:
            while True:
                yield 1
        finally:
            closed.set()

    ahead = ReadAhead(source(), 2)
    assert next(ahead) == 1
    ahead.close()
    assert closed.wait(5)


def _clip(path, frames=12):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        scene = _scene()
        for i in range(frames):
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(np.roll(scene, i, axis=1), format="rgb24")
            ):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def _render(tmp_path, name, **settings):
    source, out = tmp_path / "in.mp4", tmp_path / name
    if not source.exists():
        _clip(source)
        (tmp_path / "path.json").write_text(
            json.dumps({"g_start": 0, "frames": [[W / 2, H / 2, 60.0]] * 12}),
            encoding="utf-8",
        )
    cfg = RenderStepConfig(
        render_output_width=320, render_output_height=180, **settings
    )
    render._render_video(str(source), str(out), str(tmp_path / "path.json"), None, cfg)
    return out


def _pts(path):
    with av.open(str(path)) as media:
        return [frame.pts for frame in media.decode(video=0)]


def test_a_failing_graphics_chip_renders_on_the_cpu(tmp_path, monkeypatch, caplog):
    want = _render(tmp_path, "cpu.mp4", render_encoder="software")
    opened = []
    real = render.open_render_source

    def failing(path, hardware):
        opened.append(hardware)
        container = real(path, False)
        if hardware:
            container.close()
            raise av.error.ValueError(22, "no such device")
        return container

    monkeypatch.setattr(render, "intel_decode_suitable", lambda path: False)
    monkeypatch.setattr(render, "hardware_decode_available", lambda: True)
    monkeypatch.setattr(render, "open_render_source", failing)
    got = _render(tmp_path, "fallback.mp4", render_decoder="hardware")
    assert opened == [True, False]
    assert "starting again on the CPU" in caplog.text
    assert got.read_bytes() == want.read_bytes()


def test_a_decoder_that_drops_frames_is_not_trusted(tmp_path, monkeypatch, caplog):
    real_open, real_frames = render.open_render_source, render.native_frames
    dropping = {"on": False}

    def opened(path, hardware):
        dropping["on"] = hardware
        return real_open(path, False)

    def frames(packet, path, decoder=None):
        for frame in real_frames(packet, path, decoder):
            if dropping["on"] and frame.pts == _pts(tmp_path / "in.mp4")[5]:
                continue
            yield frame

    monkeypatch.setattr(render, "intel_decode_suitable", lambda path: False)
    monkeypatch.setattr(render, "hardware_decode_available", lambda: True)
    monkeypatch.setattr(render, "open_render_source", opened)
    monkeypatch.setattr(render, "native_frames", frames)
    out = _render(tmp_path, "out.mp4", render_decoder="hardware")
    assert "decoded 11 frames from 12 video packets" in caplog.text
    assert _pts(out) == _pts(tmp_path / "in.mp4")


def test_hardware_is_windows_only(monkeypatch):
    monkeypatch.setattr(render_video.sys, "platform", "linux")
    assert not render_video.hardware_decode_available()
    assert not render_video.hardware_encode_available()


def test_hardware_decode_refuses_a_rotated_source(tmp_path, monkeypatch):
    """The first picture is read through the rotation check before the chip is used
    (PyAV cannot write a rotation tag, so the decoded frame reports one here)."""
    from types import SimpleNamespace

    from video_grouper.utils.video_rotation import RotatedVideoError, refuse_rotated

    _clip(tmp_path / "in.mp4")

    def tagged(packet, path, decoder=None):
        for _frame in packet.decode():
            refuse_rotated(SimpleNamespace(rotation=-180), path)
            yield _frame

    monkeypatch.setattr(render_video, "native_frames", tagged)
    with pytest.raises(RotatedVideoError):
        render_video.hardware_decode_suitable(str(tmp_path / "in.mp4"))


def test_tagged_colours_are_not_decoded_on_the_chip(tmp_path):
    source = tmp_path / "full.mp4"
    with av.open(str(source), "w") as out:
        stream = out.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        stream.codec_context.color_range = 2
        for _ in range(3):
            frame = av.VideoFrame.from_ndarray(_scene(), format="rgb24").reformat(
                format="yuv420p", dst_color_range=2
            )
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    assert not render_video.hardware_decode_suitable(str(source))
    _clip(tmp_path / "plain.mp4")
    assert render_video.hardware_decode_suitable(str(tmp_path / "plain.mp4"))


@pytest.fixture(autouse=True)
def fresh_encoder_trial():
    render_video.intel_encode_available.cache_clear()
    yield
    render_video.intel_encode_available.cache_clear()


def _stand_in_chip(monkeypatch):
    """Let FFmpeg's own H.264 decoder and libx264 play Intel's, so this runs on any
    computer."""
    monkeypatch.setattr(render_video.sys, "platform", "win32")
    for module in (render, render_video):  # a Mac has a chip of its own
        monkeypatch.setattr(module, "APPLE", False)
    monkeypatch.setattr(intel_video, "DECODERS", {"h264": "h264"})
    monkeypatch.setattr(render_video, "_INTEL_ENCODER", "libx264")
    monkeypatch.setattr(render_video, "_INTEL_ENCODER_OPTIONS", {})


def test_an_intel_decoder_is_used_and_gives_every_picture(
    tmp_path, monkeypatch, caplog
):
    caplog.set_level(logging.INFO)
    _render(tmp_path, "cpu.mp4", render_decoder="software", render_encoder="software")
    assert "on the graphics chip" not in caplog.text
    _stand_in_chip(monkeypatch)
    out = _render(tmp_path, "chip.mp4")
    assert "decoding on the graphics chip (h264)" in caplog.text
    assert "encoding on the graphics chip" in caplog.text
    assert "starting again" not in caplog.text
    assert _pts(out) == _pts(tmp_path / "in.mp4")


def test_after_a_standstill_the_film_is_made_without_the_chip(
    tmp_path, monkeypatch, caplog
):
    caplog.set_level(logging.INFO)
    _stand_in_chip(monkeypatch)
    monkeypatch.setattr(intel_video, "chip_allowed", False)
    _render(tmp_path, "cpu.mp4", render_decoder="hardware", render_encoder="hardware")
    assert "on the graphics chip" not in caplog.text
    assert "starting again" not in caplog.text


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows library")
def test_d3d12_stays_loaded_once_the_chip_is_used():
    """Unloading it when Intel's decoder closed could wait forever."""
    import ctypes
    import subprocess

    code = (
        "import ctypes; from video_grouper.utils import intel_video as v; "
        "v.keep_d3d12_loaded(); f = ctypes.WinDLL('kernel32').GetModuleHandleW; "
        "f.restype = ctypes.c_void_p; print(bool(f('d3d12.dll')))"
    )
    try:
        ctypes.WinDLL("d3d12.dll")
    except OSError:
        pytest.skip("no d3d12.dll here")
    shown = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert shown.stdout.strip() == "True"


def test_an_intel_decoder_keeps_the_source_clock_to_the_last_picture(
    tmp_path, monkeypatch
):
    """The pictures it still holds at the end come without a packet."""
    _clip(tmp_path / "in.mp4")
    _stand_in_chip(monkeypatch)
    with av.open(str(tmp_path / "in.mp4")) as media:
        video = media.streams.video[0]
        decoder = intel_video.IntelDecoder(video)
        got = [
            (frame.pts, frame.time_base)
            for packet in media.demux(video)
            for frame in render_video.native_frames(packet, "in.mp4", decoder)
        ]
        assert got == [(pts, video.time_base) for pts in _pts(tmp_path / "in.mp4")]


def test_a_computer_without_the_intel_chip_decodes_on_the_cpu(tmp_path, monkeypatch):
    source = str(tmp_path / "in.mp4")
    _clip(source)
    _stand_in_chip(monkeypatch)
    assert render_video.intel_decode_suitable(source)

    def missing(self, packet):  # no chip, or a driver that is too old
        raise av.error.ExternalError(-1, "no such device")

    with monkeypatch.context() as patched:
        patched.setattr(intel_video.IntelDecoder, "decode", missing)
        assert not render_video.intel_decode_suitable(source)
    with monkeypatch.context() as patched:
        patched.setattr(intel_video, "DECODERS", {"h264": "no_such_decoder"})
        assert not render_video.intel_decode_suitable(source)
    monkeypatch.setattr(render_video.sys, "platform", "linux")
    assert not render_video.intel_decode_suitable(source)


@pytest.mark.parametrize(
    ("encoder", "options"),
    [
        ("no_such_encoder", {}),  # a build or a computer without it
        ("libx264", {"preset": "no such preset"}),  # a driver that refuses the options
        ("libx264", {"qp": "51"}),  # a driver that writes unusable pictures
    ],
)
def test_an_encoder_that_fails_its_trial_is_not_used(
    tmp_path, monkeypatch, caplog, encoder, options
):
    caplog.set_level(logging.INFO)
    _stand_in_chip(monkeypatch)
    assert render_video.intel_encode_available()
    render_video.intel_encode_available.cache_clear()
    monkeypatch.setattr(render_video, "_INTEL_ENCODER", encoder)
    monkeypatch.setattr(render_video, "_INTEL_ENCODER_OPTIONS", options)
    assert not render_video.intel_encode_available()
    out = _render(tmp_path, "out.mp4")
    assert "encoding on the graphics chip" not in caplog.text
    assert "starting again" not in caplog.text
    assert _pts(out) == _pts(tmp_path / "in.mp4")


@pytest.mark.parametrize("part", ["decoder", "encoder"])
def test_a_chip_that_fails_in_mid_film_is_replaced_by_the_cpu(
    tmp_path, monkeypatch, caplog, part
):
    _stand_in_chip(monkeypatch)
    failed = []

    def lost(*args):
        failed.append(part)
        raise av.error.ExternalError(-1, "device lost")

    if part == "decoder":
        real_frames = render.native_frames

        def frames(packet, path, decoder=None):
            for frame in real_frames(packet, path, decoder):
                if decoder is not None and frame.pts >= half:
                    lost()
                yield frame

        monkeypatch.setattr(render, "native_frames", frames)
    else:
        real_stream = render.add_render_stream

        class Failing:
            def __init__(self, stream):
                self.stream, self.pictures = stream, 0

            def __getattr__(self, name):
                return getattr(self.stream, name)

            def encode(self, *frame):
                self.pictures += 1
                return lost() if self.pictures > 6 else self.stream.encode(*frame)

        def stream(*args):
            made = real_stream(*args)
            return Failing(made) if args[-1] else made

        monkeypatch.setattr(render, "add_render_stream", stream)
    _clip(tmp_path / "in.mp4")
    (tmp_path / "path.json").write_text(
        json.dumps({"g_start": 0, "frames": [[W / 2, H / 2, 60.0]] * 12}),
        encoding="utf-8",
    )
    source = _pts(tmp_path / "in.mp4")
    half = source[6]
    out = _render(tmp_path, "out.mp4")
    assert failed == [part]
    assert "starting again on the CPU" in caplog.text
    assert re.search(r"stopped after \d+ pictures, at 0\.\d\d s", caplog.text)
    assert _pts(out) == source


def _camera_clip(path, frames):
    """Like a camera's: sound, uneven steps, and here and there a picture left out."""
    steps = [4500, 4590, 4410, 9000, 4590, 4500, 4500, 2250, 9090]
    pts = [0]
    while len(pts) < frames:
        pts.append(pts[-1] + steps[len(pts) % len(steps)])
    with av.open(str(path), "w") as out:
        video = out.add_stream("libx264", rate=20, options={"bf": "0"})
        video.width, video.height, video.pix_fmt = W, H, "yuv420p"
        video.codec_context.time_base = Fraction(1, 90000)
        sound = out.add_stream("aac", rate=16000)
        for i, at in enumerate(pts):
            shown = np.roll(_scene(), 5 * i, axis=1)
            frame = av.VideoFrame.from_ndarray(shown, format="rgb24")
            frame.pts, frame.time_base = at, Fraction(1, 90000)
            out.mux(video.encode(frame))
        out.mux(video.encode())
        for i in range(pts[-1] * 16000 // 90000 // 1024):
            noise = np.random.default_rng(i).normal(0, 0.1, (1, 1024))
            heard = av.AudioFrame.from_ndarray(noise.astype(np.float32), "fltp", "mono")
            heard.rate, heard.pts = 16000, i * 1024
            out.mux(sound.encode(heard))
        out.mux(sound.encode())


def _packets(path, kind):
    with av.open(str(path)) as media:
        stream = next(s for s in media.streams if s.type == kind)
        return [
            (float(p.pts * p.time_base), float(p.dts * p.time_base), p.size)
            for p in media.demux(stream)
            if p.size
        ]


@pytest.mark.parametrize("between", ["0", "3"])  # with and without B-pictures
def test_an_encoder_whose_decode_times_go_back_does_not_stop_the_film(
    tmp_path, monkeypatch, caplog, between
):
    """Intel's did, by 33 ticks, after a picture that the camera had left out."""
    frames = 90
    _camera_clip(tmp_path / "in.mp4", frames)
    (tmp_path / "path.json").write_text(
        json.dumps({"g_start": 0, "frames": [[W / 2, H / 2, 60.0]] * frames}),
        encoding="utf-8",
    )
    _stand_in_chip(monkeypatch)
    monkeypatch.setattr(render_video, "_INTEL_ENCODER_OPTIONS", {"bf": between})
    real_stream = render.add_render_stream

    class Estimating:
        def __init__(self, stream):
            self.stream, self.last = stream, None

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def encode(self, *frame):
            packets = self.stream.encode(*frame)
            for packet in packets:
                if self.last is not None:
                    packet.dts = self.last - 33
                self.last = packet.dts
            return packets

    monkeypatch.setattr(
        render, "add_render_stream", lambda *args: Estimating(real_stream(*args))
    )
    out = _render(tmp_path, "out.mp4")
    assert "starting again" not in caplog.text
    assert _pts(out) == _pts(tmp_path / "in.mp4")
    assert _packets(out, "audio") == _packets(tmp_path / "in.mp4", "audio")
    pictures = _packets(out, "video")
    assert len(pictures) == frames
    assert (sorted(pictures) != pictures) == (between != "0")
    decode = [dts for _, dts, _ in pictures]
    assert all(a < b for a, b in zip(decode, decode[1:], strict=False))
    assert all(dts <= pts for pts, dts, _ in pictures)


def test_decode_times_rise_over_a_left_out_picture_and_never_pass_the_picture():
    """The pictures' times, and the order in the file, around such a gap."""
    shown = [0, 4500, 9090, 13500, 22500, 27090, 31590, 36090, 40590]
    in_file = [0, 22500, 9090, 4500, 13500, 40590, 31590, 27090, 36090]
    times = render_video.DecodeTimes(Fraction(20), Fraction(1, 90000))
    for pts in shown:
        times.picture(pts)
    got = []
    for pts in in_file:
        packet = av.Packet(1)
        packet.pts = pts
        times.stamp(packet)
        assert packet.dts <= pts
        got.append(packet.dts)
    assert got == [-9000, -4500, *shown[:-2]]


@pytest.mark.parametrize("missing", [0, 5, 11])
def test_a_picture_the_chip_leaves_out_is_noticed(tmp_path, monkeypatch, missing):
    _clip(tmp_path / "in.mp4")
    _stand_in_chip(monkeypatch)
    pts = _pts(tmp_path / "in.mp4")
    with av.open(str(tmp_path / "in.mp4")) as media:
        chip = intel_video.IntelDecoder(media.streams.video[0])
        real = chip._context

        class Leaky:
            def decode(self, packet):
                return [f for f in real.decode(packet) if f.pts != pts[missing]]

        chip._context = Leaky()
        got = []
        with pytest.raises(intel_video.IntelDecodeError, match="left out"):
            for packet in media.demux(video=0):
                for frame in chip.decode(packet):
                    got.append(frame.pts)  # noqa: PERF401 - keep those before the error
    assert got == pts[:missing]


def test_a_chip_with_other_pixels_is_not_used(tmp_path, monkeypatch):
    source = str(tmp_path / "in.mp4")
    _clip(source)
    _stand_in_chip(monkeypatch)
    real = render_video.native_frames

    def off_by_one(packet, path, decoder=None):
        for frame in real(packet, path, decoder):
            if decoder is not None:
                pixels = frame.to_ndarray()
                pixels[0, 0] ^= 1
                changed = av.VideoFrame.from_ndarray(pixels, format="yuv420p")
                changed.pts = frame.pts
                frame = changed
            yield frame

    monkeypatch.setattr(render_video, "native_frames", off_by_one)
    assert not render_video.intel_decode_suitable(source)


def test_input_faults_are_not_retried_on_the_cpu(tmp_path, monkeypatch):
    calls = []

    def once(*args, **kwargs):
        calls.append(kwargs.get("hardware_encode"))
        raise ValueError("render motion: source dimensions mismatch")

    monkeypatch.setattr(render, "hardware_encode_available", lambda: True)
    monkeypatch.setattr(render, "_render_once", once)
    cfg = RenderStepConfig(render_decoder="software", render_encoder="hardware")
    with pytest.raises(ValueError, match="render motion"):
        render._render_video("in.mp4", "out.mp4", "path.json", None, cfg)
    assert calls == [True]


def test_a_retried_pass_logs_each_viewport_once(tmp_path, monkeypatch):
    lines = []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    render.viewport_logger.addHandler(handler)
    render.viewport_logger.setLevel(logging.INFO)
    real = render.open_render_source

    def failing(path, hardware):
        container = real(path, False)
        if hardware:
            for _ in container.decode(video=0):
                break
            raise av.error.ValueError(22, "device lost")
        return container

    monkeypatch.setattr(render, "intel_decode_suitable", lambda path: False)
    monkeypatch.setattr(render, "hardware_decode_available", lambda: True)
    monkeypatch.setattr(render, "open_render_source", failing)
    try:
        _render(tmp_path, "out.mp4", render_decoder="hardware")
    finally:
        render.viewport_logger.removeHandler(handler)
    frames = [json.loads(line)["f"] for line in lines]
    assert frames == list(range(1, 13))
