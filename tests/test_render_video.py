"""The render step's decode-ahead thread, plane warp and hardware fallback."""

import json
import logging
import threading

import av
import cv2
import numpy as np
import pytest

from video_grouper.pipeline.steps import render, render_stitch, render_video
from video_grouper.pipeline.steps.render import RenderStepConfig
from video_grouper.pipeline.steps.render_video import ReadAhead, warp_yuv, yuv_planes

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
    want = _render(tmp_path, "cpu.mp4")
    opened = []
    real = render.open_render_source

    def failing(path, hardware):
        opened.append(hardware)
        container = real(path, False)
        if hardware:
            container.close()
            raise av.error.ValueError(22, "no such device")
        return container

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

    def frames(packet, path):
        for frame in real_frames(packet, path):
            if dropping["on"] and frame.pts == _pts(tmp_path / "in.mp4")[5]:
                continue
            yield frame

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

    def tagged(packet, path):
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


def test_input_faults_are_not_retried_on_the_cpu(tmp_path, monkeypatch):
    calls = []

    def once(*args, **kwargs):
        calls.append(kwargs.get("hardware_encode"))
        raise ValueError("render motion: source dimensions mismatch")

    monkeypatch.setattr(render, "hardware_encode_available", lambda: True)
    monkeypatch.setattr(render, "_render_once", once)
    cfg = RenderStepConfig(render_encoder="hardware")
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

    monkeypatch.setattr(render, "hardware_decode_available", lambda: True)
    monkeypatch.setattr(render, "open_render_source", failing)
    try:
        _render(tmp_path, "out.mp4", render_decoder="hardware")
    finally:
        render.viewport_logger.removeHandler(handler)
    frames = [json.loads(line)["f"] for line in lines]
    assert frames == list(range(1, 13))
