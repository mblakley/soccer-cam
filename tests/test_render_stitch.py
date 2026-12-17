"""Exercise reviewed native stitch windows through the normal render step."""

import json
from fractions import Fraction
from hashlib import file_digest, sha256
from pathlib import Path

import av
import numpy as np
import pytest

from video_grouper.pipeline.base import StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps import render, render_motion, render_stitch
from video_grouper.pipeline.steps.render import RenderStep, RenderStepConfig

W, H, N = 640, 360, 8


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():  # noqa: PT004
    yield None


@pytest.fixture
def render_case(tmp_path):
    # A small clip runs the same rejoin and projection code on every frame.
    source = tmp_path / "native.mp4"
    rng = np.random.default_rng(63)
    scene = rng.integers(16, 235, (H, W, 3), dtype=np.uint8)
    scene = np.repeat(np.repeat(scene[::5, ::5], 5, axis=0), 5, axis=1)
    with av.open(str(source), mode="w") as out:
        stream = out.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        audio = out.add_stream("aac", rate=48000)
        audio.layout = "mono"
        for i in range(N):
            frame = av.VideoFrame.from_ndarray(scene, format="rgb24")
            frame.pts = i
            for packet in stream.encode(frame):
                out.mux(packet)
            sound = av.AudioFrame.from_ndarray(
                np.zeros((1, 2400), dtype=np.float32), format="fltp", layout="mono"
            )
            sound.sample_rate, sound.pts = 48000, i * 2400
            for packet in audio.encode(sound):
                out.mux(packet)
        for encoder in (stream, audio):
            for packet in encoder.encode():
                out.mux(packet)
    with av.open(str(source)) as media:
        video = media.streams.video[0]
        pts = [frame.pts for frame in media.decode(video)]
        tb = video.time_base
    camera = tmp_path / "camera_path.json"
    camera.write_text(
        json.dumps({"g_start": 0, "frames": [[W / 2, H / 2, 60.0]] * N}),
        encoding="utf-8",
    )
    profile = {
        "format": "render_stitch/1",
        "input_sha256": sha256(source.read_bytes()).hexdigest(),
        "camera": "reolink",
        "source_size": [W, H],
        "time_base": [tb.numerator, tb.denominator],
        "decision": "applied",
        "evidence": {"summary": "Synthetic crossing", "sha256": "a" * 64},
        "windows": [
            {
                "start_frame": 2,
                "pts": pts[2:6],
                "ramp_frames": 1,
                "map": {
                    "seam_x": 320,
                    "half_width": 55,
                    "join_width": 3,
                    "rows": [105, 255],
                    "edge_taper": [12, 12],
                    "right_minus_left_px": [[105, 11, -6], [254, 13, -4]],
                },
            }
        ],
    }
    ctx = StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)
    return source, ctx, camera, profile


async def _render(case, name, profile=None, *, installed=False, motion=None):
    source, ctx, camera, _ = case
    out = ctx.group_dir / name
    manifest = PipelineManifest.load_or_init(ctx.group_dir, str(source), str(out))
    manifest.put("camera_path_path", str(camera))
    if profile is not None:
        path = ctx.group_dir / "profile.json"
        path.write_text(json.dumps(profile), encoding="utf-8")
        manifest.put("render_stitch_path", str(path))
    if installed:
        manifest.put("stitched_path", str(source))
    if motion is not None:
        manifest.put("render_motion_path", str(motion))
    cfg = RenderStepConfig(render_output_width=320, render_output_height=180)
    assert await RenderStep(cfg).run(manifest, ctx)
    receipt = Path(manifest.get("render_stitch_receipt_path"))
    return out, json.loads(receipt.read_text(encoding="utf-8"))


def _frames(path):
    with av.open(str(path)) as media:
        frames = list(media.decode(video=0))
        clocks = [frame.pts * frame.time_base for frame in frames]
        return clocks, [frame.to_ndarray(format="rgb24") for frame in frames]


def _audio(path):
    with av.open(str(path)) as media:
        return [
            (packet.pts * packet.time_base, bytes(packet))
            for packet in media.demux(audio=0)
            if packet.pts is not None
        ]


@pytest.mark.asyncio
async def test_reviewed_windows_apply_before_crop_and_preserve_media_clock(
    render_case, monkeypatch
):
    source, _, _, profile = render_case
    before_encode = []
    warp = render.warp_yuv

    def capture(*args):
        pixels = warp(*args)
        before_encode.append(pixels.to_ndarray())
        return pixels

    monkeypatch.setattr(render, "warp_yuv", capture)
    monkeypatch.setattr(render, "WARP_THREADS", 1)  # capture in source order
    plain, _ = await _render(render_case, "plain.mp4")
    stitched, receipt = await _render(render_case, "stitched.mp4", profile)
    assert receipt["status"] == "applied"
    assert receipt["applied_frames"] == 3
    assert receipt["input_sha256"] == profile["input_sha256"]
    assert _audio(stitched) == _audio(source)
    pts, before = _frames(plain)
    after_pts, after = _frames(stitched)
    assert pts == after_pts == _frames(source)[0]
    difference = [
        float(np.mean(np.abs(a.astype(np.int16) - b)))
        for a, b in zip(before, after, strict=True)
    ]
    assert min(difference[3:6]) > 2
    # The encoder predicts across frames, so compare unaffected frames exactly
    # before encoding, where compression drift cannot hide window bleed.
    for i in (0, 1, 2, 6, 7):
        np.testing.assert_array_equal(before_encode[i], before_encode[N + i])


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("truncate_clock", [False, True])
async def test_whole_source_profile_covers_first_and_last_decoded_frames(
    render_case, truncate_clock
):
    source, _, _, profile = render_case
    with av.open(str(source)) as media:
        pts = [frame.pts for frame in media.decode(video=0)]
    profile["coverage"] = "whole_source"
    profile["windows"][0].update(
        start_frame=0, pts=pts[:-1] if truncate_clock else pts, ramp_frames=0
    )
    if truncate_clock:
        with pytest.raises(ValueError, match="extra decoded frames"):
            await _render(render_case, "short-clock.mp4", profile)
        assert not source.with_name("short-clock.mp4").exists()
        return

    plain, _ = await _render(render_case, "plain.mp4")
    stitched, receipt = await _render(render_case, "whole-source.mp4", profile)
    assert receipt["status"] == "applied" and receipt["applied_frames"] == N
    before_clock, before = _frames(plain)
    after_clock, after = _frames(stitched)
    assert before_clock == after_clock == _frames(source)[0]
    assert _audio(stitched) == _audio(source)
    for i in (0, N - 1):
        assert np.mean(np.abs(before[i].astype(np.int16) - after[i])) > 2


@pytest.mark.integration
def test_whole_source_profile_rejects_skipped_frame(render_case):
    _, _, _, profile = render_case
    profile["coverage"] = "whole_source"
    profile["windows"][0].update(start_frame=0, pts=[10, 20, 30], ramp_frames=0)
    stitch = render_stitch.NativeStitchCorrection(
        render_stitch.NativeStitchProfile.model_validate(profile), "a" * 64
    )
    image = np.zeros((H, W, 3), dtype=np.uint8)
    time_base = Fraction(*profile["time_base"])
    stitch.apply_in_place(image, 0, 10, time_base)
    with pytest.raises(ValueError, match="frames must arrive in order"):
        stitch.apply_in_place(image, 2, 30, time_base)


@pytest.mark.asyncio
async def test_motion_and_stitch_verify_the_same_input_once(render_case, monkeypatch):
    source, ctx, _, profile = render_case
    with av.open(str(source)) as media:
        pts = [frame.pts for frame in media.decode(video=0)]
    track = ctx.group_dir / "motion.json"
    track.write_text(
        json.dumps(
            {
                "format": "render_motion/1",
                "input_sha256": profile["input_sha256"],
                "source_size": profile["source_size"],
                "time_base": profile["time_base"],
                "safe_inset": [0, 0],
                "frames": [
                    {"pts": p, "sampling_affine": [[1, 0, 0], [0, 1, 0]]} for p in pts
                ],
            }
        ),
        encoding="utf-8",
    )
    hashed = []

    def capture_hash(stream, name):
        hashed.append(Path(stream.name))
        return file_digest(stream, name)

    monkeypatch.setattr(render_motion, "file_digest", capture_hash)
    monkeypatch.setattr(render_stitch, "file_digest", capture_hash)
    output, receipt = await _render(render_case, "combined.mp4", profile, motion=track)
    assert receipt["applied_frames"] == 3
    assert hashed == [source]

    original = output.read_bytes()
    source_digest = profile["input_sha256"]
    profile["input_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="render stitch: source SHA-256 mismatch"):
        await _render(render_case, output.name, profile, motion=track)
    assert hashed == [source, source]
    assert output.read_bytes() == original

    profile["input_sha256"] = source_digest
    real_render = render._render_video

    def change_source_during_render(*args):
        size = real_render(*args)
        with source.open("ab") as stream:
            stream.write(b"changed")
        return size

    monkeypatch.setattr(render, "_render_video", change_source_during_render)
    with pytest.raises(RuntimeError, match="source changed"):
        await _render(render_case, output.name, profile, motion=track)
    assert hashed == [source, source, source]
    assert output.read_bytes() == original


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["clock mismatch", "SHA-256 mismatch", "outlast"])
async def test_untrusted_window_keeps_the_previous_render(render_case, reason):
    _, ctx, _, profile = render_case
    if reason == "clock mismatch":
        profile["windows"][0]["pts"][-1] += 1
    elif reason == "SHA-256 mismatch":
        profile["input_sha256"] = "a" * 64
    else:
        profile["windows"][0]["start_frame"] = N
    output = ctx.group_dir / "existing.mp4"
    output.write_bytes(b"previous usable output")
    with pytest.raises(ValueError, match=reason):
        await _render(render_case, output.name, profile)
    assert output.read_bytes() == b"previous usable output"
    assert not (ctx.group_dir / "render-stitch-receipt.json").exists()


@pytest.mark.asyncio
async def test_the_install_profile_takes_precedence(render_case):
    _, _, _, profile = render_case
    profile["input_sha256"] = "a" * 64
    _, receipt = await _render(render_case, "untouched.mp4", profile, installed=True)
    assert receipt == {
        "status": "not_applicable",
        "reason": "install_profile_already_applied",
        "applied_frames": 0,
    }
