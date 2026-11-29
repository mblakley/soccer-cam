"""Every pipeline step that rewrites the video must carry the source audio.

The game's start and end are found by listening for whistles, and the final
upload plays this audio, so a step that writes a video-only file silently
breaks both. These tests encode a tiny real mp4 with an AAC track, run each
rewriting path for real, and inspect the streams of the file it produced.
They override conftest's autouse PyAV / filesystem mocks (same pattern as
tests/test_audio_padding.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from video_grouper.utils.stitch_remap import StitchProfile, write_profile

_W, _H, _FPS, _RATE = 128, 64, 10, 16000


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    yield


@pytest.fixture(autouse=True)
def mock_file_system():
    yield


def _write_source(path: Path, seconds: float = 2.0) -> None:
    """A small mp4: mpeg4 video plus a non-silent AAC track."""
    import av
    import numpy as np

    with av.open(str(path), "w", format="mp4") as container:
        vstream = container.add_stream("mpeg4", rate=_FPS)
        vstream.width, vstream.height, vstream.pix_fmt = _W, _H, "yuv420p"
        astream = container.add_stream("aac", rate=_RATE)
        for i in range(int(seconds * _FPS)):
            img = np.full((_H, _W, 3), (i * 10) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(
                format="yuv420p", threads=1
            )
            frame.pts = i
            for pkt in vstream.encode(frame):
                container.mux(pkt)
        for pkt in vstream.encode(None):
            container.mux(pkt)
        t = np.arange(int(seconds * _RATE)) / _RATE
        tone = (0.3 * np.sin(2 * np.pi * 3000 * t)).astype("float32")
        for start in range(0, tone.size, 1024):
            chunk = np.stack([tone[start : start + 1024]] * 2)
            aframe = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
            aframe.sample_rate = _RATE
            for pkt in astream.encode(aframe):
                container.mux(pkt)
        for pkt in astream.encode(None):
            container.mux(pkt)


def _audio_packets(path: Path) -> tuple[str, int, list[bytes]]:
    """(codec, sample rate, payload of every audio packet) of ``path``'s audio."""
    import av

    with av.open(str(path)) as container:
        assert container.streams.audio, f"{path.name} has no audio stream"
        audio = container.streams.audio[0]
        payloads = [bytes(p) for p in container.demux(audio) if p.dts is not None]
        return audio.codec_context.name, audio.rate, payloads


def _video_frame_count(path: Path) -> int:
    import av

    with av.open(str(path)) as container:
        return sum(1 for _ in container.decode(video=0))


def test_stitch_correct_copies_the_audio_unchanged(tmp_path: Path) -> None:
    from video_grouper.pipeline.steps.stitch_correct import _correct_video

    src = tmp_path / "game.mp4"
    _write_source(src)
    profile = tmp_path / "profile.json"
    write_profile(
        StitchProfile(
            source_width=_W,
            source_height=_H,
            seam_x=_W // 2,
            dx_anchors=[(0, -2), (_H, 0)],
        ),
        profile,
    )
    out = tmp_path / "game.stitched.mp4"

    assert _correct_video(str(src), str(out), str(profile))

    # Stream-copied: the same codec, rate and the very same packet bytes.
    assert _audio_packets(out) == _audio_packets(src)
    # The video still has every frame.
    assert _video_frame_count(out) == _video_frame_count(src)


def test_every_fanout_render_variant_carries_the_audio(tmp_path: Path) -> None:
    import importlib

    from video_grouper.pipeline.base import StepContext
    from video_grouper.pipeline.manifest import PipelineManifest

    # Importing the render step module registers the "render" frame consumer.
    importlib.import_module("video_grouper.pipeline.steps.render")
    from video_grouper.pipeline.steps.fanout import FanoutStepConfig, FrameFanoutStep

    src = tmp_path / "game.mp4"
    _write_source(src)
    n_frames = _video_frame_count(src)
    camera_path = tmp_path / "camera_path.json"
    camera_path.write_text(
        json.dumps({"g_start": 0, "frames": [[_W / 2, _H / 2, 60.0]] * n_frames})
    )

    render = {
        "camera_path_key": "camera_path_path",
        "render_output_width": 64,
        "render_output_height": 32,
        "render_projection": "pinhole",
    }
    step = FrameFanoutStep(
        FanoutStepConfig.model_validate(
            {
                "consumers": [
                    {
                        "type": "render",
                        "config": {
                            **render,
                            "output_key": k,
                            "output_name": f"{k}.mp4",
                        },
                    }
                    for k in ("variant_a", "variant_b")
                ]
            }
        )
    )
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(src), str(tmp_path / "out.mp4")
    )
    manifest.put("camera_path_path", str(camera_path))
    ctx = StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)

    step._run_sync(str(src), ctx, manifest)

    expected = _audio_packets(src)
    for key in ("variant_a", "variant_b"):
        out = Path(manifest.get(key))
        assert _audio_packets(out) == expected, key
        assert _video_frame_count(out) == n_frames, key
