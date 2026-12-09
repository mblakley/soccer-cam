"""Requested stabilization: the source-clock motion track and the renderer that
applies it.

The motion track is bound to the exact source bytes and to every decoded
frame's presentation timestamp; the renderer refuses a track that does not
match, and keeps the previous output when it does. Synthetic clips only.
"""

from __future__ import annotations

import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import av
import numpy as np
import pytest

from video_grouper.pipeline.steps.motion_analysis import (
    MotionAnalysisConfig,
    analyze_motion,
)
from video_grouper.pipeline.steps.render import (
    RenderStep,
    RenderStepConfig,
    _render_video,
)
from video_grouper.pipeline.steps.render_motion import (
    RenderMotion,
    source_coordinates,
)

W, H, FRAMES = 640, 360, 12
# Camera shake: a known per-frame pixel offset of the whole scene.
SHAKE = [(0, 0), (3, -2), (-2, 3), (4, 1), (-3, -3), (2, 2)] * 2


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():  # noqa: PT004
    yield None


def _clip(path: Path, shake=SHAKE) -> list[int]:
    """Encode a textured scene shaken by ``shake``; return the frame PTS."""
    rng = np.random.default_rng(7)
    scene = rng.integers(0, 255, (H + 40, W + 40, 3), dtype=np.uint8)
    scene = np.repeat(np.repeat(scene[::4, ::4], 4, axis=0), 4, axis=1)
    pts = []
    with av.open(str(path), mode="w") as out:
        stream = out.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        stream.options = {"crf": "12", "preset": "ultrafast"}
        for i, (dx, dy) in enumerate(shake[:FRAMES]):
            img = np.ascontiguousarray(
                scene[20 + dy : 20 + dy + H, 20 + dx : 20 + dx + W]
            )
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            frame.pts = i
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    with av.open(str(path)) as media:
        pts = [f.pts for f in media.decode(media.streams.video[0])]
    return pts


def _field(path: Path) -> Path:
    poly = [
        [20, 330], [170, 335], [320, 340], [470, 335], [620, 330],
        [580, 140], [450, 130], [320, 125], [190, 130], [60, 140],
    ]  # fmt: skip
    path.write_text(json.dumps({"polygon": poly}), encoding="utf-8")
    return path


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# The motion track
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strength", ["light", "standard", "heavy", "extreme"])
def test_analysis_binds_every_source_frame_and_stays_in_budget(tmp_path, strength):
    clip = tmp_path / "in.mp4"
    pts = _clip(clip)
    track = analyze_motion(
        clip,
        _field(tmp_path / "field.json"),
        MotionAnalysisConfig(stabilization_strength=strength),
    )
    assert track.input_sha256 == _digest(clip)
    assert track.source_size == (W, H)
    assert [f.pts for f in track.frames] == pts
    budget = {"light": 30.0, "standard": 60.0, "heavy": 80.0, "extreme": 100.0}[
        strength
    ]
    shifts = np.asarray(
        [[f.sampling_affine[0][2], f.sampling_affine[1][2]] for f in track.frames]
    )
    assert np.abs(shifts).max() <= budget * W / 7680 + 1e-9
    assert np.abs(shifts).max() > 0, "a shaken clip gets corrections"
    # Round-trips through the file the render step reads.
    saved = tmp_path / "motion.json"
    saved.write_text(track.model_dump_json(), encoding="utf-8")
    assert RenderMotion.load(str(saved), str(clip)) == track


def test_a_steady_clip_needs_no_correction(tmp_path):
    clip = tmp_path / "in.mp4"
    _clip(clip, shake=[(0, 0)] * FRAMES)
    track = analyze_motion(
        clip, _field(tmp_path / "field.json"), MotionAnalysisConfig()
    )
    for frame in track.frames:
        (a, b, dx), (c, d, dy) = frame.sampling_affine
        assert (a, b, c, d) == pytest.approx((1, 0, 0, 1), abs=1e-4)
        assert (dx, dy) == pytest.approx((0, 0), abs=0.05)


def test_analysis_requires_a_field_outline(tmp_path):
    clip = tmp_path / "in.mp4"
    _clip(clip)
    empty = tmp_path / "field.json"
    empty.write_text(json.dumps({"polygon": [[0, 0], [1, 1]]}), encoding="utf-8")
    with pytest.raises(ValueError, match="field outline"):
        analyze_motion(clip, empty, MotionAnalysisConfig())


def _track(**over) -> dict:
    track = {
        "format": "render_motion/1",
        "input_sha256": "0" * 64,
        "source_size": [W, H],
        "time_base": [1, 20],
        "safe_inset": [0, 0],
        "frames": [
            {"pts": 0, "sampling_affine": [[1, 0, 0], [0, 1, 0]]},
            {"pts": 1, "sampling_affine": [[1, 0, 2], [0, 1, -1]]},
        ],
    }
    track.update(over)
    return track


@pytest.mark.parametrize(
    "over",
    [
        {"frames": []},
        {"time_base": [0, 20]},
        {"safe_inset": [W, 0]},
        {"frames": [{"pts": 0, "sampling_affine": [[0, 0, 0], [0, 0, 0]]}]},
        {"frames": [{"pts": 0, "sampling_affine": [[-1, 0, 0], [0, 1, 0]]}]},
    ],
)
def test_an_unusable_track_is_refused(over):
    with pytest.raises(ValueError, match="render motion"):
        RenderMotion.model_validate(_track(**over))


def test_a_track_for_other_source_bytes_is_refused(tmp_path):
    source = tmp_path / "in.mp4"
    source.write_bytes(b"source")
    saved = tmp_path / "motion.json"
    saved.write_text(json.dumps(_track()), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        RenderMotion.load(str(saved), str(source))
    saved.write_text(json.dumps(_track(input_sha256=_digest(source))), encoding="utf-8")
    assert RenderMotion.load(str(saved), str(source)).frames[1].pts == 1


def test_each_frame_must_match_the_measured_clock():
    track = RenderMotion.model_validate(_track())
    tb = Fraction(1, 20)
    assert track.sampling_for(1, 1, tb)[0][2] == 2
    with pytest.raises(ValueError, match="clock mismatch"):
        track.sampling_for(1, 2, tb)
    with pytest.raises(ValueError, match="clock mismatch"):
        track.sampling_for(1, 1, Fraction(1, 25))
    with pytest.raises(ValueError, match="extra decoded frames"):
        track.sampling_for(2, 2, tb)


def test_source_coordinates_apply_inset_then_affine():
    x, y = source_coordinates(
        np.asarray([110.0]), np.asarray([57.0]), (10, 7), ((1, 0, 3), (0, 1, -2))
    )
    assert (x[0], y[0]) == (103.0, 48.0)


# ---------------------------------------------------------------------------
# The renderer
# ---------------------------------------------------------------------------


def _path(tmp_path: Path) -> Path:
    path = tmp_path / "camera_path.json"
    path.write_text(
        json.dumps({"g_start": 0, "frames": [[W / 2, H / 2, 60.0]] * FRAMES}),
        encoding="utf-8",
    )
    return path


def _cfg() -> RenderStepConfig:
    return RenderStepConfig(render_output_width=320, render_output_height=180)


def _decoded(path: Path) -> tuple[list[int], list[np.ndarray]]:
    with av.open(str(path)) as media:
        frames = list(media.decode(media.streams.video[0]))
        return [f.pts for f in frames], [f.to_ndarray(format="rgb24") for f in frames]


def _write_track(tmp_path: Path, clip: Path, pts: list[int], shift: float) -> Path:
    with av.open(str(clip)) as media:
        tb = media.streams.video[0].time_base
    track = _track(
        input_sha256=_digest(clip),
        time_base=[tb.numerator, tb.denominator],
        frames=[{"pts": p, "sampling_affine": [[1, 0, shift], [0, 1, 0]]} for p in pts],
    )
    saved = tmp_path / f"motion-{shift}.json"
    saved.write_text(json.dumps(track), encoding="utf-8")
    return saved


def test_render_applies_the_track_on_the_source_clock(tmp_path):
    clip = tmp_path / "in.mp4"
    pts = _clip(clip)
    cam = _path(tmp_path)
    outputs = {}
    for shift in (0.0, 12.0):
        motion = RenderMotion.load(
            str(_write_track(tmp_path, clip, pts, shift)), str(clip)
        )
        out = tmp_path / f"out-{shift}.mp4"
        _render_video(str(clip), str(out), str(cam), None, _cfg(), motion)
        out_pts, images = _decoded(out)
        assert out_pts == pts, "every source frame keeps its presentation time"
        outputs[shift] = images
    diff = np.abs(outputs[0.0][3].astype(int) - outputs[12.0][3].astype(int)).mean()
    assert diff > 5, "the correction moves the sampled view"


def test_a_mismatched_track_keeps_the_previous_output(tmp_path):
    clip = tmp_path / "in.mp4"
    pts = _clip(clip)
    bad = _write_track(tmp_path, clip, [*pts[:-1], pts[-1] + 1], 0.0)
    out = tmp_path / "processed.mp4"
    out.write_bytes(b"previous playable render")
    step = RenderStep(_cfg())
    with pytest.raises(ValueError, match="clock mismatch"):
        step._render_with_motion(clip, out, str(_path(tmp_path)), None, str(bad))
    assert out.read_bytes() == b"previous playable render"
    assert [
        p.name for p in tmp_path.iterdir() if p.name.startswith("render-motion-")
    ] == []


def _jitter(path: Path) -> float:
    """Mean frame-to-frame motion of the rendered view, in output pixels."""
    import cv2

    _, images = _decoded(path)
    gray = [np.float32(cv2.cvtColor(i, cv2.COLOR_RGB2GRAY)) for i in images]
    return float(
        np.mean(
            [
                np.hypot(*cv2.phaseCorrelate(a, b)[0])
                for a, b in zip(gray[:-1], gray[1:], strict=True)
            ]
        )
    )


def test_the_analyzed_track_reduces_shake_in_the_render(tmp_path):
    clip = tmp_path / "in.mp4"
    _clip(clip)
    track = analyze_motion(
        clip,
        _field(tmp_path / "field.json"),
        MotionAnalysisConfig(stabilization_strength="heavy"),
    )
    saved = tmp_path / "render-motion.json"
    saved.write_text(track.model_dump_json(), encoding="utf-8")
    cam = str(_path(tmp_path))
    shaky, steady = tmp_path / "shaky.mp4", tmp_path / "steady.mp4"
    _render_video(str(clip), str(shaky), cam, None, _cfg(), None)
    _render_video(
        str(clip),
        str(steady),
        cam,
        None,
        _cfg(),
        RenderMotion.load(str(saved), str(clip)),
    )
    # Measured about 9.2 px without the track and 2.2 px with it.
    assert _jitter(steady) < 0.5 * _jitter(shaky)
