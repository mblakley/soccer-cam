"""Requested stabilization: the source-clock motion track and the renderer that
applies it.

The motion track is bound to the exact source bytes and to every decoded
frame's presentation timestamp; the renderer refuses a track that does not
match, and keeps the previous output when it does. Synthetic clips only.
"""

import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import av
import numpy as np
import pytest

from tests import intel_stand_in
from training.cli import clip_render_motion
from video_grouper.pipeline.steps.motion_analysis import (
    MotionAnalysisConfig,
    MotionEstimator,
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


def test_overlapping_clip_ranges_reuse_the_complete_native_motion_track(
    tmp_path, monkeypatch
):
    source = tmp_path / "native.mp4"
    pts = _clip(source)
    field = _field(tmp_path / "field.json")
    game = tmp_path / "game.json"
    game.write_text(
        json.dumps(
            {
                "field_polygon": json.loads(field.read_bytes())["polygon"],
                "segments": [
                    {
                        "seg": "native",
                        "global_offset": 0,
                        "frames": FRAMES,
                        "w": W,
                        "h": H,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    staged = tmp_path / "staged-media.json"
    staged.write_text(json.dumps([{"name": source.name, "sha256": _digest(source)}]))
    cache = tmp_path / "motion-cache"
    calls = []

    def record_analysis(*args):
        track = analyze_motion(*args)
        calls.append(track)
        return track

    monkeypatch.setattr(clip_render_motion, "analyze_motion", record_analysis)

    def prepare(name, start, end):
        return clip_render_motion.prepare_motion(
            game,
            tmp_path,
            start,
            end,
            tmp_path / f"{name}.json",
            MotionAnalysisConfig(request_key=name),
            staged,
            cache,
        )

    first = prepare("first", 1, 7)
    second = prepare("second", 5, FRAMES)
    assert len(calls) == 1
    assert [row.pts for row in calls[0].frames] == pts
    assert first.segments[0].motion.frames == calls[0].frames[1:7]
    assert second.segments[0].motion.frames == calls[0].frames[5:]

    (cached,) = cache.glob("*.json")
    cached.write_text("{interrupted", encoding="utf-8")
    assert prepare("retry", 5, FRAMES) == second
    assert len(calls) == 2

    with source.open("ab") as file:
        file.write(b"unexpected source change")
    with pytest.raises(ValueError, match="staging SHA-256 mismatch"):
        prepare("changed-source", 5, FRAMES)
    assert len(calls) == 2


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


def test_parallel_analysis_matches_serial_track(tmp_path):
    clip = tmp_path / "in.mp4"
    _clip(clip)
    field = _field(tmp_path / "field.json")
    request = MotionAnalysisConfig()
    serial = analyze_motion(clip, field, request, workers=1)
    parallel = analyze_motion(clip, field, request)
    assert parallel.model_dump_json() == serial.model_dump_json()


@pytest.mark.parametrize(
    "chip",
    [{}, {"fail_at": 7}, {"fail_open": True}, {"change": 1}],
    ids=["works", "fails-partway", "no-chip", "other-pixels"],
)
def test_intel_decoding_gives_the_cpu_track(tmp_path, monkeypatch, caplog, chip):
    clip = tmp_path / "in.mp4"
    pts = _clip(clip)
    field = _field(tmp_path / "field.json")
    request = MotionAnalysisConfig()
    want = analyze_motion(clip, field, request, hardware_decode=False)
    given = intel_stand_in.install(monkeypatch, **chip)
    assert analyze_motion(clip, field, request) == want
    # The first picture is decoded once more, to compare it with the CPU's.
    passes = {"works": pts[:1] + pts, "fails-partway": pts[:1] + pts[:7]}
    name = "works" if not chip else "fails-partway" if "fail_at" in chip else ""
    assert given == passes.get(name, [] if "fail_open" in chip else pts[:1])
    assert ("starting again on the CPU" in caplog.text) == ("fail_at" in chip)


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


@pytest.mark.parametrize("strength", ["light", "standard"])
@pytest.mark.parametrize("size", [(7680, 2160), (4096, 1800), (1920, 1080)])
def test_a_picture_matched_with_itself_has_not_moved(tmp_path, size, strength):
    outline = json.loads(_field(tmp_path / "field.json").read_bytes())["polygon"]
    polygon = np.asarray(outline, np.float32) * (size[0] / W, size[1] / H)
    config = MotionAnalysisConfig(stabilization_strength=strength)
    motion = MotionEstimator(polygon, config, "still")
    motion._set_geometry(*size, Fraction(1, 20))
    rng = np.random.default_rng(7)
    still = [
        rng.integers(0, 255, (round(h * motion.scale), round(w * motion.scale))).astype(
            np.float32
        )
        for _, _, h, w in motion.regions
    ]
    motion.previous = still
    assert motion._delta(still) == pytest.approx((0, 0, 0, 0), abs=1e-3)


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


def test_source_coordinates_of_whole_maps_match_single_points():
    y, x = np.mgrid[0:90, 0:160].astype(np.float32)
    affine = ((1.002, -0.003, 4.25), (0.003, 1.002, -7.5))
    got = source_coordinates(x * 40, y * 20, (12, 8), affine)
    want = source_coordinates(159.0 * 40, 89.0 * 20, (12, 8), affine)
    assert [m.dtype for m in got] == [np.float32] * 2
    assert np.allclose([m[-1, -1] for m in got], want, atol=2e-3)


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


@pytest.mark.asyncio
@pytest.mark.parametrize("threads", [0, 2])
async def test_shared_detection_decode_preserves_source_motion(
    tmp_path, monkeypatch, threads
):
    from tests.test_detector_seam import TemporalSession
    from video_grouper.pipeline.base import StepContext
    from video_grouper.pipeline.manifest import PipelineManifest
    from video_grouper.pipeline.steps import ball_detect, motion_analysis

    clip = tmp_path / "in.mp4"
    pts = _clip(clip)
    field = _field(tmp_path / "field.json")
    polygon = np.asarray(json.loads(field.read_text())["polygon"], dtype=float)
    request = MotionAnalysisConfig(
        stabilization_strength="standard", request_key="test"
    )
    expected = analyze_motion(clip, field, request, workers=1)
    assert any(frame.sampling_affine[0][2] for frame in expected.frames)

    async def open_model(self, ctx, opts=None):
        return TemporalSession(), {"source": "path", "sha256": "local-test-detector"}

    monkeypatch.setattr(ball_detect.BallDetectStep, "_open_model", open_model)
    baseline_cfg = ball_detect.BallDetectStepConfig(
        device="cpu",
        model_path="unused-test-model",
        decode_threads=threads,
        detect_frame_interval=4,
        detect_target_width=480,
    )
    baseline = tmp_path / "baseline.json"
    ball_detect._run_detection_with_session(
        str(clip),
        str(baseline),
        TemporalSession(),
        polygon,
        baseline_cfg,
        {"source": "path", "sha256": "local-test-detector"},
        use_gpu=False,
    )
    ctx = StepContext(tmp_path, None, tmp_path)
    manifest = PipelineManifest.load_or_init(tmp_path, str(clip), "out.mp4")
    manifest.put("field_polygon_path", str(field))
    shared_cfg = baseline_cfg.model_copy(
        update={"shared_motion_strength": "standard", "reprocess_key": "test"}
    )
    assert await ball_detect.BallDetectStep(shared_cfg).run(manifest, ctx)
    shared_path = Path(manifest.get(motion_analysis.SHARED_MOTION_KEY))
    shared = motion_analysis.SharedMotion.model_validate_json(shared_path.read_bytes())
    assert [frame.pts for frame in shared.motion.frames] == pts
    assert shared.motion == expected
    actual = json.loads((tmp_path / "detections.json").read_text())
    original = json.loads(baseline.read_text())
    assert actual["frames"] == original["frames"]
    assert actual["input_binding"] == original["input_binding"]

    def fail_on_second_decode(*args):
        pytest.fail("request redecoded frames despite a matching shared motion track")

    monkeypatch.setattr(motion_analysis, "analyze_motion", fail_on_second_decode)
    assert await motion_analysis.MotionAnalysisStep(request).run(manifest, ctx)
    saved = RenderMotion.load(manifest.get("render_motion_path"), str(clip))
    assert saved == expected


@pytest.mark.asyncio
async def test_interrupted_box_query_preserves_detection_evidence_and_shared_motion(
    tmp_path, monkeypatch
):
    from tests.test_detr_detector import ContentSession
    from video_grouper.inference import (
        ball_detector,
        box_query_checkpoint,
        detr_detector,
    )
    from video_grouper.inference.near_detector import NearCanvas
    from video_grouper.pipeline.base import StepContext
    from video_grouper.pipeline.manifest import PipelineManifest
    from video_grouper.pipeline.steps import ball_detect, motion_analysis

    monkeypatch.setattr(box_query_checkpoint, "BLOCK_SAMPLES", 2)
    monkeypatch.setattr(ball_detector.ort, "__version__", "fixture", raising=False)
    clip = tmp_path / "native.mp4"
    pts = _clip(clip)
    field = _field(tmp_path / "field.json")
    polygon = np.asarray(json.loads(field.read_text())["polygon"], dtype=float)
    people_model = tmp_path / "person.onnx"
    near_model = tmp_path / "near.onnx"
    people_model.write_bytes(b"person fixture")
    near_model.write_bytes(b"near fixture")

    class Session(ContentSession):
        def get_provider_options(self):
            return {}

    class People:
        def __init__(self, *_):
            pass

        def detect(self, image):
            return [[60.0, 180.0, 86.0, 215.0 + float(image[180, 68, 0]) / 30]]

    class Near:
        checkpoint_sha256 = "a" * 64

        def __init__(self, _, size, outline, **__):
            self.canvas = NearCanvas.for_game(size, outline)

        def detect(self, image):
            return [[220.0 + float(image[260, 220, 0]) / 40, 260.0, 0.8]]

    monkeypatch.setattr(ball_detect, "open_model", lambda path, _: path)
    monkeypatch.setattr(ball_detect, "TiledPersonDetector", People)
    monkeypatch.setattr(ball_detect, "NearBallDetector", Near)
    cfg = ball_detect.BallDetectStepConfig(
        device="cpu",
        model_path="local-model.onnx",
        person_model_path=str(people_model),
        near_model_path=str(near_model),
        detect_frame_interval=2,
        detect_frame_phase=1,
        shared_motion_strength="standard",
        decode_threads=2,
    )
    model = {
        "source": "path",
        "sha256": "b" * 64,
        "evidence_sha256": {
            "near": _digest(near_model),
            "person": _digest(people_model),
        },
    }

    async def open_model(self, ctx, opts=None):
        return session, model.copy()

    monkeypatch.setattr(ball_detect.BallDetectStep, "_open_model", open_model)
    ctx = StepContext(tmp_path, None, tmp_path)
    manifest = PipelineManifest.load_or_init(tmp_path, str(clip), "out.mp4")
    manifest.put("field_polygon_path", str(field))
    session = Session()
    assert await ball_detect.BallDetectStep(cfg).run(manifest, ctx)
    baseline_calls = len(session.digests)
    path = tmp_path / "detections.json"
    baseline = json.loads(path.read_bytes())
    shared_path = Path(manifest.get(motion_analysis.SHARED_MOTION_KEY))
    baseline_motion = shared_path.read_bytes()
    path.unlink()
    shared_path.unlink()

    resumed_cfg = cfg.model_copy(update={"resume_box_query": True})
    session = Session()
    tiles = len(
        detr_detector.tile_origins(detr_detector.field_band_rect(polygon, W, H))
    )
    session.fail_at = tiles * 3
    with pytest.raises(RuntimeError, match="inference failed"):
        await ball_detect.BallDetectStep(resumed_cfg).run(manifest, ctx)
    assert not path.exists()
    assert not shared_path.exists()
    assert len(list(tmp_path.glob(".box-query-checkpoints/*/*.json"))) == 1

    session = Session()
    assert await ball_detect.BallDetectStep(resumed_cfg).run(manifest, ctx)
    assert len(session.digests) == baseline_calls - tiles
    actual = json.loads(path.read_bytes())
    baseline["model"].pop("execution")
    telemetry = actual["model"].pop("execution")
    assert telemetry["box_query_replayed_samples"] == 1
    assert telemetry["box_query_inferred_samples"] == 5
    assert actual == baseline
    assert shared_path.read_bytes() == baseline_motion
    shared = motion_analysis.SharedMotion.model_validate_json(shared_path.read_bytes())
    assert [frame.pts for frame in shared.motion.frames] == pts

    session = Session()
    new_request = resumed_cfg.model_copy(update={"reprocess_key": "fresh-request"})
    assert await ball_detect.BallDetectStep(new_request).run(manifest, ctx)
    assert len(session.digests) == baseline_calls
    assert (
        json.loads(path.read_bytes())["model"]["execution"][
            "box_query_replayed_samples"
        ]
        == 0
    )

    class ChangingProvider(Session):
        runtime_checks = 0

        def get_provider_options(self):
            self.runtime_checks += 1
            return {"changed": True} if self.runtime_checks >= 4 else {}

    changed = ChangingProvider()
    restarted = Session()
    sessions = iter([changed, restarted])

    async def open_retry_model(self, ctx, opts=None):
        return next(sessions), model.copy()

    monkeypatch.setattr(ball_detect.BallDetectStep, "_open_model", open_retry_model)
    assert await ball_detect.BallDetectStep(resumed_cfg).run(manifest, ctx)
    assert len(changed.digests) == tiles
    assert len(restarted.digests) == baseline_calls
    restarted_artifact = json.loads(path.read_bytes())
    assert "box_query_replayed_samples" not in restarted_artifact["model"].pop(
        "execution"
    )
    assert restarted_artifact == baseline
    assert shared_path.read_bytes() == baseline_motion


@pytest.mark.asyncio
async def test_motion_step_analyzes_when_the_detector_reuses_candidates(
    tmp_path, monkeypatch
):
    from tests.test_detector_seam import TemporalSession
    from video_grouper.pipeline.base import StepContext
    from video_grouper.pipeline.manifest import PipelineManifest
    from video_grouper.pipeline.steps import ball_detect, motion_analysis

    clip = tmp_path / "in.mp4"
    _clip(clip)
    field = _field(tmp_path / "field.json")
    polygon = np.asarray(json.loads(field.read_text())["polygon"], dtype=float)
    model = {"source": "path", "sha256": "local-test-detector"}
    cfg = ball_detect.BallDetectStepConfig(device="cpu", model_path="unused-test-model")
    ball_detect._run_detection_with_session(
        str(clip),
        str(tmp_path / "detections.json"),
        TemporalSession(),
        polygon,
        cfg,
        model,
        use_gpu=False,
    )

    async def open_model(self, ctx, opts=None):
        return TemporalSession(), model

    def fail_on_detection(*args, **kwargs):
        pytest.fail("a valid raw detector cache was ignored")

    monkeypatch.setattr(ball_detect.BallDetectStep, "_open_model", open_model)
    monkeypatch.setattr(ball_detect, "_run_detection_with_session", fail_on_detection)
    ctx = StepContext(tmp_path, None, tmp_path)
    manifest = PipelineManifest.load_or_init(tmp_path, str(clip), "out.mp4")
    manifest.put("field_polygon_path", str(field))
    reprocess_cfg = cfg.model_copy(
        update={
            "shared_motion_strength": "standard",
            "reuse_raw_detections": True,
            "reprocess_key": "test",
        }
    )
    assert await ball_detect.BallDetectStep(reprocess_cfg).run(manifest, ctx)
    assert manifest.get(motion_analysis.SHARED_MOTION_KEY) is None
    request = MotionAnalysisConfig(request_key="test")
    assert await motion_analysis.MotionAnalysisStep(request).run(manifest, ctx)
    assert RenderMotion.load(
        manifest.get("render_motion_path"), str(clip)
    ) == analyze_motion(clip, field, request)
