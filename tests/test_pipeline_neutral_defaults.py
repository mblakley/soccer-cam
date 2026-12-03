"""A recording with no findable field still becomes a dewarped video.

Observed 2026-12-03 (installed build 1309) on indoor test footage: field_detect
cleared only 1/10 keypoints and raised, so the pipeline failed at its first
step and no video was made. The rule: a step that cannot do its job emits the
neutral element and a warning, and the pipeline goes on. Here: the full-frame
polygon ("the field is everywhere"), no ball candidates (a valid empty result),
a trajectory with no ball, a neutral camera path, and the rendered video.
Only real errors (an unreadable video, a model that cannot load) fail a step.
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel

import video_grouper.pipeline.register_steps  # noqa: F401
from video_grouper.pipeline import create_step, register_step
from video_grouper.pipeline.base import PipelineStep, StepContext, StepSpec
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.runner import PipelineRunner
from video_grouper.pipeline.steps.ball_select import (
    NO_GEOMETRY_WARNING,
    BallSelectStepConfig,
    _read_candidates,
    _run_selection,
)
from video_grouper.pipeline.steps.field_detect import (
    FIELD_NOT_FOUND_WARNING,
    full_frame_polygon,
)

W, H, N_FRAMES = 320, 96, 12


# These tests encode and decode real (tiny) videos: no global av/os mocks.
@pytest.fixture(autouse=True)
def mock_ffmpeg():
    yield None


@pytest.fixture(autouse=True)
def mock_file_system():
    yield None


def _ctx(tmp_path):
    return StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)


def _write_video(path: Path, n: int = N_FRAMES) -> None:
    import av

    with av.open(str(path), mode="w") as out:
        stream = out.add_stream("h264", rate=Fraction(10, 1))
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        for i in range(n):
            img = np.full((H, W, 3), 40 + 10 * i, np.uint8)
            img[:, : W // 2, 0] = 200  # left half differs from the right
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def _no_field(monkeypatch):
    """field_detect's model loads, but finds no field (e.g. an office)."""
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect.create_field_session",
        lambda *a: object(),
    )
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect._detect_field_polygon",
        lambda *a: None,
    )


def _no_model_needed(monkeypatch):
    async def refuse(self, ctx):  # pragma: no cover - must not be called
        raise AssertionError("ball_detect opened a model with no field to search")

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.ball_detect.BallDetectStep._open_model", refuse
    )


# --- field_detect --------------------------------------------------------------


def test_full_frame_polygon_is_the_frame_border_in_keypoint_order():
    poly = full_frame_polygon(400, 100)
    assert len(poly) == 10
    assert poly[0] == [0.0, 100.0] and poly[4] == [400.0, 100.0]  # near, L->R
    assert poly[5] == [400.0, 0.0] and poly[9] == [0.0, 0.0]  # far, R->L


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [None, ([[0, 0]] * 9, 0.9)])
async def test_field_detect_with_no_field_writes_the_full_frame(
    tmp_path, monkeypatch, result
):
    video = tmp_path / "game.mp4"
    _write_video(video)
    _no_field(monkeypatch)
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect._detect_field_polygon",
        lambda *a: result,
    )
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(video), str(tmp_path / "out.mp4")
    )

    ok = await create_step("field_detect", {"model_path": "f.onnx"}).run(
        manifest, _ctx(tmp_path)
    )

    assert ok is True
    payload = json.loads((tmp_path / "field_polygon.json").read_text("utf-8"))
    assert payload["found"] is False
    assert payload["source"] == "full_frame"
    assert payload["polygon"] == full_frame_polygon(W, H)
    assert manifest.get("field_polygon_path") == str(tmp_path / "field_polygon.json")
    assert manifest.take_warnings() == [FIELD_NOT_FOUND_WARNING]


@pytest.mark.asyncio
async def test_field_detect_still_fails_when_its_model_cannot_load(
    tmp_path, monkeypatch
):
    def broken(*a):
        raise FileNotFoundError("f.onnx")

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect.create_field_session", broken
    )
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(tmp_path / "game.mp4"), str(tmp_path / "out.mp4")
    )
    with pytest.raises(FileNotFoundError):
        await create_step("field_detect", {"model_path": "f.onnx"}).run(
            manifest, _ctx(tmp_path)
        )


def test_field_detect_fails_on_a_video_it_cannot_decode(tmp_path):
    from video_grouper.pipeline.steps.field_detect import _detect_field_polygon

    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(Exception):  # noqa: B017 -- av's own error type
        _detect_field_polygon(str(bad), object(), 0.5, 6, 3)


# --- ball_detect ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_ball_detect_with_no_field_writes_an_empty_result(tmp_path, monkeypatch):
    video = tmp_path / "game.mp4"
    _write_video(video)
    (tmp_path / "field_polygon.json").write_text(
        json.dumps({"polygon": full_frame_polygon(W, H), "found": False}), "utf-8"
    )
    _no_model_needed(monkeypatch)
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(video), str(tmp_path / "out.mp4")
    )
    manifest.put("field_polygon_path", str(tmp_path / "field_polygon.json"))

    ok = await create_step("ball_detect", {"model_path": "b.onnx"}).run(
        manifest, _ctx(tmp_path)
    )

    assert ok is True
    art = json.loads((tmp_path / "detections.json").read_text("utf-8"))
    assert art["schema"] == "candidates/2"
    assert art["frames"] == {}
    assert (art["src_w"], art["src_h"]) == (W, H)
    assert art["n_frames"] == N_FRAMES
    assert manifest.take_warnings() == ["no field found, so no ball detection ran"]


@pytest.mark.asyncio
async def test_ball_detect_without_any_polygon_is_a_configuration_error(tmp_path):
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(tmp_path / "game.mp4"), str(tmp_path / "out.mp4")
    )
    with pytest.raises(RuntimeError, match="Run field_detect first"):
        await create_step("ball_detect", {"model_path": "b.onnx"}).run(
            manifest, _ctx(tmp_path)
        )


# --- ball_select ---------------------------------------------------------------


def _polygon_file(tmp_path, found=True, polygon=None):
    path = tmp_path / "field_polygon.json"
    path.write_text(
        json.dumps({"polygon": polygon or full_frame_polygon(W, H), "found": found}),
        "utf-8",
    )
    return str(path)


def _candidates(tmp_path, frames):
    path = tmp_path / "detections.json"
    path.write_text(
        json.dumps(
            {
                "schema": "candidates/2",
                "stride": 1,
                "src_w": W,
                "src_h": H,
                "fps": 10.0,
                "n_frames": N_FRAMES,
                "frames": frames,
            }
        ),
        "utf-8",
    )
    return _read_candidates(str(path))


def test_select_with_no_candidates_is_a_full_length_empty_trajectory(tmp_path):
    out = tmp_path / "trajectory.json"
    n = _run_selection(
        _candidates(tmp_path, {}),
        _polygon_file(tmp_path),
        str(out),
        BallSelectStepConfig(select_model_path="never-loaded.npz"),
    )
    assert n == 0
    assert json.loads(out.read_text("utf-8")) == [None] * N_FRAMES


def test_select_with_no_field_found_selects_nothing(tmp_path):
    out = tmp_path / "trajectory.json"
    n = _run_selection(
        _candidates(tmp_path, {"0": [[10.0, 10.0, 0.9, 4.0]]}),
        _polygon_file(tmp_path, found=False),
        str(out),
        BallSelectStepConfig(),
    )
    assert n == 0
    assert json.loads(out.read_text("utf-8")) == [None] * N_FRAMES


def test_select_falls_back_to_the_heuristic_without_field_geometry(tmp_path):
    out = tmp_path / "trajectory.json"
    warnings: list[str] = []
    square = [[0, 0], [10, 0], [10, 10], [0, 10]]  # no metric geometry
    n = _run_selection(
        _candidates(tmp_path, {"0": [[5.0, 5.0, 0.9, 4.0]]}),
        _polygon_file(tmp_path, polygon=square),
        str(out),
        BallSelectStepConfig(select_model_path="never-loaded.npz"),
        warnings=warnings,
    )
    assert warnings == [NO_GEOMETRY_WARNING]
    assert n >= 1
    assert json.loads(out.read_text("utf-8"))[0] == [5.0, 5.0]


# --- plan_camera / render -------------------------------------------------------


def test_a_trajectory_with_no_ball_plans_a_steady_centred_camera(tmp_path):
    from video_grouper.pipeline.steps.plan_camera import PlanCameraStepConfig, _plan

    traj = tmp_path / "trajectory.json"
    traj.write_text(json.dumps([None] * N_FRAMES), "utf-8")
    out = tmp_path / "camera_path.json"
    n = _plan(
        str(traj),
        _polygon_file(tmp_path, found=False),
        str(out),
        W,
        H,
        10.0,
        PlanCameraStepConfig(),
    )
    assert n == N_FRAMES
    frames = json.loads(out.read_text("utf-8"))["frames"]
    assert {(round(c[0]), round(c[1])) for c in frames} == {(W // 2, H // 2)}


def test_render_reads_a_not_found_field_as_no_polygon(tmp_path):
    from video_grouper.pipeline.steps.render import _load_field

    assert _load_field(_polygon_file(tmp_path, found=False)) is None
    assert _load_field(_polygon_file(tmp_path, found=True)) is not None


# --- the whole pipeline -----------------------------------------------------------


@pytest.mark.asyncio
async def test_no_field_still_renders_the_dewarped_video(tmp_path, monkeypatch):
    """The 2026-12-03 rehearsal, end to end on a synthetic clip."""
    video = tmp_path / "combined.mp4"
    _write_video(video)
    _no_field(monkeypatch)
    _no_model_needed(monkeypatch)
    out = tmp_path / "tracked.mp4"
    specs = [
        StepSpec("field_detect", "field_detect", {"model_path": "f.onnx"}),
        StepSpec("ball_detect", "ball_detect", {"model_path": "b.onnx"}),
        StepSpec("ball_select", "ball_select", {}),
        StepSpec("plan_camera", "plan_camera", {}),
        StepSpec(
            "render",
            "render",
            {"render_output_width": 160, "render_output_height": 90},
        ),
    ]

    result = await PipelineRunner(specs).run(str(video), str(out), _ctx(tmp_path))

    assert result.ok, result
    assert out.stat().st_size > 0
    import av

    with av.open(str(out)) as rendered:
        stream = rendered.streams.video[0]
        assert (stream.width, stream.height) == (160, 90)
        # Every frame: render decodes the end-of-stream flush, which holds the
        # last frames (all of them, for a very short clip).
        assert sum(1 for _ in rendered.decode(stream)) == N_FRAMES

    steps = {
        r["step_id"]: r
        for r in json.loads((tmp_path / "pipeline_state.json").read_text("utf-8"))[
            "steps"
        ]
    }
    assert all(r["status"] == "complete" for r in steps.values())
    assert steps["field_detect"]["warning"] == FIELD_NOT_FOUND_WARNING
    assert "no ball detection ran" in steps["ball_detect"]["warning"]
    assert steps["render"].get("warning") is None


# --- the warning: recorded, reported, shown --------------------------------------


class _WarnsCfg(BaseModel):
    warn: bool = True


class _Warns(PipelineStep):
    name = "t_warns"
    config_model = _WarnsCfg
    produces = ("output_path",)
    runtime = "service"

    async def run(self, manifest, ctx):
        if self.config.warn:
            manifest.warn("used a neutral result")
        Path(manifest.get("output_path")).write_text("out")
        return True


register_step("t_warns", _Warns, _WarnsCfg)


@pytest.mark.asyncio
async def test_a_step_warning_is_recorded_reported_and_cleared_on_rerun(tmp_path):
    from video_grouper.integrations.recordings.fake import FakeRecordingSink

    sink = FakeRecordingSink()
    out = tmp_path / "out.mp4"
    src = tmp_path / "in.mp4"
    src.write_text("in")

    result = await PipelineRunner(
        [StepSpec("w", "t_warns", {"warn": True})], recordings=sink
    ).run(str(src), str(out), _ctx(tmp_path))
    assert result.ok
    state = json.loads((tmp_path / "pipeline_state.json").read_text("utf-8"))
    assert state["steps"][0]["warning"] == "used a neutral result"
    done = [r for _, r in sink.steps if r.status == "complete"]
    assert done[-1].artifacts == {"warning": "used a neutral result"}

    # A re-run that no longer needs the fallback clears the warning.
    result = await PipelineRunner([StepSpec("w", "t_warns", {"warn": False})]).run(
        str(src), str(out), _ctx(tmp_path)
    )
    assert result.ok
    state = json.loads((tmp_path / "pipeline_state.json").read_text("utf-8"))
    assert state["steps"][0].get("warning") is None


def test_dashboard_shows_a_completed_steps_warning():
    from video_grouper.web.auth_server import _render_pipeline_steps

    html_out = _render_pipeline_steps(
        [
            {
                "step_id": "field_detect",
                "status": "complete",
                "error": None,
                "warning": FIELD_NOT_FOUND_WARNING,
            },
            {"step_id": "render", "status": "complete", "error": None},
        ]
    )
    assert "field_detect: field not found; used the full frame" in html_out


@pytest.mark.asyncio
async def test_a_geometry_model_without_field_geometry_finds_nothing(
    tmp_path, monkeypatch
):
    """A 4-channel (gray3geo) detector needs metric field geometry; a found
    outline that cannot give it yields an empty result, not a failed step."""
    from types import SimpleNamespace

    from video_grouper.pipeline.steps.ball_detect import NO_GEOMETRY_WARNING

    video = tmp_path / "game.mp4"
    _write_video(video)
    crooked = [[float(i * 7 % 50), float(i * 13 % 40)] for i in range(10)]
    (tmp_path / "field_polygon.json").write_text(
        json.dumps({"polygon": crooked, "found": True}), "utf-8"
    )
    session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(shape=[1, 4, None, None])]
    )

    async def open_model(self, ctx):
        return session, {"source": "path", "path": "b.onnx"}

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.ball_detect.BallDetectStep._open_model",
        open_model,
    )
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(video), str(tmp_path / "out.mp4")
    )
    manifest.put("field_polygon_path", str(tmp_path / "field_polygon.json"))

    ok = await create_step("ball_detect", {"model_path": "b.onnx"}).run(
        manifest, _ctx(tmp_path)
    )

    assert ok is True
    art = json.loads((tmp_path / "detections.json").read_text("utf-8"))
    assert art["frames"] == {} and art["model"]["path"] == "b.onnx"
    assert manifest.take_warnings() == [NO_GEOMETRY_WARNING]


@pytest.mark.asyncio
async def test_phase_detect_with_no_field_records_no_phases(tmp_path, monkeypatch):
    def must_not_run(*a, **k):  # pragma: no cover
        raise AssertionError("phase detection ran with no field")

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.phase_detect.detect_phases", must_not_run
    )
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(tmp_path / "game.mp4"), str(tmp_path / "out.mp4")
    )
    manifest.put("field_polygon_path", _polygon_file(tmp_path, found=False))

    ok = await create_step("phase_detect", {}).run(manifest, _ctx(tmp_path))

    assert ok is True
    payload = json.loads((tmp_path / "phases.json").read_text("utf-8"))
    assert payload["ok"] is False and payload["reasons"] == ["field_not_found"]
    assert manifest.take_warnings() == ["no field found; game phases not detected"]


def test_game_start_does_not_trust_a_not_found_field(tmp_path):
    from video_grouper.task_processors.phase_game_start import _load_field_polygon

    _polygon_file(tmp_path, found=False)
    assert _load_field_polygon(str(tmp_path), str(tmp_path / "combined.mp4")) is None
    _polygon_file(tmp_path, found=True)
    assert _load_field_polygon(str(tmp_path), str(tmp_path / "combined.mp4"))


@pytest.mark.asyncio
async def test_frames_without_candidates_need_no_selector(tmp_path, monkeypatch):
    """A found field where no ball was seen: frames exist, all empty. The
    selector (possibly a licensed model) is not needed to select nothing."""

    def must_not_resolve(*a, **k):  # pragma: no cover
        raise AssertionError("selector resolved with nothing to select")

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.ball_select.BallSelectStep._resolve_selector",
        must_not_resolve,
    )
    _candidates(tmp_path, {"0": [], "4": []})
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(tmp_path / "game.mp4"), str(tmp_path / "out.mp4")
    )
    manifest.put("detections_path", str(tmp_path / "detections.json"))
    manifest.put("field_polygon_path", _polygon_file(tmp_path, found=True))

    ok = await create_step("ball_select", {}).run(manifest, _ctx(tmp_path))

    assert ok is True
    traj = json.loads((tmp_path / "trajectory.json").read_text("utf-8"))
    assert traj == [None] * N_FRAMES
