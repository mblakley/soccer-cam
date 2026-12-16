"""Tests for the per-recording reprocess override mechanism.

Two surfaces are covered:

1. :func:`apply_overrides` — pure spec-list transformation. Patches the
   stabilize step's config and (optionally) swaps detect for
   transform_detections.
2. End-to-end runner integration — a reprocess_request.json present in
   the group dir patches the live specs, fingerprint changes drive
   re-runs, and the preseed mechanism makes the previous detect's
   detections_path available to the cheap-reprocess shortcut.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import BaseModel

import video_grouper.pipeline.register_steps  # noqa: F401
from video_grouper.pipeline import register_step
from video_grouper.pipeline.base import PipelineStep, StepSpec
from video_grouper.pipeline.presets import apply_optimized_homegrown, get_preset
from video_grouper.pipeline.reprocess import (
    ReprocessRequest,
    apply_overrides,
    read_reprocess_request,
)

# Module-scope stub steps for the runner integration test. The pipeline
# registry stores (module, class) STRING refs and looks them up via
# ``importlib``, so test-local nested classes can't be found that way.
_CAPTURED_STRENGTHS: list[str | None] = []


class _StabilizeStubConfig(BaseModel):
    stabilization_strength: str | None = None


class _StabilizeStub(PipelineStep):
    name = "_reproc_stab_stub"
    config_model = _StabilizeStubConfig
    consumes = ("input_path",)
    produces = ("motion_path",)
    runtime = "any"
    requires: tuple = ()
    resources: tuple = ()

    async def run(self, manifest, ctx):
        _CAPTURED_STRENGTHS.append(self.config.stabilization_strength)
        out = ctx.group_dir / "motion.json"
        out.write_text("{}")
        manifest.put("motion_path", str(out))
        return True


class _RenderStubConfig(BaseModel):
    pass


class _RenderStub(PipelineStep):
    name = "_reproc_render_stub"
    config_model = _RenderStubConfig
    consumes = ("input_path",)
    produces = ("output_path",)
    runtime = "any"
    requires: tuple = ()
    resources: tuple = ()

    async def run(self, manifest, ctx):
        out_path = manifest.data["output_path"]
        Path(out_path).write_text("rendered")
        manifest.put("output_path", out_path)
        return True


def _write_pipeline_state(group_dir: Path, *, running: bool) -> None:
    """Seed pipeline_state.json with a single step at running/complete."""
    payload = {
        "version": 1,
        "input_path": str(group_dir / "src.mp4"),
        "output_path": str(group_dir / "out.mp4"),
        "artifacts": {},
        "steps": [
            {
                "step_id": "stabilize",
                "type": "stabilize",
                "status": "running" if running else "complete",
            }
        ],
    }
    (group_dir / "pipeline_state.json").write_text(json.dumps(payload))


# ---------------------------------------------------------------------------
# read_reprocess_request
# ---------------------------------------------------------------------------


def test_read_returns_none_when_missing(tmp_path: Path):
    assert read_reprocess_request(tmp_path) is None


def test_read_parses_full_request(tmp_path: Path):
    (tmp_path / "reprocess_request.json").write_text(
        json.dumps(
            {
                "stabilization_strength": "extreme",
                "skip_detect": True,
                "requested_at": "2026-06-10T12:00:00Z",
                "requested_by": "tray",
            }
        )
    )
    req = read_reprocess_request(tmp_path)
    assert req is not None
    assert req.stabilization_strength == "extreme"
    assert req.skip_detect is True
    assert req.requested_by == "tray"


def test_read_returns_none_on_garbage(tmp_path: Path):
    (tmp_path / "reprocess_request.json").write_text("not json at all {{{ ")
    assert read_reprocess_request(tmp_path) is None


def test_read_returns_none_on_schema_violation(tmp_path: Path):
    (tmp_path / "reprocess_request.json").write_text(
        json.dumps({"skip_detect": "not a bool"})
    )
    assert read_reprocess_request(tmp_path) is None


# ---------------------------------------------------------------------------
# apply_overrides
# ---------------------------------------------------------------------------


def _base_specs() -> list[StepSpec]:
    """A standard broadcast_stabilized-like spec list. Mirrors the preset
    in ``presets.py``: stitch → stabilize → detect (writes raw coords) →
    transform_detections (lifts raw → stabilized) → track → render."""
    return [
        StepSpec("stitch_correct", "stitch_correct", {}),
        StepSpec("stabilize", "stabilize", {"stabilization_strength": "heavy"}),
        StepSpec("ball_detect", "ball_detect", {"detect_confidence": 0.45}),
        StepSpec("transform_detections", "transform_detections", {}),
        StepSpec("track", "track", {}),
        StepSpec("render", "render", {"render_mode": "broadcast"}),
    ]


def test_no_request_returns_inputs_unchanged():
    specs = _base_specs()
    req = ReprocessRequest()
    new_specs, preseed = apply_overrides(specs, req)
    # Same step ids in same order, same configs.
    assert [s.step_id for s in new_specs] == [s.step_id for s in specs]
    assert [s.type for s in new_specs] == [s.type for s in specs]
    assert preseed == []


def test_strength_patch_replaces_stabilization_strength_only():
    """The stabilize step's config gets the new strength; other fields
    + other steps are untouched."""
    specs = _base_specs()
    req = ReprocessRequest(stabilization_strength="extreme")
    new_specs, preseed = apply_overrides(specs, req)
    stab = next(s for s in new_specs if s.type == "stabilize")
    assert stab.config["stabilization_strength"] == "extreme"
    # Other steps untouched.
    detect = next(s for s in new_specs if s.type == "ball_detect")
    assert detect.config == {"detect_confidence": 0.45}
    assert preseed == []


def test_skip_detect_drops_detect_and_preseeds_its_output():
    """Cheap reprocess: detect spec is dropped; the existing
    transform_detections step downstream re-runs with the new motion.
    Preseed names the dropped detect step's id so its previously
    produced ``detections_path`` is replayed into the manifest before
    the loop, giving transform_detections its input."""
    specs = _base_specs()
    req = ReprocessRequest(skip_detect=True)
    new_specs, preseed = apply_overrides(specs, req)
    types = [s.type for s in new_specs]
    # detect is gone; transform_detections (already in the preset) stays.
    assert "ball_detect" not in types
    assert "transform_detections" in types
    # Step order preserved (minus detect).
    assert types == [
        "stitch_correct",
        "stabilize",
        "transform_detections",
        "track",
        "render",
    ]
    assert preseed == ["ball_detect"]


def test_both_overrides_compose():
    """Strength + skip_detect together produce both patches independently."""
    specs = _base_specs()
    req = ReprocessRequest(stabilization_strength="extreme", skip_detect=True)
    new_specs, preseed = apply_overrides(specs, req)
    stab = next(s for s in new_specs if s.type == "stabilize")
    assert stab.config["stabilization_strength"] == "extreme"
    # transform_detections must remain (it was in the input preset and
    # is the consumer of the preseeded detections_path).
    assert any(s.type == "transform_detections" for s in new_specs)
    assert "ball_detect" not in [s.type for s in new_specs]
    assert preseed == ["ball_detect"]


def test_skip_detect_without_detect_in_specs_is_noop():
    """Robustness: if the spec list has no detect step (e.g. autocam
    preset), skip_detect can't replace anything — preseed stays empty."""
    specs = [
        StepSpec("autocam", "autocam", {}),
    ]
    req = ReprocessRequest(skip_detect=True)
    new_specs, preseed = apply_overrides(specs, req)
    assert [s.type for s in new_specs] == ["autocam"]
    assert preseed == []


@pytest.mark.parametrize("strength", ["light", "standard", "heavy", "extreme"])
def test_homegrown_stabilization_inserts_analysis_after_raw_detection(strength):
    from video_grouper.pipeline import create_step

    specs = [StepSpec(*row) for row in get_preset("homegrown")]
    request = ReprocessRequest(
        stabilization_strength=strength, skip_detect=True, request_id="paid-1"
    )
    steps, preseed = apply_overrides(specs, request)
    detector = next(i for i, step in enumerate(steps) if step.type == "ball_detect")
    assert preseed == []
    assert [step.type for step in steps[detector : detector + 4]] == [
        "ball_detect",
        "motion_analysis",
        "stitch_preflight",
        "ball_select",
    ]
    assert steps[detector].config["reuse_raw_detections"] is True
    assert steps[detector].config.get("shared_motion_strength") == (
        "standard" if strength == "standard" else None
    )
    motion = create_step("motion_analysis", steps[detector + 1].config)
    assert motion.config.model_dump() == {
        "stabilization_strength": strength,
        "request_key": "paid-1",
    }
    next_steps, _ = apply_overrides(
        specs, request.model_copy(update={"request_id": "paid-2"})
    )
    assert next_steps[detector + 1].config["request_key"] == "paid-2"


@pytest.mark.parametrize(
    "strength, request_id, requested_at, expected_key",
    [
        ("standard", "req-1", None, "req-1"),
        ("heavy", None, "2026-12-16T12:00:00Z", "2026-12-16T12:00:00Z"),
    ],
)
@pytest.mark.parametrize("preset", [None, "homegrown"])
def test_optimized_homegrown_reprocess_replaces_canonical_motion(
    strength, request_id, requested_at, expected_key, preset
):
    specs = apply_optimized_homegrown(
        model_path="ball.onnx",
        person_model_path="people.onnx",
        near_model_path="near.onnx",
    ).ordered_steps()
    detector = next(i for i, spec in enumerate(specs) if spec.step_id == "ball_detect")
    existing_motion = specs[detector + 1]
    existing_motion.config.update(request_key="prior", extra_setting=42)
    request = ReprocessRequest(
        stabilization_strength=strength,
        config_preset=preset,
        request_id=request_id,
        requested_at=requested_at,
    )

    steps, preseed = apply_overrides(specs, request)

    assert not preseed
    assert [s.step_id for s in steps] == [s.step_id for s in specs]
    detector_config = steps[detector].config
    for name in ("model_path", "person_model_path", "near_model_path"):
        assert detector_config[name] == specs[detector].config[name]
    assert detector_config["reprocess_key"] == expected_key
    assert detector_config.get("shared_motion_strength") == (
        "standard" if strength == "standard" else None
    )
    assert steps[detector + 1].config == {
        "request_key": expected_key,
        "stabilization_strength": strength,
        "extra_setting": 42,
    }
    assert steps[detector + 2].config["enabled"] is True
    assert existing_motion.config["request_key"] == "prior"
    assert specs[detector].config["shared_motion_strength"] == "standard"


def test_reselecting_configured_homegrown_without_strength_keeps_the_profile():
    specs = apply_optimized_homegrown(
        model_path="ball.onnx", person_model_path="people.onnx"
    ).ordered_steps()

    steps, preseed = apply_overrides(specs, ReprocessRequest(config_preset="homegrown"))

    assert steps == specs
    assert not preseed


@pytest.mark.parametrize(
    "relative_index, motion_steps",
    [
        (0, [("motion_analysis", "motion_analysis")] * 2),
        (-1, [("motion_analysis", "motion_analysis")]),
        (1, [("motion_analysis", "motion_analysis")]),
        (0, [("alternate_motion", "motion_analysis")]),
        (0, [("motion_analysis", "custom_step")]),
    ],
)
def test_homegrown_reprocess_rejects_conflicting_motion_steps(
    relative_index, motion_steps
):
    specs = [StepSpec(*row) for row in get_preset("homegrown")]
    detector = next(i for i, spec in enumerate(specs) if spec.step_id == "ball_detect")
    insertion = detector + 1 + relative_index
    specs[insertion:insertion] = [
        StepSpec(step_id, step_type, {}) for step_id, step_type in motion_steps
    ]

    with pytest.raises(ValueError, match="Homegrown motion analysis"):
        apply_overrides(specs, ReprocessRequest(stabilization_strength="standard"))


def test_homegrown_reprocess_rejects_an_additional_legacy_stabilizer():
    specs = apply_optimized_homegrown(
        model_path="ball.onnx", person_model_path="people.onnx"
    ).ordered_steps()
    specs.insert(0, StepSpec("stabilize", "stabilize", {}))

    with pytest.raises(ValueError, match="Homegrown motion cannot share"):
        apply_overrides(specs, ReprocessRequest(stabilization_strength="standard"))


@pytest.mark.asyncio
async def test_runner_rejects_stabilization_on_autocam_before_touching_existing_output(
    tmp_path,
):
    from video_grouper.pipeline.base import StepContext
    from video_grouper.pipeline.runner import PipelineRunner

    source = tmp_path / "in.mp4"
    source.write_bytes(b"source")
    output = tmp_path / "out.mp4"
    output.write_bytes(b"prior render")
    (tmp_path / "reprocess_request.json").write_text(
        json.dumps({"stabilization_strength": "heavy"}), encoding="utf-8"
    )
    runner = PipelineRunner([StepSpec("autocam", "autocam", {})])
    result = await runner.run(
        str(source), str(output), StepContext(tmp_path, None, tmp_path)
    )
    assert result.status == "failed"
    assert "Homegrown" in (result.error or "")
    assert output.read_bytes() == b"prior render"
    # No step record: a later run without the request is not held back.
    manifest = tmp_path / "pipeline_state.json"
    steps = (
        json.loads(manifest.read_text(encoding="utf-8")).get("steps", [])
        if manifest.exists()
        else []
    )
    assert [step for step in steps if step.get("status") == "failed"] == []
    # The refused request is set aside, so the next run is not refused again.
    assert not (tmp_path / "reprocess_request.json").exists()
    assert json.loads(
        (tmp_path / "reprocess_request.refused.json").read_text(encoding="utf-8")
    ) == {"stabilization_strength": "heavy"}


def test_a_request_that_replaced_the_refused_one_stays(tmp_path):
    from video_grouper.pipeline.reprocess import (
        read_reprocess_request,
        set_aside_refused_request,
    )

    (tmp_path / "reprocess_request.json").write_text(
        json.dumps({"stabilization_strength": "heavy"}), encoding="utf-8"
    )
    refused = read_reprocess_request(tmp_path)
    assert refused is not None
    (tmp_path / "reprocess_request.json").write_text(
        json.dumps({"config_preset": "homegrown"}), encoding="utf-8"
    )
    set_aside_refused_request(tmp_path, refused)
    assert (tmp_path / "reprocess_request.json").exists()
    assert not (tmp_path / "reprocess_request.refused.json").exists()


# ---------------------------------------------------------------------------
# End-to-end runner integration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_runner_honours_reprocess_strength_patch(tmp_path: Path):
    """End-to-end: writing reprocess_request.json with a new strength
    makes the runner pass that strength into the stabilize step's
    config (which changes its fingerprint and forces a re-run).

    Uses the module-level stub step types so we don't haul in PyAV /
    ONNX, but exercises the real registry + runner + manifest layers.
    """
    from video_grouper.pipeline import _STEP_REGISTRY
    from video_grouper.pipeline.base import StepContext
    from video_grouper.pipeline.runner import PipelineRunner

    # The reprocess override patches by step TYPE — register the stubs
    # under the real production names so the override actually picks
    # them up. Save + restore the registry around the test.
    orig = dict(_STEP_REGISTRY)
    try:
        register_step("stabilize", _StabilizeStub, _StabilizeStubConfig)
        register_step("render", _RenderStub, _RenderStubConfig)

        in_path = tmp_path / "in.mp4"
        in_path.write_text("source")
        out_path = tmp_path / "out.mp4"
        ctx = StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)

        specs = [
            StepSpec("stabilize", "stabilize", {"stabilization_strength": "standard"}),
            StepSpec("render", "render", {}),
        ]
        runner = PipelineRunner(specs, runtime="any")
        _CAPTURED_STRENGTHS.clear()

        # Run 1: no override file. Stabilize sees the "standard" preset value.
        result = await runner.run(str(in_path), str(out_path), ctx)
        assert result.status == "complete", result
        assert _CAPTURED_STRENGTHS == ["standard"]

        # Run 2: override file present. Stabilize must re-run with
        # "extreme", proving both the override application AND the
        # fingerprint mismatch driving the re-run.
        (tmp_path / "reprocess_request.json").write_text(
            json.dumps({"stabilization_strength": "extreme"})
        )
        _CAPTURED_STRENGTHS.clear()
        result = await runner.run(str(in_path), str(out_path), ctx)
        assert result.status == "complete", result
        assert _CAPTURED_STRENGTHS == ["extreme"]

        # Run 3: same override file, no other change. Fingerprint now
        # matches the recorded "extreme" run, so stabilize must NOT re-run.
        _CAPTURED_STRENGTHS.clear()
        result = await runner.run(str(in_path), str(out_path), ctx)
        assert result.status == "complete", result
        assert _CAPTURED_STRENGTHS == []
    finally:
        _STEP_REGISTRY.clear()
        _STEP_REGISTRY.update(orig)


# ---------------------------------------------------------------------------
# is_pipeline_running + cancel marker
# ---------------------------------------------------------------------------


class TestRunningDetection:
    """The web layer + dashboard ask `is_pipeline_running` to decide
    whether to reject a new reprocess and show a Cancel button instead."""

    def test_no_state_file_means_not_running(self, tmp_path: Path):
        from video_grouper.pipeline.reprocess import is_pipeline_running

        assert is_pipeline_running(tmp_path) is False

    def test_running_step_returns_true(self, tmp_path: Path):
        from video_grouper.pipeline.reprocess import is_pipeline_running

        _write_pipeline_state(tmp_path, running=True)
        assert is_pipeline_running(tmp_path) is True

    def test_only_complete_steps_returns_false(self, tmp_path: Path):
        from video_grouper.pipeline.reprocess import is_pipeline_running

        _write_pipeline_state(tmp_path, running=False)
        assert is_pipeline_running(tmp_path) is False

    def test_garbage_state_file_is_not_running(self, tmp_path: Path):
        from video_grouper.pipeline.reprocess import is_pipeline_running

        (tmp_path / "pipeline_state.json").write_text("not json {")
        # Tolerant: a parse failure is reported as not-running so the
        # dashboard doesn't get stuck showing Cancel forever.
        assert is_pipeline_running(tmp_path) is False


class TestCancelMarker:
    def test_write_then_observe_then_consume(self, tmp_path: Path):
        from video_grouper.pipeline.reprocess import (
            cancel_requested,
            consume_cancel_request,
            write_cancel_request,
        )

        assert cancel_requested(tmp_path) is False
        write_cancel_request(tmp_path)
        assert cancel_requested(tmp_path) is True
        consume_cancel_request(tmp_path)
        assert cancel_requested(tmp_path) is False

    def test_consume_missing_marker_is_noop(self, tmp_path: Path):
        from video_grouper.pipeline.reprocess import consume_cancel_request

        # Should not raise on a missing marker.
        consume_cancel_request(tmp_path)


@pytest.mark.asyncio
async def test_runner_returns_cancelled_when_marker_present(tmp_path: Path):
    """End-to-end: a cancel marker written between steps makes the
    runner exit with PipelineResult('cancelled') instead of running
    the next step. The marker is consumed so it doesn't poison the
    next run."""
    from video_grouper.pipeline import _STEP_REGISTRY
    from video_grouper.pipeline.base import StepContext
    from video_grouper.pipeline.reprocess import (
        cancel_requested,
        write_cancel_request,
    )
    from video_grouper.pipeline.runner import PipelineRunner

    orig = dict(_STEP_REGISTRY)
    try:
        register_step("stabilize", _StabilizeStub, _StabilizeStubConfig)
        register_step("render", _RenderStub, _RenderStubConfig)
        in_path = tmp_path / "in.mp4"
        in_path.write_text("source")
        out_path = tmp_path / "out.mp4"
        ctx = StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)
        # Plant the cancel marker BEFORE the first step runs.
        write_cancel_request(tmp_path)

        specs = [
            StepSpec("stabilize", "stabilize", {}),
            StepSpec("render", "render", {}),
        ]
        _CAPTURED_STRENGTHS.clear()
        result = await PipelineRunner(specs, runtime="any").run(
            str(in_path), str(out_path), ctx
        )
        assert result.status == "cancelled"
        # The cancel observation cleared the marker so the next run
        # isn't poisoned.
        assert cancel_requested(tmp_path) is False
        # No steps ran.
        assert _CAPTURED_STRENGTHS == []
    finally:
        _STEP_REGISTRY.clear()
        _STEP_REGISTRY.update(orig)


def test_config_preset_swaps_specs_to_preset():
    """A config_preset rebuilds this run's specs from the named preset (autocam
    <-> homegrown), replacing the current specs; nothing is preseeded."""
    from video_grouper.pipeline.presets import get_preset

    new_specs, preseed = apply_overrides(
        _base_specs(), ReprocessRequest(config_preset="autocam")
    )
    expected = [(sid, stype) for sid, stype, _cfg in get_preset("autocam")]
    assert [(s.step_id, s.type) for s in new_specs] == expected
    assert preseed == []


def test_unknown_config_preset_keeps_specs():
    """An unknown preset name is ignored — the current specs are kept."""
    base = _base_specs()
    new_specs, _ = apply_overrides(base, ReprocessRequest(config_preset="nope"))
    assert [s.step_id for s in new_specs] == [s.step_id for s in base]
