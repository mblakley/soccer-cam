"""plan_camera step: trajectory in, camera_path/1 artifact out (dumb-renderer split)."""

import json

import numpy as np

from video_grouper.pipeline.steps.plan_camera import (
    PlanCameraStepConfig,
    _depth01,
    _plan,
)


def test_plan_writes_camera_path_artifact(tmp_path):
    traj = [[1000.0 + 10.0 * t, 900.0] for t in range(200)] + [None] * 20
    tp = tmp_path / "trajectory.json"
    tp.write_text(json.dumps(traj))
    out = tmp_path / "camera_path.json"
    n = _plan(str(tp), None, str(out), 7680, 2160, 20.0, PlanCameraStepConfig())
    assert n == 220
    art = json.loads(out.read_text())
    assert art["schema"] == "camera_path/1"
    assert art["src_w"] == 7680 and len(art["frames"]) == 220
    cx, cy, hfov = art["frames"][100]
    assert 0 < cx < 7680 and 0 < cy < 2160 and 20 < hfov < 90


def test_offline_smoothing_is_default_and_can_be_turned_off(tmp_path):
    rng = np.random.default_rng(0)
    xs = 3000 + 800 * np.sin(np.arange(600) / 60.0) + rng.normal(0, 40, 600)
    tp = tmp_path / "trajectory.json"
    tp.write_text(json.dumps([[float(x), 900.0] for x in xs]))

    def run(cfg, name):
        out = tmp_path / name
        _plan(str(tp), None, str(out), 7680, 2160, 20.0, cfg)
        return np.asarray(json.loads(out.read_text())["frames"])[:, 0]

    smooth = run(PlanCameraStepConfig(), "a.json")
    causal = run(
        PlanCameraStepConfig(plan_follow_gain_scale=1.0, plan_smooth_s=0.0), "b.json"
    )
    acc = lambda x: np.percentile(np.abs(np.diff(x, 2)[50:-50]), 95)  # noqa: E731
    assert acc(smooth) < 0.5 * acc(causal)

    from video_grouper.inference.camera_planner import plan_camera

    ref = np.asarray(
        plan_camera([(float(x), 900.0) for x in xs], src_w=7680, src_h=2160)
    )
    assert np.allclose(causal, np.round(ref[:, 0], 1))


def test_depth01_far_to_near():
    near_x = np.linspace(100.0, 1900.0, 5)
    far_x = np.linspace(1600.0, 400.0, 5)
    poly = np.concatenate(
        [
            np.column_stack([near_x, np.full(5, 1000.0)]),
            np.column_stack([far_x, np.full(5, 200.0)]),
        ]
    )
    d = _depth01([(500.0, 200.0), (500.0, 1000.0), None], poly)
    assert d[0] == 0.0 and d[1] == 1.0 and d[2] is None


def test_step_registered():
    from video_grouper.pipeline import _STEP_REGISTRY, register_steps  # noqa: F401

    assert "plan_camera" in _STEP_REGISTRY
