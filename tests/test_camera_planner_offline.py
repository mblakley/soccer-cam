"""Offline camera-path pieces: refinement (zero-phase smoothing, eased speed cap),
the soft dead zone, the keep-the-ball widening, the player-group blend, and the
ground-truth-free motion metrics. Every new knob is off by default and must leave
the shipped planner's output bit-identical."""

from dataclasses import replace

import numpy as np

from training.world_model.camera_motion import motion_metrics
from video_grouper.inference.camera_planner import (
    GroupBlendConfig,
    PlannerConfig,
    RefineConfig,
    blend_with_group,
    plan_camera,
    player_groups,
    refine_camera_path,
)

W, H, FPS = 7680, 2160, 20.0


def _jittery(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = 3000 + 800 * np.sin(np.arange(n) / 120.0) + rng.normal(0, 40, n)
    return [(float(a), 900.0) for a in x]


def test_defaults_are_bit_identical():
    traj = _jittery()
    base = plan_camera(traj, src_w=W, src_h=H)
    same = plan_camera(
        traj,
        src_w=W,
        src_h=H,
        config=replace(PlannerConfig(), deadzone_frac=0.0, keep_ball_frac=0.0),
        spread_hfov=None,
        keep_xy=None,
    )
    assert base == same
    assert refine_camera_path(base, src_w=W, fps=FPS) == base


def test_zero_phase_smoothing_reduces_jitter_without_lag():
    traj = _jittery()
    base = plan_camera(traj, src_w=W, src_h=H)
    sm = refine_camera_path(base, src_w=W, fps=FPS, config=RefineConfig(smooth_s=0.5))
    mb = motion_metrics(base, traj, src_w=W, fps=FPS)
    ms = motion_metrics(sm, traj, src_w=W, fps=FPS)
    assert ms["acc_p95"] < 0.5 * mb["acc_p95"]
    # symmetric window: the smoothed path is not shifted in time vs the input
    a, b = np.asarray(base)[:, 0], np.asarray(sm)[:, 0]
    lags = range(-10, 11)
    best = max(lags, key=lambda k: np.corrcoef(a[50 + k : -50 + k], b[50:-50])[0, 1])
    assert best == 0


def test_speed_and_acceleration_caps_hold():
    step = [(1000.0, 900.0)] * 200 + [(6000.0, 900.0)] * 400
    base = plan_camera(step, src_w=W, src_h=H)
    rc = RefineConfig(max_pan_degps=20.0, max_pan_accel_degps2=20.0)
    capped = np.asarray(refine_camera_path(base, src_w=W, fps=FPS, config=rc))[:, 0]
    v = np.diff(capped) * FPS * 180.0 / W
    a = np.diff(v) * FPS
    assert np.abs(v).max() <= 20.0 + 1e-6
    assert np.abs(a).max() <= 20.0 + 1e-6
    assert abs(capped[-1] - base[-1][0]) < 50  # still arrives


def test_dead_zone_ignores_small_motion():
    traj = [(3000.0 + 30.0 * np.sin(t / 5.0), 900.0) for t in range(600)]
    base = np.asarray(plan_camera(traj, src_w=W, src_h=H))[:, 0]
    dz = np.asarray(
        plan_camera(
            traj, src_w=W, src_h=H, config=replace(PlannerConfig(), deadzone_frac=0.1)
        )
    )[:, 0]
    assert np.std(np.diff(dz[100:])) < 0.2 * np.std(np.diff(base[100:]))


def test_keep_ball_widens_the_view():
    traj = [(3000.0, 900.0)] * 300
    keep = [(5000.0, 900.0)] * 300  # the ball sits far right of the aim point
    cfg = replace(PlannerConfig(), keep_ball_frac=0.9)
    plan = plan_camera(traj, src_w=W, src_h=H, config=cfg, keep_xy=keep)
    cx, hfov = plan[-1][0], plan[-1][2]
    half_w = W * hfov / 180.0 / 2.0
    assert hfov > plan_camera(traj, src_w=W, src_h=H)[-1][2]
    assert abs(5000.0 - cx) <= half_w or hfov >= cfg.zoom_max_deg - 0.5


def test_blend_trusts_tracked_ball_and_decays_without_picks():
    n = 400
    traj = [(2000.0, 900.0)] * n
    group = [(5000.0, 900.0)] * n
    picked = dict.fromkeys(range(0, 200, 4), 0.9)  # tracked, then nothing
    # the ball moves, so it is not a parked distractor
    traj = [(2000.0 + (t % 7), 900.0) if t < 200 else (2000.0, 900.0) for t in range(n)]
    cfg = replace(GroupBlendConfig(), park_s=1e6)
    aim, w = blend_with_group(traj, picked, group, src_w=W, fps=FPS, config=cfg)
    assert w[150] > 0.95 and abs(aim[150][0] - 2000.0) < 100
    assert w[-1] < 0.1 and abs(aim[-1][0] - 5000.0) < 400


def test_blend_leaves_a_parked_far_object():
    n = 400
    traj = [(500.0, 300.0)] * n  # a still object far from the players
    group = [(4000.0, 900.0)] * n
    picked = dict.fromkeys(range(0, n, 4), 0.9)
    aim, w = blend_with_group(traj, picked, group, src_w=W, fps=FPS)
    assert w[-1] < 0.2
    assert aim[-1][0] > 3000.0


def test_player_groups_picks_the_dense_cluster():
    poly = [
        [100, 2000],
        [2000, 2050],
        [3840, 2080],
        [5700, 2050],
        [7580, 2000],
        [6500, 700],
        [5200, 650],
        [3840, 640],
        [2500, 650],
        [1200, 700],
    ]
    dense = [[4000 + 30 * i, 1200, 4030 + 30 * i, 1300, 0.8] for i in range(6)]
    lone = [[1500, 1500, 1530, 1600, 0.8]]
    players = {0: dense + lone, 40: dense + lone}
    cent, ext = player_groups(players, poly, 60)
    assert cent[20] is not None and 4000 < cent[20][0] < 4200
    assert ext[20] is not None and ext[20][1] - ext[20][0] < 300
    assert cent[50] is None  # past the last sample
