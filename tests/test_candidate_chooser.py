"""Unit tests for training.cli.candidate_chooser (EXP-CHOOSER-01)."""

from pathlib import Path

import numpy as np
import pytest

from training.cli import candidate_chooser as cc


def _sample_polygon() -> np.ndarray:
    """10-point field polygon: near sideline at y=1600, far sideline at y=400."""
    return np.array(
        [
            [500.0, 1600.0],
            [2000.0, 1600.0],
            [3840.0, 1600.0],
            [5680.0, 1600.0],
            [7180.0, 1600.0],
            [6800.0, 400.0],
            [5300.0, 400.0],
            [3840.0, 400.0],
            [2380.0, 400.0],
            [880.0, 400.0],
        ],
        dtype=np.float64,
    )


def test_locked_game_guard():
    assert cc.is_locked_game("heat__2026.06.15_vs_Irondequoit_home")
    assert cc.is_locked_game("flash__2026.05.27_vs_Chili_Vortex_away")
    assert cc.is_locked_game("heat__2026.06.06_vs_Fairport_home")
    assert not cc.is_locked_game("heat__2026.05.31_vs_West_Seneca_Sc_away_14.40")
    assert not cc.is_locked_game("heat__2026.06.07_vs_Lakefront_SC_home")

    with pytest.raises(SystemExit, match="locked game"):
        cc.load_game_records(
            "heat__2026.06.15_vs_Irondequoit_home",
            {"camera": "reolink", "rows": {}},
            Path("nonexistent"),
        )
    with pytest.raises(SystemExit, match="non-Reolink"):
        cc.load_game_records(
            "flash__2024.05.01_vs_RNYFC_away",
            {"camera": "dahua", "rows": {}},
            Path("nonexistent"),
        )


def test_nms_and_merge_ignores_b_size_norm():
    near_raw = [
        [1000.0, 1200.0, 0.70, 20.0, 22.0],
        [1003.0, 1201.0, 0.65, 19.0, 21.0],  # duplicate within 20px -> suppressed
        [2000.0, 1300.0, 0.40, 18.0, 18.0],  # separate near-only candidate
        [3000.0, 1300.0, 0.02, 18.0, 18.0],  # below floor -> dropped
    ]
    kept = cc.nms_near_rows(near_raw)
    assert len(kept) == 2
    assert kept[0][2] == pytest.approx(0.70)

    # B row near (1000, 1200) with bogus size_norm=999.0 and flag=1.0
    b_raw = [
        [1005.0 / 7680.0, 1202.0 / 2160.0, 0.50, 999.0, 1.0],
        [4000.0 / 7680.0, 600.0 / 2160.0, 0.60, 0.005, 0.0],
    ]
    merged = cc.merge_b_and_near(b_raw, near_raw, width=7680, height=2160)
    assert len(merged) == 3

    matched = [c for c in merged if c["has_b"] == 1.0 and c["has_near"] == 1.0]
    assert len(matched) == 1
    assert matched[0]["b_score"] == pytest.approx(0.50)
    assert matched[0]["near_score"] == pytest.approx(0.70)
    assert matched[0]["raw_score"] == pytest.approx(0.70)
    assert matched[0]["near_w"] == pytest.approx(20.0)
    assert "size_norm" not in matched[0]
    assert "flag" not in matched[0]


def test_polygon_depth_frac():
    poly = _sample_polygon()
    assert cc.polygon_depth_frac(poly, 3840.0, 1600.0) == pytest.approx(0.0)
    assert cc.polygon_depth_frac(poly, 3840.0, 400.0) == pytest.approx(1.0)
    assert cc.polygon_depth_frac(poly, 3840.0, 1000.0) == pytest.approx(0.5)


def test_compute_frame_features_dwell_and_motion():
    poly = _sample_polygon()
    # Candidate 0: moving ball at (3840, 1000), moving +40 px/step in x
    # Candidate 1: static decoy at (1000, 1500) present in every frame
    cands = [
        {
            "x": 3840.0,
            "y": 1000.0,
            "b_score": 0.45,
            "near_score": 0.0,
            "raw_score": 0.45,
            "has_b": 1.0,
            "has_near": 0.0,
            "near_w": np.nan,
            "near_h": np.nan,
            "near_aspect": np.nan,
        },
        {
            "x": 1000.0,
            "y": 1500.0,
            "b_score": 0.80,
            "near_score": 0.0,
            "raw_score": 0.80,
            "has_b": 1.0,
            "has_near": 0.0,
            "near_w": np.nan,
            "near_h": np.nan,
            "near_aspect": np.nan,
        },
    ]
    frame_xy_map = {}
    for dt in range(-200, 201, 4):
        f = 1000 + dt
        pts = [[1000.0, 1500.0]]  # static decoy always present
        if abs(dt) <= 16:
            pts.append(
                [3840.0 + 10.0 * dt, 1000.0]
            )  # linear motion: 40 px per 4 frames
        frame_xy_map[f] = np.array(pts, dtype=np.float64)

    feats, depths = cc.compute_frame_features(
        s2_frame=1000,
        cands=cands,
        frame_xy_map=frame_xy_map,
        player_boxes_norm=[
            [3800.0 / 7680.0, 950.0 / 2160.0, 3880.0 / 7680.0, 1050.0 / 2160.0]
        ],
        polygon_px=poly,
        width=7680,
        height=2160,
    )
    idx_dwell = cc.ALL_FEATURES.index("dwell_frac_10s")
    idx_vel = cc.ALL_FEATURES.index("implied_vel_4")
    idx_accel = cc.ALL_FEATURES.index("accel_4")
    idx_pbox = cc.ALL_FEATURES.index("min_player_box_dist_px")

    # Moving ball: dwell ~ 0, velocity == 40, accel == 0, inside player box (dist 0)
    assert feats[0, idx_dwell] == pytest.approx(0.0)
    assert feats[0, idx_vel] == pytest.approx(40.0)
    assert feats[0, idx_accel] == pytest.approx(0.0)
    assert feats[0, idx_pbox] == pytest.approx(0.0)
    # Static decoy: dwell == 1.0, velocity == 0.0
    assert feats[1, idx_dwell] == pytest.approx(1.0)
    assert feats[1, idx_vel] == pytest.approx(0.0)
    assert depths[0] == pytest.approx(0.5)


def test_run_logo_synthetic_arms(monkeypatch):
    pytest.importorskip("sklearn")
    # conftest's autouse mock_file_system patches os.path.exists -> True,
    # making joblib probe /sys/fs/cgroup/cpu.max on Windows.
    monkeypatch.setattr(
        "joblib.externals.loky.backend.context._cpu_count_cgroup", lambda n: n
    )
    rng = np.random.default_rng(0)
    n_feats = len(cc.ALL_FEATURES)
    idx_dwell = cc.ALL_FEATURES.index("dwell_frac_10s")
    idx_raw = cc.ALL_FEATURES.index("raw_score")

    by_game: dict[str, list[cc.FrameRecord]] = {}
    for gname in ["game_a", "game_b", cc.UNSEEN_GAME]:
        recs = []
        for f in range(40):
            depth = 0.25 if f % 2 == 0 else 0.75
            # Candidate 0 = true ball (lower raw score, low dwell)
            # Candidate 1 = static decoy (higher raw score, high dwell)
            feats = rng.normal(0.0, 0.1, size=(2, n_feats))
            feats[0, idx_raw] = 0.4 + rng.uniform(0, 0.1)
            feats[1, idx_raw] = 0.8 + rng.uniform(0, 0.1)
            feats[0, idx_dwell] = 0.02
            feats[1, idx_dwell] = 0.90
            recs.append(
                cc.FrameRecord(
                    game=gname,
                    frame=f * 4,
                    s2_frame=f * 4,
                    target_xy=(1000.0, 1000.0),
                    target_depth_frac=depth,
                    target_exp_diam=14.0,
                    attr_radius=42.0,
                    cand_xy=np.array([[1000.0, 1000.0], [2000.0, 1000.0]]),
                    cand_raw_score=np.array([feats[0, idx_raw], feats[1, idx_raw]]),
                    cand_depth_frac=np.array([depth, depth]),
                    cand_dist_to_target=np.array([5.0, 1000.0]),
                    features=feats,
                    labels=np.array([1, 0], dtype=np.int32),
                )
            )
        by_game[gname] = recs

    results, _, _ = cc.run_logo(by_game)
    assert results["baseline"]["macro_acc"] == pytest.approx(0.0)
    for arm in ("single", "distance-as-input", "band-split"):
        assert results[arm]["macro_acc"] > 0.9
