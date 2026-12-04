"""Unit tests for the field-outline model helpers.

Covers the correctness-critical pure functions: the horizontal-flip index
remap, crop clipping, team routing / id building, polygon IoU, and the
placement clustering + split (which guard against train/val leakage).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from training.field_outline import make_game_id, slugify, team_from_name
from training.field_outline.augment import (
    augment_sample,
    flip_keypoints,
    transform_keypoints_for_crop,
)
from training.field_outline.dataset import (
    Sample,
    build_clusters,
    make_split,
    polygon_iou,
)


def _ring(top: float = 0.2, bot: float = 0.8) -> np.ndarray:
    near = [[0.1, bot], [0.3, bot], [0.5, bot], [0.7, bot], [0.9, bot]]
    far = [[0.9, top], [0.7, top], [0.5, top], [0.3, top], [0.1, top]]
    return np.array(near + far, dtype=np.float32)


# --- routing / ids -------------------------------------------------------


def test_team_from_name():
    assert team_from_name("Western New York Flash - 13B ECNL-RL Rochester") == "flash"
    assert team_from_name("BU14 - Guzzetta") == "heat"
    assert team_from_name("Hilton Heat") == "heat"
    assert team_from_name("Random Opponent FC") is None
    assert team_from_name("") is None
    assert team_from_name(None) is None


def test_slugify_and_game_id():
    assert slugify("Grace & Truth (home)") == "grace_truth_home"
    assert slugify("Davis Park") == "davis_park"
    assert (
        make_game_id("heat", "2026.05.27", "Chili Vortex", "Davis Park")
        == "heat__2026.05.27_vs_chili_vortex_davis_park"
    )


# --- flip remap (correctness-critical) -----------------------------------


def test_flip_keypoints_remap_and_mirror():
    kpts = np.array([[i / 10, 0.0 if i < 5 else 1.0] for i in range(10)], np.float32)
    scores = np.arange(10, dtype=np.float32)
    fk, fs = flip_keypoints(kpts, scores)
    # index 0 (near-left) takes mirrored original point 4 (near-right)
    assert np.isclose(fk[0, 0], 1.0 - 0.4)
    assert np.isclose(fk[0, 1], 0.0)
    assert fs[0] == 4
    # far center (7) is its own mirror partner
    assert fs[7] == 7


def test_flip_keypoints_is_involution():
    kpts = _ring()
    scores = np.linspace(0.3, 0.9, 10, dtype=np.float32)
    k2, s2 = flip_keypoints(*flip_keypoints(kpts, scores))
    assert np.allclose(k2, kpts)
    assert np.allclose(s2, scores)


# --- crop clipping -------------------------------------------------------


def test_crop_identity_keeps_all():
    kpts = _ring()
    new, in_frame = transform_keypoints_for_crop(kpts, 1000, 500, (0, 0, 1000, 500))
    assert in_frame.all()
    assert np.allclose(new, kpts, atol=1e-5)


def test_crop_drops_outside_points():
    kpts = _ring(top=0.1, bot=0.9)
    # crop to the left half -> right-side points fall out
    new, in_frame = transform_keypoints_for_crop(kpts, 1000, 500, (0, 0, 400, 500))
    assert not in_frame.all()
    assert in_frame[0]  # x=0.1 -> px 100 inside [0,400)
    assert not in_frame[4]  # x=0.9 -> px 900 outside
    assert (new >= 0).all() and (new <= 1).all()  # clamped


# --- polygon IoU ---------------------------------------------------------


def test_polygon_iou_identical_and_disjoint():
    a = _ring(top=0.2, bot=0.8)
    assert polygon_iou(a, a) > 0.99
    b = _ring(top=0.0, bot=0.15)  # thin band up top, far from a
    assert polygon_iou(a, b) < 0.2


# --- clustering + split --------------------------------------------------


def _samples(team, venue, poly, n=4, gate=True):
    return [
        Sample(
            jpg=Path("x.jpg"),
            kpts=poly,
            scores=np.full(10, 0.8, np.float32),
            mean_score=0.8,
            gate_pass=gate,
            team=team,
            venue=venue,
            game_id=f"{team}__{venue}",
        )
        for _ in range(n)
    ]


def test_cross_team_home_not_merged():
    # Same venue name "Home", different teams + different fields -> 2 clusters
    samples = _samples("flash", "Home", _ring(0.2, 0.8)) + _samples(
        "heat", "Home", _ring(0.0, 0.4)
    )
    info = build_clusters(samples)
    assert len(info) == 2
    assert len({s.cluster for s in samples}) == 2


def test_same_field_different_names_merge():
    # Same team, near-identical polygon, different venue spelling -> 1 cluster
    samples = _samples("heat", "Davis Park", _ring(0.20, 0.80)) + _samples(
        "heat", "Davis Park Field 2", _ring(0.21, 0.79)
    )
    info = build_clusters(samples)
    assert len(info) == 1


def test_make_split_partitions_all_clusters():
    samples = (
        _samples("heat", "Davis Park", _ring(0.2, 0.8))
        + _samples("heat", "Parma", _ring(0.15, 0.75))
        + _samples("heat", "Total Sports Experience", _ring(0.1, 0.5), gate=False)
        + _samples("heat", "Camp Eastman", _ring(0.25, 0.85))
        + _samples("flash", "Home", _ring(0.3, 0.9))
    )
    info = build_clusters(samples)
    split = make_split(info, seed=42)
    all_ids = set(info)
    got = set(split["train"]) | set(split["val"]) | set(split["test"])
    assert got == all_ids
    # disjoint
    assert not (set(split["train"]) & set(split["val"]))
    assert not (set(split["train"]) & set(split["test"]))
    assert not (set(split["val"]) & set(split["test"]))
    # determinism
    assert make_split(info, seed=42) == split


# --- augmentation smoke --------------------------------------------------


def test_augment_shapes_train_and_val():
    rng = np.random.default_rng(0)
    img = (rng.integers(0, 256, (540, 1920, 3), dtype=np.uint8)).astype(np.uint8)
    kpts = _ring()
    scores = np.full(10, 0.8, np.float32)
    for train in (True, False):
        out_img, out_k, out_s, in_frame = augment_sample(
            img, kpts, scores, rng, train=train
        )
        assert out_img.shape == (384, 768, 3)
        assert (
            out_img.dtype == np.float32 and 0.0 <= out_img.min() <= out_img.max() <= 1.0
        )
        assert out_k.shape == (10, 2)
        assert out_s.shape == (10,)
        assert in_frame.shape == (10,)
    # val mode is the deployment path: keypoints unchanged, all in-frame
    out_img, out_k, out_s, in_frame = augment_sample(
        img, kpts, scores, rng, train=False
    )
    assert np.allclose(out_k, kpts)
    assert in_frame.all()


# --- human-label dataset -------------------------------------------------


def _write_label(root: Path, game: str, stem: str, source: str | None) -> None:
    import json

    (root / "labels" / game).mkdir(parents=True, exist_ok=True)
    (root / "frames" / game).mkdir(parents=True, exist_ok=True)
    (root / "frames" / game / f"{stem}.jpg").write_bytes(b"")
    label = {
        "game_id": game,
        "team": game.split("__")[0],
        "venue": "home",
        "keypoints_norm": _ring().tolist(),
        "scores": [1.0] * 10,
        "mean_score": 1.0,
        "gate_pass": True,
    }
    if source is not None:
        label["label_source"] = source
    (root / "labels" / game / f"{stem}.json").write_text(json.dumps(label))


def test_load_samples_accepts_human_sources(tmp_path):
    from training.field_outline.dataset import load_samples

    _write_label(tmp_path, "heat__2026.06.01_vs_X_away", "a", "human")
    _write_label(tmp_path, "heat__2026.06.02_vs_Y_away", "b", "human_field_edit")
    assert len(load_samples(tmp_path)) == 2


def test_load_samples_rejects_non_human_labels(tmp_path):
    import pytest

    from training.field_outline.dataset import load_samples

    _write_label(tmp_path, "heat__2026.06.01_vs_X_away", "a", "human")
    _write_label(tmp_path, "heat__2026.06.02_vs_Y_away", "b", "auto_model")
    with pytest.raises(ValueError, match="not human-set"):
        load_samples(tmp_path)


def test_load_samples_rejects_unlabelled_source(tmp_path):
    import pytest

    from training.field_outline.dataset import load_samples

    _write_label(tmp_path, "heat__2026.06.01_vs_X_away", "a", None)
    with pytest.raises(ValueError, match="not human-set"):
        load_samples(tmp_path)


def test_polygon_label_visibility_scores():
    from training.cli.generate_field_outline_labels import polygon_label

    poly = [[100, 900], [-40, 950]] + [[500, 400]] * 8
    kpts, scores = polygon_label(poly, 1000, 1000)
    assert kpts[0] == [0.1, 0.9]
    assert scores[0] == 1.0
    assert scores[1] == 0.0  # placed outside the frame
    assert len(scores) == 10


def test_venue_key_groups_home_games():
    from training.cli.generate_field_outline_labels import venue_key

    assert venue_key("flash__2024.06.01_vs_IYSA_home") == "home"
    assert venue_key("flash__2025.05.07_vs_RNY_home") == "home"
    assert venue_key("heat__2026.05.30_vs_Fairport_away") == "vs_fairport_away"
    assert venue_key("heat__2024.07.20_Clarence_Tournament") == "clarence_tournament"
    assert (
        venue_key("heat__2026.05.07_vs_Pittsford_Mustangs_away_18.28")
        == "vs_pittsford_mustangs_away"
    )
    assert venue_key("heat__2025.07.13_Niagara_Tournament_G3") == "niagara_tournament"


def test_make_split_forced_test_clusters():
    samples = (
        _samples("heat", "Davis Park", _ring(0.2, 0.8))
        + _samples("heat", "Parma", _ring(0.0, 0.3))
        + _samples("heat", "Camp Eastman", _ring(0.25, 0.85))
        + _samples("flash", "Home", _ring(0.3, 0.9))
        + _samples("flash", "Away", _ring(0.05, 0.45))
    )
    info = build_clusters(samples)
    forced = frozenset({"heat__parma"})
    split = make_split(info, seed=1, test_clusters=forced)
    assert split["test"] == ["heat__parma"]
    assert set(split["train"]) | set(split["val"]) | set(split["test"]) == set(info)
    assert "heat__parma" not in split["train"] + split["val"]


def test_cached_split_refuses_a_stale_or_conflicting_request(tmp_path):
    import pytest

    from training.field_outline.dataset import load_or_make_split

    samples = (
        _samples("heat", "Davis Park", _ring(0.2, 0.8))
        + _samples("heat", "Parma", _ring(0.0, 0.3))
        + _samples("flash", "Home", _ring(0.3, 0.9))
    )
    info = build_clusters(samples)
    first = load_or_make_split(tmp_path, info, seed=1, test_clusters={"heat__parma"})
    # Same request: the cached split is reused.
    assert (
        load_or_make_split(tmp_path, info, seed=1, test_clusters={"heat__parma"})
        == first
    )
    # A requested test cluster the cached split keeps out of test: refuse.
    other = next(c for c in info if c not in first["test"])
    with pytest.raises(ValueError, match="requested test clusters"):
        load_or_make_split(tmp_path, info, seed=1, test_clusters={other})
    # Clusters changed since the split was written: refuse.
    fewer = {k: v for k, v in info.items() if k != other}
    with pytest.raises(ValueError, match="current clusters"):
        load_or_make_split(tmp_path, fewer, seed=1)


def test_runtime_gate():
    from training.cli.eval_field_outline import gate_pass

    assert gate_pass(np.array([0.9] * 6 + [0.1] * 4))
    assert not gate_pass(np.array([0.9] * 5 + [0.1] * 5))


def test_pose_similarity_flags_the_outlier():
    from training.cli.generate_field_outline_labels import pose_similarities

    rng = np.random.default_rng(0)
    base = rng.normal(size=500).astype(np.float32)
    frames = [base + 0.1 * rng.normal(size=500) for _ in range(5)]
    frames.append(rng.normal(size=500).astype(np.float32))  # different scene
    feats = np.stack([(f - f.mean()) / f.std() for f in frames])
    sims = pose_similarities(feats)
    assert (sims[:5] > 0.9).all()
    assert sims[5] < 0.3


def test_build_clusters_without_iou_merge_keeps_keys_apart():
    samples = _samples("heat", "Davis Park", _ring(0.20, 0.80)) + _samples(
        "heat", "Davis Park Field 2", _ring(0.21, 0.79)
    )
    assert len(build_clusters(samples, iou_merge=False)) == 2


def test_load_samples_accepts_no_field_negatives(tmp_path):
    import json

    from training.field_outline.dataset import load_samples

    _write_label(tmp_path, "heat__2026.06.01_vs_X_away", "a", "human")
    _write_label(tmp_path, "camera__2025.01.16_13.34.59", "b", "no_field")
    lj = tmp_path / "labels" / "camera__2025.01.16_13.34.59" / "b.json"
    d = json.loads(lj.read_text())
    d.update(scores=[0.0] * 10, gate_pass=False, mean_score=0.0)
    lj.write_text(json.dumps(d))
    assert len(load_samples(tmp_path)) == 2


def test_load_samples_rejects_no_field_with_scores(tmp_path):
    import pytest

    from training.field_outline.dataset import load_samples

    _write_label(tmp_path, "camera__2025.01.16_13.34.59", "b", "no_field")
    with pytest.raises(ValueError, match="zero scores"):
        load_samples(tmp_path)


def test_validation_counts_no_field_gate_and_skips_its_iou():
    """A no-field frame scores the gate, not IoU; a field frame scores IoU."""
    import pytest

    torch = pytest.importorskip("torch")

    from training.cli.train_field_outline import _run_epoch

    ring = torch.tensor(_ring(), dtype=torch.float32)

    class _Stub(torch.nn.Module):
        def forward(self, x):  # every frame: the ring, all points confident
            b = x.shape[0]
            return ring.expand(b, -1, -1).clone(), torch.ones(b, 10)

    batch = {
        "image": torch.zeros(2, 3, 8, 8),
        "kpts": torch.stack([ring, torch.zeros(10, 2)]),
        "scores": torch.stack([torch.ones(10), torch.zeros(10)]),
        "coord_valid": torch.stack(
            [torch.ones(10, dtype=torch.bool), torch.zeros(10, dtype=torch.bool)]
        ),
    }
    stats = _run_epoch(_Stub(), [batch], "cpu")
    assert stats["iou"] > 0.99  # the field frame only
    assert stats["no_field_gate"] == 1.0  # the no-field frame was accepted


def test_same_second_samples_get_distinct_names(tmp_path):
    from training.cli.generate_field_outline_labels import _sample_stem

    first = _sample_stem("clip.mp4", 0.2, tmp_path)
    (tmp_path / f"{first}.jpg").write_bytes(b"")
    second = _sample_stem("clip.mp4", 0.7, tmp_path)
    assert first == "clip_t000000"
    assert second != first
