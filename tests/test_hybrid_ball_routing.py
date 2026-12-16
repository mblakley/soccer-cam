"""Calibrated B and Near routing preserves the separate raw evidence."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from video_grouper.inference.continuity_recovery import (
    FlightEvidence,
    _tagged_rows,
    attested_raw_frames,
)
from video_grouper.inference.hybrid_ball_routing import route_hybrid_rows
from video_grouper.inference.near_detector import NearCanvas
from video_grouper.inference.world_geometry import polygon_sha256
from video_grouper.pipeline.steps.ball_select import _reference_candidates
from video_grouper.pipeline.steps.render_motion import RenderMotion


def _geometry():
    return SimpleNamespace(
        valid=True,
        expected_ball_diameter_px=lambda xy: np.where(
            xy[:, 0] == 35, np.nan, xy[:, 1] / 50
        ),
    )


def test_calibrated_routing_keeps_far_b_and_attenuates_unmatched_strong_b():
    canvas = NearCanvas((7680, 2160), (400, 1800), (3840, 700))
    b = [
        [990, 1000, 0.81, 7],
        [1500, 1000, 0.80, 4],
        [1600, 1000, 0.29, 5],
        [1200, 500, 0.60, 2],
        [1300, 1900, 0.55, 3],
        [35, 1100, 0.60, 4],
    ]
    near = [
        [1000, 1000, 0.78],
        [1100, 700, 0.06],
        [1200, 500, 0.95],
        [1125, 1000, 0.04],
        [1300, 1900, 0.90],
    ]
    routed = route_hybrid_rows(b, near, _geometry(), canvas)
    assert routed[0] == pytest.approx([1500, 1000, 0.56, 4, 0])
    assert routed[1:] == [
        [1200, 500, 0.60, 2, 0],
        [1300, 1900, 0.55, 3, 0],
        [35, 1100, 0.60, 4, 0],
        [1000, 1000, 0.78, None, 1],
        [1100, 700, 0.06, None, 1],
    ]
    assert b[0] == [990, 1000, 0.81, 7] and b[1] == [1500, 1000, 0.80, 4]


def test_weak_near_frame_and_unknown_field_geometry_do_not_suppress_b():
    canvas = NearCanvas((7680, 2160), (400, 1800), (3840, 700))
    b = [[990, 1000, 0.23, 7]]
    weak = [[990, 1000, 0.29]]
    assert route_hybrid_rows(b, weak, _geometry(), canvas) == [
        [990, 1000, 0.23, 7, 0],
        [990, 1000, 0.29, None, 1],
    ]
    assert route_hybrid_rows(
        b, [[990, 1000, 0.99]], SimpleNamespace(valid=False), canvas
    ) == [[990, 1000, 0.23, 7, 0]]


def test_near_preference_comes_from_canvas_scale():
    wide = NearCanvas((7680, 2160), (400, 1800), (3840, 700))
    smaller = NearCanvas((4096, 1440), (300, 1250), (3840, 891))
    position = [1000, 500]
    geometry = _geometry()  # 10 px projected diameter at this location.
    b = [[*position, 0.8, 8]]
    near = [[*position, 0.9]]
    assert route_hybrid_rows(b, near, geometry, wide) == [[*position, 0.8, 8, 0]]
    assert route_hybrid_rows(b, near, geometry, smaller) == [[*position, 0.9, None, 1]]


def test_only_complete_attested_raw_rows_corroborate_suppressed_b():
    frames = np.array([0, 4, 8])
    raw = {
        "0": [[1245, 540, 0.70, 6, 0]],
        "4": [[1222, 540, 0.70, 6, 0]],
        "8": [[1200, 540, 0.75, 6, 0], [1200, 540, 0.71, None, 1]],
    }
    artifact = {
        "candidate_sources": ["B", "Near"],
        "candidate_source_sha256": ["1" * 64, "2" * 64],
        "frames": raw | {"8": raw["8"][1:]},
        "raw_candidate_frames": raw,
    }
    assert attested_raw_frames(artifact) == raw
    routed = _tagged_rows(
        list(artifact["frames"].values()), artifact["candidate_sources"]
    )
    actual = _tagged_rows(list(raw.values()), artifact["candidate_sources"])
    inputs = (2, (330, 540), (1200, 540))
    assert not FlightEvidence(
        frames, frames / 20, routed, (1920, 1080)
    ).independent_incoming(*inputs)
    assert FlightEvidence(
        frames, frames / 20, actual, (1920, 1080)
    ).independent_incoming(*inputs)
    assert (
        attested_raw_frames(artifact | {"candidate_source_sha256": ["1" * 64] * 2})
        is None
    )
    assert (
        attested_raw_frames(artifact | {"raw_candidate_frames": {"8": raw["8"]}})
        is None
    )
    assert attested_raw_frames(artifact | {"candidate_source_sha256": None}) is None


def test_stabilization_moves_raw_and_routed_candidates_to_same_reference(
    tmp_path, monkeypatch
):
    polygon = [[10, 10], [90, 10], [90, 90]]
    field = tmp_path / "field.json"
    field.write_text(json.dumps({"polygon": polygon}), encoding="utf-8")
    motion = SimpleNamespace(
        input_sha256="same source",
        source_size=(1920, 1080),
        safe_inset=(5, 7),
        frames=[SimpleNamespace(sampling_affine=((2, 0, -8), (0, 2, 12)))],
    )
    monkeypatch.setattr(RenderMotion, "load", lambda *_: motion)
    near = [182.0, 198.0, 0.80, None, 1]
    b = [184.0, 202.0, 0.91, 8, 0]
    artifact = {
        "src_w": 1920,
        "src_h": 1080,
        "n_frames": 1,
        "input_binding": {
            "video_sha256": "same source",
            "polygon_sha256": polygon_sha256(np.asarray(polygon)),
        },
        "candidate_sources": ["B", "Near"],
        "candidate_source_sha256": ["1" * 64, "2" * 64],
        "frames": {"0": [near]},
        "raw_candidate_frames": {"0": [b, near]},
    }
    referenced = _reference_candidates(artifact, str(field), "motion", "source")
    assert referenced["frames"]["0"] == [[100.0, 100.0, 0.80, None, 1]]
    assert attested_raw_frames(referenced)["0"] == [
        [101.0, 102.0, 0.91, 4, 0],
        [100.0, 100.0, 0.80, None, 1],
    ]
    assert artifact["raw_candidate_frames"]["0"] == [b, near]
