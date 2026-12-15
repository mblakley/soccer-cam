"""Companion observations keep their native geometry, clock and model identity."""

import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from video_grouper.inference.ball_detector import DetectorFrame
from video_grouper.inference.near_detector import (
    NEAR_MODEL_CONTRACT,
    NearBallDetector,
    NearCanvas,
)
from video_grouper.pipeline.steps import ball_detect


class NearSession:
    def get_modelmeta(self):
        return SimpleNamespace(
            custom_metadata_map={
                "soccer_cam_near_contract": NEAR_MODEL_CONTRACT,
                "source_checkpoint_sha256": "a" * 64,
            }
        )

    def get_inputs(self):
        return [
            SimpleNamespace(name="image", shape=[1, 3, "h", "w"], type="tensor(float)")
        ]

    def get_outputs(self):
        return [SimpleNamespace(name="rows", shape=[1, "n", "decoded_columns"])]

    def run(self, outputs, inputs):
        assert outputs == ["rows"]
        assert inputs["image"].shape == (1, 3, 96, 160)
        assert inputs["image"].dtype == np.float32
        return [
            np.asarray(
                [[[40, 20, 8, 8, 0.5, 0.8], [50, 90, 8, 8, 0.9, 0.9]]], np.float32
            )
        ]


def test_near_maps_to_native_coordinates_and_discards_canvas_padding():
    field = np.asarray(
        [
            [0, 16],
            [40, 16],
            [80, 16],
            [120, 16],
            [159, 16],
            [159, 79],
            [120, 79],
            [80, 79],
            [40, 79],
            [0, 79],
        ]
    )
    detector = NearBallDetector(NearSession(), (160, 96), field)
    x, y, confidence = detector.detect(np.zeros((96, 160, 3), np.uint8))[0]
    assert (x, y) == (40, 26)
    assert np.isclose(confidence, 0.4)
    assert len(detector.detect(np.zeros((96, 160, 3), np.uint8))) == 1


def test_sampled_evidence_preserves_provenance_and_exact_pts(monkeypatch):
    model_files = {"person": Path("person.onnx"), "near": Path("near.onnx")}
    monkeypatch.setattr(ball_detect, "create_session", lambda path, use_gpu: path)
    monkeypatch.setattr(
        ball_detect,
        "TiledPersonDetector",
        lambda *_: SimpleNamespace(detect=lambda _: [[20, 20, 25, 35]]),
    )
    monkeypatch.setattr(
        ball_detect,
        "NearBallDetector",
        lambda *_: SimpleNamespace(
            checkpoint_sha256="a" * 64,
            canvas=NearCanvas.for_game((160, 96), np.zeros((10, 2))),
            detect=lambda _: [[30, 30, 0.9]],
        ),
    )
    evidence = ball_detect._SampledEvidence(np.zeros((10, 2)), model_files, False)
    evidence.observe(
        DetectorFrame(
            np.zeros((96, 160, 3), np.uint8), 4, 0.2, pts=18_000, time_base=(1, 90_000)
        )
    )
    artifact = {"frames": {"4": [[27.0, 28.0, 0.7, 6.0]]}}
    evidence.add_to_artifact(
        artifact, {"sha256": "b" * 64, "evidence_sha256": {"near": "c" * 64}}
    )
    assert artifact["candidate_sources"] == ["B", "Near"]
    assert artifact["near_checkpoint_sha256"] == "a" * 64
    assert artifact["candidate_source_sha256"] == ["b" * 64, "c" * 64]
    assert artifact["raw_candidate_frames"]["4"] == [
        (27.0, 28.0, 0.7, 6.0, 0),
        (30, 30, 0.9, None, 1),
    ]
    assert artifact["frames"]["4"] == [[27.0, 28.0, 0.7, 6.0, 0]]
    assert artifact["people"] == {4: [[20, 20, 25, 35]]}
    assert artifact["people_pts"] == {4: 18_000}
    assert artifact["time_base"] == (1, 90_000)


def test_default_candidate_cache_binding_survives_optional_evidence():
    config = ball_detect.BallDetectStepConfig()
    legacy = config.model_dump(
        mode="json",
        exclude={
            "person_model_path",
            "near_model_path",
            "shared_motion_strength",
            "reprocess_key",
            "reuse_raw_detections",
            "decode_threads",
            "device",
        },
    )
    assert (
        ball_detect._detector_sha256(config)
        == sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()
    )
    actual = {
        "source": "path",
        "sha256": "a" * 64,
        "evidence_sha256": {"near": "b" * 64},
    }
    replacement = actual | {"evidence_sha256": {"near": "c" * 64}}
    assert ball_detect._model_identity(actual) != ball_detect._model_identity(
        replacement
    )
