"""Companion observations keep their native geometry, clock and model identity."""

import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from video_grouper.inference.ball_detector import DetectorFrame
from video_grouper.inference.near_detector import (
    LEGACY_CANVAS,
    NEAR_MODEL_CONTRACT,
    NearBallDetector,
    NearCanvas,
    collect,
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


def test_reference_near_uses_archived_native_pixels_and_preserves_edge_rows():
    class ReferenceSession(NearSession):
        def run(self, outputs, inputs):
            assert outputs == ["rows"]
            tensor = inputs["image"]
            assert tensor.shape == (1, 3, 608, 3840)
            assert tensor.dtype == np.float32
            assert tuple(tensor[0, :, 0, 0]) == (8, 16, 32)
            return [
                np.asarray(
                    [[[40, -5, 8, 8, 0.5, 0.8], [50, 620, 8, 8, 0.9, 0.9]]],
                    np.float32,
                )
            ]

    field = np.zeros((10, 2))
    detector = NearBallDetector(
        ReferenceSession(), (7680, 2160), field, legacy_reference=True
    )
    assert detector.canvas is LEGACY_CANVAS
    frame = np.zeros((2160, 7680, 3), np.uint8)
    frame[832, 0] = (32, 64, 128)
    first, second = detector.detect(frame)
    assert first == pytest.approx([100, 2072, 0.81])
    assert second == pytest.approx([80, 822, 0.40])

    smaller = NearBallDetector(NearSession(), (160, 96), field, legacy_reference=True)
    assert smaller.canvas == NearCanvas.for_game((160, 96), field)


def test_reference_collector_applies_top_limit_before_native_bounds():
    raw = np.asarray(
        [[-1, 0, 1, 1, 1, 1]] * 58
        + [[8, 0, 1, 1, 0.05, 1], [4, 0, 1, 1, 0.05, 1], [2, 0, 1, 1, 0.05, 1]],
        dtype=np.float32,
    )
    rows = collect(raw, LEGACY_CANVAS)
    assert [row[:2] for row in rows] == [[16, 832], [8, 832]]
    assert [row[2] for row in rows] == pytest.approx([0.05, 0.05])


def test_sampled_evidence_preserves_provenance_and_exact_pts(monkeypatch):
    model_files = {"person": Path("person.onnx"), "near": Path("near.onnx")}
    monkeypatch.setattr(ball_detect, "open_model", lambda path, use_gpu: path)
    monkeypatch.setattr(
        ball_detect,
        "TiledPersonDetector",
        lambda *_: SimpleNamespace(detect=lambda _: [[20, 20, 25, 35]]),
    )
    monkeypatch.setattr(
        ball_detect,
        "NearBallDetector",
        lambda *_, **__: SimpleNamespace(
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
    assert artifact["person_tiles"] is True
    assert artifact["people_pts"] == {4: 18_000}
    assert artifact["time_base"] == (1, 90_000)
    assert NearCanvas.from_artifact(artifact, (160, 96)) == evidence.near.canvas


def test_default_candidate_cache_binding_survives_optional_evidence():
    config = ball_detect.BallDetectStepConfig()
    legacy = config.model_dump(
        mode="json",
        exclude={
            "person_model_path",
            "person_tiles",
            "near_model_path",
            "fast_search",
            "hare_model_path",
            "hare_way",
            "hare_read_ahead",
            "hare_on_processor",
            "hare_skip_far_crops",
            "observation_profile",
            "detect_frame_phase",
            "shared_motion_strength",
            "reprocess_key",
            "reuse_raw_detections",
            "decode_threads",
            "hardware_decode",
            "device",
            "cuda_graph",
            "resume_box_query",
        },
    )
    assert (
        ball_detect._detector_sha256(config)
        == sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()
    )
    assert ball_detect._detector_sha256(config) == ball_detect._detector_sha256(
        config.model_copy(update={"cuda_graph": True, "resume_box_query": True})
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


def test_reference_can_use_only_the_whole_frame_person_pass(monkeypatch):
    model = Path("person.onnx")
    image = np.zeros((96, 160, 3), dtype=np.uint8)
    monkeypatch.setattr(ball_detect, "open_model", lambda path, _: path)

    def persons(frame, session):
        assert frame is image
        assert session == model
        return [(20, 20, 25, 35)]

    monkeypatch.setattr(ball_detect, "persons", persons)
    evidence = ball_detect._SampledEvidence(
        np.zeros((10, 2)), {"person": model}, False, person_tiles=False
    )
    evidence.observe(DetectorFrame(image, 0, 0.0))
    artifact = {}
    evidence.add_to_artifact(artifact, {})
    assert artifact == {
        "people": {0: [[20.0, 20.0, 25.0, 35.0]]},
        "person_tiles": False,
    }
    assert evidence.person is None


def test_reference_acquisition_attests_original_field_profile_and_candidate_rows(
    tmp_path, monkeypatch
):
    source = tmp_path / "raw.mp4"
    source.write_bytes(b"pinned original frame stream")
    near_model = tmp_path / "near.onnx"
    near_model.write_bytes(b"pinned near")
    output = tmp_path / "detections.json"
    field = np.full((10, 2), 123.000001)
    b_rows = [(x + 123.456789, 864.123456, x / 30, 7.456789) for x in range(15)]

    def detect_video(path, session, polygon, **kwargs):
        assert polygon.dtype == np.float32
        assert kwargs["sample_phase"] == 1
        kwargs["on_sampled_frame"](
            DetectorFrame(np.broadcast_to(0, (2160, 7680, 3)), 1, 0.05)
        )
        return {1: b_rows}, {
            "detector_family": "box_query",
            "src_w": 7680,
            "src_h": 2160,
            "fps": 20.0,
            "n_frames": 2,
            "timing": {},
            "input_binding": {
                "video_sha256": sha256(source.read_bytes()).hexdigest(),
                "polygon_sha256": ball_detect.polygon_sha256(polygon),
            },
        }

    def near_detector(*args, legacy_reference):
        assert legacy_reference
        return SimpleNamespace(
            checkpoint_sha256="a" * 64,
            canvas=LEGACY_CANVAS,
            detect=lambda _: [[16.0, 834.0, 0.05]],
        )

    monkeypatch.setattr(ball_detect, "is_box_query_model", lambda _: True)
    monkeypatch.setattr(ball_detect, "open_model", lambda path, gpu: path)
    monkeypatch.setattr(ball_detect, "detect_video_candidates", detect_video)
    monkeypatch.setattr(ball_detect, "NearBallDetector", near_detector)
    config = ball_detect.BallDetectStepConfig(
        near_model_path=str(near_model),
        observation_profile="legacy_reference",
        detect_frame_phase=1,
    )
    model = {
        "source": "path",
        "sha256": "b" * 64,
        "evidence_sha256": {"near": sha256(near_model.read_bytes()).hexdigest()},
    }
    ball_detect._run_detection_with_session(
        str(source), str(output), object(), field, config, model, use_gpu=False
    )
    artifact = json.loads(output.read_text())
    assert artifact["detector_family"] == "box_query"
    assert artifact["observation_profile"] == "legacy_reference"
    assert artifact["sample_phase"] == 1
    assert artifact["canvas"]["mode"] == "legacy"
    assert artifact["canvas"]["size"] == [3840, 608]
    assert NearCanvas.from_artifact(artifact, (7680, 2160)) is None
    with pytest.raises(ValueError, match="does not match"):
        NearCanvas.from_artifact(artifact, (4096, 1800))
    raw = artifact["raw_candidate_frames"]["1"]
    scale = [7680, 2160, 1, 2160]
    expected = np.asarray(b_rows[-1:2:-1]) / scale
    assert raw[:-1] == [
        [*row, 0] for row in (expected.astype(np.float32) * scale).tolist()
    ]
    assert raw[-1] == [16.0, 834.0, 0.05, None, 1]
    assert ball_detect._matches_cached_input(output, source, field, config, model)
    assert not ball_detect._matches_cached_input(
        output,
        source,
        field,
        config.model_copy(update={"detect_frame_phase": 0}),
        model,
    )
