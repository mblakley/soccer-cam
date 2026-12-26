import json
from types import SimpleNamespace

import numpy as np

from training.experiments.hare.follow import HareModel
from video_grouper.inference import detr_detector
from video_grouper.inference.ball_detector import DetectorConfig, DetectorFrame
from video_grouper.inference.source_overlays import is_timestamp, timestamp_region
from video_grouper.pipeline.steps.clip_framer import ClipFramerSettings, _observations


def test_timestamp_region_uses_source_orientation():
    assert is_timestamp(7254, 117, timestamp_region(7680, 2160))
    assert not is_timestamp(7254, 153, timestamp_region(7680, 2160))
    assert is_timestamp(426, 2043, timestamp_region(7680, 2160, -180))
    assert not is_timestamp(7254, 117, timestamp_region(7680, 2160, -180))
    assert timestamp_region(4096, 1800) is None


def test_hare_chooses_a_peak_below_the_timestamp(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "input": {
                    "crop": 64,
                    "offsets": [0],
                    "diff": False,
                    "colour_all": False,
                    "pos": False,
                }
            }
        )
    )
    heat = np.zeros((1, 1, 16, 16), np.float32)
    offsets = np.zeros((1, 2, 16, 16), np.float32)
    heat[0, 0, 4, 7] = 0.95
    heat[0, 0, 11, 7] = 0.7
    model = HareModel(tmp_path, SimpleNamespace(run=lambda *args: (heat, offsets)), 4)
    model.add(0, np.zeros((1080, 3840, 3), np.uint8))

    # The crop starts at y=40. Only its y=58 peak is on the camera stamp.
    position = model(0, (3630, 72))
    assert position[:2] == (3628, 86)
    assert [row[:2] for row in model.last_candidate_peaks] == [(3628, 86)]
    heat[0, 0, 11, 7] = 0
    assert model(0, (3630, 72)) is None


def test_b_filters_timestamp_before_nms_and_top_k(monkeypatch):
    polygon = np.asarray([(3100, 90), (3750, 90), (3750, 500), (3100, 500)], np.float32)
    session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="pixels", shape=[1, 3, 8, 8])],
        get_outputs=lambda: [
            SimpleNamespace(name="boxes", shape=[1, 1, 4]),
            SimpleNamespace(name="logits", shape=[1, 1, 1]),
        ],
        get_modelmeta=lambda: SimpleNamespace(custom_metadata_map={}),
    )
    detector = detr_detector.DetrBoxDetector(
        session, DetectorConfig(polygon, 3840, 1080)
    )
    detector.origins = [(3200, 0)]
    detector._read_rect = (3200, 0, 3760, 560)
    monkeypatch.setattr(detr_detector, "tile_origins", lambda _: [(3200, 0)])
    monkeypatch.setattr(detr_detector, "TOP_K", 1)
    monkeypatch.setattr(detector, "_run_tile", lambda _: [None, None])
    monkeypatch.setattr(
        detr_detector, "decode", lambda *args: [(427, 58, 0.95, 8), (427, 80, 0.7, 7)]
    )
    frame = DetectorFrame(np.zeros((1080, 3840, 3), np.uint8), 0, 0.0)
    expected = [(3627, 80, 0.7, 7)]
    assert detector.detect(frame) == expected
    assert detector.detect_near_first(frame, (3627, 58)) == expected


def test_framer_ignores_timestamp_rows_in_existing_b_and_near_artifact():
    artifact = {
        "src_w": 7680,
        "src_h": 2160,
        "n_frames": 2,
        "fps": 20,
        "candidate_sources": ["B", "Near"],
        "people": {"0": [], "1": []},
        "raw_candidate_frames": {
            "0": [
                [7254, 117, 0.95, 8, 0],
                [7254, 170, 0.7, 8, 0],
                [7080, 100, 0.94, 7, 1],
                [7080, 171, 0.64, 7, 1],
            ],
            "1": [],
        },
    }
    observations, near, *_ = _observations(
        artifact, {"polygon": [[0, 0], [7680, 0], [7680, 2160]]}, ClipFramerSettings()
    )
    assert len(observations["balls"][0]) == 1
    assert np.isclose(observations["balls"][0][0][1] * 2160, 170)
    assert near["0"] == [[7080, 171, 0.64]]


def test_the_path_is_chosen_from_the_best_twelve_finds_unless_more_are_asked_for():
    rows = [[1000.0 + 50 * k, 900.0, 0.9 - k / 100] for k in range(30)]
    artifact = {
        "src_w": 7680,
        "src_h": 2160,
        "n_frames": 16,
        "fps": 20.0,
        "frames": {"0": rows, "8": rows[:5]},
        "people": {"0": [], "8": []},
    }
    field = {"polygon": [[0, 0], [7680, 0], [7680, 2160]]}
    for settings, n in (({}, 12), ({"select_framer_finds": 24}, 24)):
        seen, *_ = _observations(artifact, field, ClipFramerSettings(**settings))
        assert [len(b) for b in seen["balls"]] == [n, 5]
