"""Exercise the opt-in recovery through the service's selector and camera planner."""

import json

import numpy as np
import pytest

from video_grouper.inference.continuity_recovery import FlightEvidence, _tagged_rows
from video_grouper.pipeline.steps.ball_select import (
    BallSelectStepConfig,
    _run_selection,
)
from video_grouper.pipeline.steps.plan_camera import PlanCameraStepConfig, _plan


@pytest.fixture
def inputs(tmp_path):
    polygon = tmp_path / "field.json"
    polygon.write_text(
        json.dumps(
            {
                "polygon": [
                    [230, 950],
                    [510, 950],
                    [940, 950],
                    [1400, 950],
                    [1740, 950],
                    [1640, 300],
                    [1330, 300],
                    [940, 300],
                    [580, 300],
                    [270, 300],
                ],
            }
        ),
        encoding="utf-8",
    )
    # Detector reads every four frames. A weaker response on the opposite side
    # is already there before the selected hypothesis abruptly switches to it.
    frames = {str(frame): [] for frame in range(0, 116, 4)}
    for frame, x in ((0, 450), (4, 455), (8, 460), (12, 456)):
        frames[str(frame)] = [[x, 560, 0.80, 4.0]]
    frames["12"].append([1200, 560, 0.15, 4.0])
    for frame in (16, 20, 24, 28, 32, 36, 40):
        frames[str(frame)] = [[1200, 560, 0.15, 4.0]]
    for frame in range(44, 116, 4):
        frames[str(frame)] = [[1200, 560, 0.80, 4.0]]
    return polygon, {
        "schema": "candidates/2",
        "src_w": 1920,
        "src_h": 1080,
        "fps": 20.0,
        "n_frames": 116,
        "frames": frames,
    }


def _select(art, polygon, output, *, enabled):
    _run_selection(
        art,
        str(polygon),
        str(output),
        BallSelectStepConfig(select_continuity_recovery=enabled),
    )


def _camera(trajectory, polygon, output, *, recovery=None):
    _plan(
        str(trajectory),
        str(polygon),
        str(output),
        1920,
        1080,
        20.0,
        PlanCameraStepConfig(),
        recovery_path=str(recovery) if recovery else None,
    )
    return json.loads(output.read_text(encoding="utf-8"))


def test_unsupported_transfer_holds_source_without_changing_trajectory(
    tmp_path, inputs
):
    polygon, art = inputs
    trajectory = tmp_path / "trajectory.json"
    recovery = tmp_path / "camera-recovery.json"
    camera = tmp_path / "camera-path.json"
    _select(art, polygon, trajectory, enabled=False)
    assert not recovery.exists()
    original = trajectory.read_bytes()
    baseline = _camera(trajectory, polygon, camera)

    _select(art, polygon, trajectory, enabled=True)
    assert trajectory.read_bytes() == original
    result = json.loads(recovery.read_text(encoding="utf-8"))
    (span,) = result["spans"]
    assert span["start"] == 13
    assert span["end"] == 72
    assert span["anchor"] == [455.5, 560.0]
    (event,) = result["evidence"]["held_transfers"]
    assert event["backward_witnesses"] >= 2
    assert event["already_separate"]

    guarded = _camera(trajectory, polygon, camera, recovery=recovery)
    assert guarded["frames"][:13] == baseline["frames"][:13]
    assert guarded["frames"][58][0] < 470 < 850 < baseline["frames"][58][0]
    assert guarded["frames"][58][2] > baseline["frames"][58][2]
    assert guarded["frames"][-1][0] > 1100  # bounded hold permits reacquisition


def test_ordered_flight_witnesses_allow_transfer(tmp_path, inputs):
    polygon, art = inputs
    # Real movement across the field is visible in raw detections below the
    # selector's acceptance threshold during the gap.
    for frame, x in (
        (16, 550),
        (20, 645),
        (24, 730),
        (28, 825),
        (32, 920),
        (36, 1015),
        (40, 1110),
    ):
        art["frames"][str(frame)] = [[x, 560, 0.15, 4.0]]
    trajectory = tmp_path / "trajectory.json"
    _select(art, polygon, trajectory, enabled=True)
    recovery = tmp_path / "camera-recovery.json"
    result = json.loads(recovery.read_text(encoding="utf-8"))
    assert result["spans"] == []
    assert result["evidence"]["chained_transfers"][0]["flight_witnesses"]
    camera = tmp_path / "camera-path.json"
    assert _camera(trajectory, polygon, camera, recovery=recovery) == _camera(
        trajectory, polygon, camera
    )


def test_two_short_unsupported_legs_into_stationary_response_are_guarded(
    tmp_path, inputs
):
    polygon, art = inputs
    for frame in range(16, 44, 4):
        art["frames"][str(frame)] = []
    art["frames"]["28"] = [[750, 560, 0.80, 4.0]]
    trajectory = tmp_path / "trajectory.json"
    _select(art, polygon, trajectory, enabled=True)
    result = json.loads((tmp_path / "camera-recovery.json").read_text(encoding="utf-8"))
    assert result["evidence"]["held_transfers"] == []
    (chain,) = result["evidence"]["chained_transfers"]
    assert chain["reason"] == "weak chained transfer into a stationary response"
    assert [(leg[0], leg[1]) for leg in chain["legs"]] == [(12, 28), (28, 44)]
    assert result["spans"] == [{"start": 13, "end": 72, "anchor": [455.5, 560.0]}]


def test_opposing_trace_needs_independent_declared_detectors():
    frames = np.array([0, 4, 8])
    rows = [
        [[1245, 540, 0.70, 6, 0]],
        [[1222, 540, 0.70, 6, 0]],
        [[1200, 540, 0.75, 6, 0], [1200, 540, 0.71, 6, 1]],
    ]
    source, destination = (330, 540), (1200, 540)
    for sources, supported in (
        (None, False),
        (["B"], False),
        (["B", "b"], False),
        (["B", "Near"], True),
    ):
        evidence = FlightEvidence(
            frames, frames / 20, _tagged_rows(rows, sources), (1920, 1080)
        )
        assert bool(evidence.independent_incoming(2, source, destination)) is supported


def test_changed_selection_rejects_stale_camera_hints(tmp_path, inputs):
    polygon, art = inputs
    trajectory = tmp_path / "trajectory.json"
    recovery = tmp_path / "camera-recovery.json"
    camera = tmp_path / "camera-path.json"
    _select(art, polygon, trajectory, enabled=True)
    trajectory.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="camera recovery hints do not match"):
        _camera(trajectory, polygon, camera, recovery=recovery)
    assert not camera.exists()
