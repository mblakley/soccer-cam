"""Exercise the opt-in recovery through the service's selector and camera planner."""

import json

import numpy as np
import pytest

from video_grouper.inference import continuity_recovery, experiment_framer
from video_grouper.inference.continuity_recovery import FlightEvidence, _tagged_rows
from video_grouper.inference.field_size import FieldSize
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


@pytest.mark.parametrize(
    "scenario", ["sideline", "ordered_flight", "in_play_restart", "stale_reacquisition"]
)
def test_player_context_changes_only_camera_targets_for_an_unwitnessed_transfer(
    monkeypatch, inputs, scenario
):
    polygon_file, art = inputs
    width, height = art["src_w"], art["src_h"]
    field = np.array(json.loads(polygon_file.read_text())["polygon"]) / [width, height]
    stale = scenario == "stale_reacquisition"
    end = 164 if stale else 116
    frames = np.arange(0, end, 4)
    destination_y = 560.0 if scenario == "in_play_restart" else 240.0

    def in_flight(x):
        return 560.0 + (destination_y - 560.0) * (x - 460.0) / (1200.0 - 460.0)

    balls = []
    track_xy = np.full((len(frames), 2), np.nan)
    confidence = np.zeros(len(frames))
    for i, frame in enumerate(frames):
        rows = []
        returning = frame in {100, 156, 160} if stale else frame >= 100
        if frame <= 12 or returning:
            track_xy[i] = [460.0, 560.0]
        elif 44 <= frame < 100:
            movement = (frame - 44) / 2 if scenario == "in_play_restart" else 0.0
            track_xy[i] = [1200.0 + movement, destination_y]
        if np.isfinite(track_xy[i]).all():
            confidence[i] = 1.0
            rows.append([*track_xy[i], 0.8])
        if 8 <= frame < 44:
            rows.append([1200.0, destination_y, 0.08])
        if frame == 16:
            rows.append([650.0, in_flight(650.0), 0.16])
        if frame == 24:
            rows.append([960.0, in_flight(960.0), 0.16])
        if scenario == "ordered_flight" and frame == 36:
            rows.append([1060.0, in_flight(1060.0), 0.16])
        balls.append([[x / width, y / height, p, 4.0, 0.0] for x, y, p in rows])

    obs = {
        "width": width,
        "height": height,
        "field": field,
        "frames": frames,
        "times": frames / 20.0,
        "balls": balls,
        "player_boxes": [[] for _ in frames],
    }
    monkeypatch.setattr(
        experiment_framer,
        "ball_series",
        lambda *_args: (track_xy.copy(), confidence.copy()),
    )
    cfg = experiment_framer.TrackConfig(angular_link=True, great_circle=True)

    def plan():
        return experiment_framer.plan_clip(
            obs,
            {},
            0,
            end,
            field_size=FieldSize(95.0, 60.0, "prior:11v11"),
            hybrid=False,
            track_cfg=cfg,
            recover_camera_track=True,
        )

    camera, diag, tracked = plan()
    actual_recover = continuity_recovery.recover_track

    def stock_context(*args, **kwargs):
        xy, conf, details = actual_recover(*args, **kwargs)
        return xy, conf, {**details, "camera_context_holds": []}

    monkeypatch.setattr(continuity_recovery, "recover_track", stock_context)
    control, _, control_track = plan()
    assert tracked == control_track
    holds = diag["camera_track_recovery"]["camera_context_holds"]
    if scenario in {"ordered_flight", "in_play_restart"}:
        assert not holds
        assert camera == control
    else:
        (hold,) = holds
        assert hold["departure_frame"] == 12
        assert hold["destination_frame"] == 44
        assert hold["origin_frame"] <= 12
        assert hold["end_exclusive"] == (160 if stale else 104)
        assert camera[65][0] < control[65][0] - 200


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
