import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from training.cli import ball_track_replay


def _inputs():
    candidates = {
        "schema": "candidates/2",
        "src_w": 640,
        "src_h": 180,
        "frames": {
            "0": [[200, 50, 0.7]],
            "4": [[104, 80, 0.7], [113, 87, 0.99]],
            "8": [[108, 80, 0.6]],
            "12": [[300, 50, 0.8]],
        },
    }
    track = {
        "frames": [100, 104, 108, 112],
        "ball_xy": [[200, 50], [400, 50], [450, 50], [300, 50]],
        "confidence": [0.5, 1, 1, 1],
        "source": "fixture",
    }
    labels = [
        {"frame_idx": 103, "source": "human", "action": "ball", "x": 103, "y": 80},
        {
            "frame_idx": 104,
            "source": "human",
            "action": "none",
            "distractors": [[113, 87]],
        },
        {"frame_idx": 108, "source": "human", "action": "ball", "x": 108, "y": 80},
        {"frame_idx": 111, "source": "human", "action": "ball", "x": 111, "y": 80},
    ]
    clock = {
        "time_base": [1, 1000],
        "frames": [
            {"g": frame, "pts": pts}
            for frame, pts in [(103, 105), (104, 205), (108, 449), (111, 603)]
        ],
    }
    args = SimpleNamespace(
        candidate_offset=100,
        native_track=True,
        anchor=[103, 111],
        check=[108],
        distractor_frame=[104],
        fps=None,
        corridor_px=25,
        distractor_px=6,
        max_link_s=0.45,
    )
    return candidates, track, labels, clock, args


def test_replay_respects_off_grid_clicks_and_read_only_holdout():
    candidates, track, labels, clock, args = _inputs()
    result = ball_track_replay.replay(candidates, track, labels, clock, args)
    assert result["frames"] == [100, 103, 104, 108, 111, 112]
    assert result["ball_xy"] == [
        [200, 50],
        [103, 80],
        [104, 80],
        [108, 80],
        [111, 80],
        [300, 50],
    ]
    assert result["confidence"][0] == 0.5
    assert result["source"] == "fixture"
    assert result["replay"]["held_out_checks"][0]["replay_error_px"] == 0
    labels[2]["x"] = 120
    changed_reference = ball_track_replay.replay(candidates, track, labels, clock, args)
    assert changed_reference["ball_xy"] == result["ball_xy"]
    assert changed_reference["replay"]["held_out_checks"][0]["replay_error_px"] == 12


def test_required_clock_and_holdout_are_validated():
    candidates, track, labels, clock, args = _inputs()
    args.check = [103]
    with pytest.raises(ValueError, match="separate from all corrections"):
        ball_track_replay.replay(candidates, track, labels, clock, args)
    args.check = []
    clock["frames"].pop(0)
    with pytest.raises(ValueError, match="does not cover"):
        ball_track_replay.replay(candidates, track, labels, clock, args)


def test_service_replay_rejects_mixed_coordinate_spaces():
    candidates, track, labels, clock, args = _inputs()
    args.native_track = False
    with pytest.raises(ValueError, match="before passing --native-track"):
        ball_track_replay.replay(candidates, track, labels, clock, args)
    args.native_track = True
    with pytest.raises(ValueError, match="mapped back to native source pixels"):
        ball_track_replay.replay(
            candidates, track | {"coordinate_space": "stabilized"}, labels, clock, args
        )


def test_no_unsupported_bridge_and_rescan_is_attributed():
    candidates, track, labels, clock, args = _inputs()
    candidates["frames"]["8"] = []
    result = ball_track_replay.replay(candidates, track, labels, clock, args)
    assert result["ball_xy"] == [
        [200, 50],
        [103, 80],
        [104, 80],
        None,
        [111, 80],
        [300, 50],
    ]
    assert result["confidence"][3] == 0
    assert result["replay"]["frames"][2]["evidence"] == "no_local_candidate"
    rescan = {
        "schema": "candidates/2",
        "src_w": 640,
        "src_h": 180,
        "frames": {"108": [[108, 80, 0.6]]},
    }
    result = ball_track_replay.replay(candidates, track, labels, clock, args, rescan)
    assert result["ball_xy"][3] == [108, 80]
    assert result["replay"]["frames"][2]["evidence"] == "rescan_detector"


def test_cli_writes_one_receipt_and_refuses_overwrite(
    tmp_path, monkeypatch, mock_file_system
):
    mock_file_system["exists"].side_effect = lambda path: Path(path).exists()
    candidates, track, labels, clock, _ = _inputs()
    paths = {}
    for name, data in [
        ("candidates", candidates),
        ("track", track),
        ("labels", labels),
        ("clock", clock),
    ]:
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(data), encoding="utf-8")
    output = tmp_path / "local" / "replay.json"
    argv = [str(Path(ball_track_replay.__file__))]
    for name, path in paths.items():
        argv += [f"--{name}", str(path)]
    argv += [
        "--anchor",
        "103",
        "--anchor",
        "111",
        "--candidate-offset",
        "100",
        "--native-track",
        "--distractor-frame",
        "104",
        "--check",
        "108",
        "--output",
        str(output),
    ]
    monkeypatch.setattr("sys.argv", argv)
    ball_track_replay.main()
    original = output.read_bytes()
    assert set(json.loads(original)["replay"]["input_sha256"]) == set(paths)
    with pytest.raises(SystemExit, match="1"):
        ball_track_replay.main()
    assert output.read_bytes() == original
