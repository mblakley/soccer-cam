"""Keep J2's pinned detections separate from its game-specific selector replay."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from training.cli import replay_half
from training.cli.stage_half_clips import sha256_file


def write_json(path: Path, value: dict) -> str:
    path.write_text(json.dumps(value))
    return sha256_file(path)


@pytest.fixture
def half(tmp_path, monkeypatch):
    staged = tmp_path / "staged"
    detected = tmp_path / "detected"
    code = tmp_path / "code"
    for directory in (staged, detected, code):
        directory.mkdir()
    gid = "heat__2026.01.01_vs_X_away"
    stem = f"{gid}__h1"
    revision = "a" * 40
    (code / "REVISION").write_text(revision)
    (staged / f"{stem}.mp4").write_bytes(b"clip")
    (staged / "B.onnx").write_bytes(b"model")
    (tmp_path / "fold.npz").write_bytes(b"fold")
    onnx_sha = sha256_file(staged / "B.onnx")
    monkeypatch.setattr(replay_half, "DETECTOR_SHA", onnx_sha)
    grid = {"g_offset": 0, "n_frames": 200, "play": [0, 199]}
    receipt = {
        "experiment": "EXP-BALL-82 J2",
        "stage": "ball_detect",
        "code_sha": revision,
        "gpu": "expected GPU",
        "game_id": gid,
        "half": stem,
        "grid": {**grid, "stride": 4},
        "inputs": {
            "game_json": write_json(
                staged / "game.json", {"game_id": gid, "video_rotation": 0}
            ),
            "gate_clip": write_json(
                staged / f"{stem}.json", {**grid, "game_id": gid, "half": 1}
            ),
            "sources_json": write_json(staged / "sources.json", {"game_id": gid}),
            "onnx": onnx_sha,
            "clip": sha256_file(staged / f"{stem}.mp4"),
        },
        "outputs": {
            "field_polygon.json": write_json(
                detected / "field_polygon.json", {"polygon": []}
            ),
            "detections.json": write_json(
                detected / "detections.json",
                {
                    "stride": 4,
                    "n_frames": 200,
                    "frames": {str(n): [] for n in range(0, 200, 4)},
                },
            ),
        },
    }
    write_json(detected / "produced_on.json", receipt)
    return SimpleNamespace(
        staged=staged,
        detected=detected,
        out=tmp_path / "out",
        chain_code=code,
        expect_revision=revision,
        expect_gpu="expected GPU",
        python="python",
        selector=tmp_path / "fold.npz",
        selector_sha=sha256_file(tmp_path / "fold.npz"),
    )


def test_replay_publishes_only_after_bound_chain(half, monkeypatch):
    def run(cmd, *, cwd, env, check):
        assert cwd == half.chain_code and check
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        assert cmd[-4:] == ["--start-at", "ball_select", "--stop-after", "plan_camera"]
        selector = Path(cmd[cmd.index("--selector-npz") + 1])
        assert selector.read_bytes() == b"fold"
        work = selector.parent
        for name in ("trajectory.json", "camera_path.json"):
            write_json(work / name, {"name": name})

    monkeypatch.setattr(replay_half.subprocess, "run", run)
    replay_half.replay(half)
    receipt = replay_half.read_json(half.out / "produced_on.json")
    assert receipt["stage"] == "plan_camera"
    assert receipt["inputs"]["selector"] == half.selector_sha
    assert receipt["inputs"]["detection_producer"] == sha256_file(
        half.detected / "produced_on.json"
    )
    assert set(receipt["outputs"]) == set(replay_half.REPLAY_OUTPUTS)
    for name, sha in receipt["outputs"].items():
        assert sha256_file(half.out / name) == sha


@pytest.mark.parametrize("bad_input", ["selector", "detections", "gpu"])
def test_replay_refuses_wrong_inputs(half, bad_input):
    if bad_input == "selector":
        half.selector_sha = "0" * 64
    elif bad_input == "detections":
        (half.detected / "detections.json").write_bytes(b"changed")
    else:
        half.expect_gpu = "other GPU"
    with pytest.raises(SystemExit):
        replay_half.replay(half)
    assert not half.out.exists()
