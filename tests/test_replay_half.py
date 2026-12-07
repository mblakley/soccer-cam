"""J2 replays and scores a game with one approved selector and GPU."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from training.cli import j2_manifest as jm
from training.cli import render_gate, replay_half
from training.cli.stage_half_clips import sha256_file


def write_json(path: Path, value: dict) -> str:
    path.write_text(json.dumps(value))
    return sha256_file(path)


def make_manifest(tmp_path):
    games = {}
    for gid in jm.DECIDING_GAMES:
        name = jm.selector_filename(gid, "window_ko")
        selector = tmp_path / name
        selector.write_bytes(name.encode())
        games[gid] = {
            "gpu": jm.GPU_3060 if gid == jm.FAIRPORT_0530 else jm.GPU_4070,
            "selector": name,
            "selector_sha256": sha256_file(selector),
            "training_games": sorted(set(jm.TRAINING_ALLOWLIST) - {gid}),
        }
    data = {"experiment": jm.EXPERIMENT, "recipe": "window_ko", "games": games}
    path = tmp_path / "approval.json"
    write_json(path, data)
    return path, data


@pytest.fixture
def game(tmp_path, monkeypatch):
    staged = tmp_path / "staged"
    detected = tmp_path / "detected"
    code = tmp_path / "code"
    for directory in (staged, detected, code):
        directory.mkdir()
    gid = jm.FAIRPORT_0530
    revision = jm.CHAIN_REVISION
    (code / "REVISION").write_text(revision)
    (staged / "B.onnx").write_bytes(b"model")
    onnx_sha = sha256_file(staged / "B.onnx")
    monkeypatch.setattr(replay_half, "DETECTOR_SHA", onnx_sha)
    monkeypatch.setattr(jm, "DETECTOR_SHA", onnx_sha)

    manifest, approval = make_manifest(tmp_path)
    game = {
        "game_id": gid,
        "video_rotation": 0,
        "segments": [
            {"seg": "first", "global_offset": 0, "frames": 200, "w": 7680, "h": 2160},
            {
                "seg": "second",
                "global_offset": 200,
                "frames": 200,
                "w": 7680,
                "h": 2160,
            },
        ],
        "game_state": [
            {
                "phase": "first_half",
                "start": ["first", 0],
                "end": ["first", 199],
                "source": "human",
            },
            {
                "phase": "second_half",
                "start": ["second", 0],
                "end": ["second", 199],
                "source": "human",
            },
        ],
        "field_polygon": [[400, 1250], [7300, 1250], [5600, 450], [2100, 450]],
    }
    game_sha = write_json(staged / "game.json", game)
    sources_sha = write_json(staged / "sources.json", {"game_id": gid})
    for gpu in (jm.GPU_3060, jm.GPU_4070):
        for clip_meta in render_gate.half_clip_metas(game):
            stem = f"{gid}__h{clip_meta['half']}"
            half_dir = detected / gpu / stem
            half_dir.mkdir(parents=True)
            clip = staged / f"{stem}.mp4"
            clip.write_bytes(b"clip")
            sidecar_sha = write_json(staged / f"{stem}.json", clip_meta)
            receipt = {
                "experiment": jm.EXPERIMENT,
                "stage": "ball_detect",
                "code_sha": revision,
                "gpu": gpu,
                "game_id": gid,
                "half": stem,
                "grid": {
                    key: clip_meta[key] for key in ("g_offset", "n_frames", "play")
                }
                | {"stride": 4},
                "inputs": {
                    "game_json": game_sha,
                    "gate_clip": sidecar_sha,
                    "sources_json": sources_sha,
                    "onnx": onnx_sha,
                    "clip": sha256_file(clip),
                },
                "outputs": {
                    "field_polygon.json": write_json(
                        half_dir / "field_polygon.json", {}
                    ),
                    "detections.json": write_json(
                        half_dir / "detections.json",
                        {
                            "stride": 4,
                            "n_frames": 200,
                            "frames": {str(n): [] for n in range(0, 200, 4)},
                        },
                    ),
                },
            }
            write_json(half_dir / "produced_on.json", receipt)
    return SimpleNamespace(
        staged=staged,
        detected=detected,
        out=tmp_path / "out",
        chain_code=code,
        manifest=manifest,
        manifest_sha=sha256_file(manifest),
        approval=approval,
        python="python",
        gid=gid,
    )


@pytest.fixture
def cpu_replays(game, monkeypatch):
    called = []

    def run(cmd, *, cwd, env, check):
        assert cwd == game.chain_code and check
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        assert cmd[-4:] == ["--start-at", "ball_select", "--stop-after", "plan_camera"]
        selector = Path(cmd[cmd.index("--selector-npz") + 1])
        assert (
            selector.read_bytes().decode()
            == game.approval["games"][game.gid]["selector"]
        )
        work = Path(cmd[cmd.index("--work-dir") + 1])
        called.append(work.name)
        write_json(work / "trajectory.json", {})
        write_json(work / "camera_path.json", {"frames": [[3840, 900, 60]]})

    monkeypatch.setattr(replay_half.subprocess, "run", run)
    return called


@pytest.mark.parametrize("gpu", [jm.GPU_3060, jm.GPU_4070])
def test_replays_both_halves_using_one_approved_pin(game, cpu_replays, gpu):
    game.approval["games"][game.gid]["gpu"] = gpu
    game.manifest_sha = write_json(game.manifest, game.approval)
    replay_half.replay(game)
    pin = jm.load_pins(game.manifest, game.manifest_sha)[game.gid]
    assert cpu_replays == list(pin.stems())
    for stem in pin.stems():
        out = game.out / gpu / game.gid / stem
        receipt = jm.read_json(out / "produced_on.json")
        assert receipt["stage"] == "plan_camera"
        assert receipt["inputs"]["selector"] == pin.selector_sha
        assert receipt["inputs"]["approval_manifest"] == game.manifest_sha
        assert receipt["inputs"]["detection_producer"] == sha256_file(
            game.detected / gpu / stem / "produced_on.json"
        )
        assert set(receipt["outputs"]) == set(jm.REPLAY_OUTPUTS)
        for name, sha in receipt["outputs"].items():
            assert sha256_file(out / name) == sha


@pytest.mark.parametrize(
    "issue",
    [
        "manifest",
        "training games",
        "wrong fold",
        "selector",
        "missing half",
        "mixed GPU",
    ],
)
def test_replay_refuses_unapproved_game_before_replay(game, cpu_replays, issue):
    entry = game.approval["games"][game.gid]
    if issue == "manifest":
        game.manifest_sha = "0" * 64
    elif issue == "training games":
        entry["training_games"].append(game.gid)
        game.manifest_sha = write_json(game.manifest, game.approval)
    elif issue == "wrong fold":
        entry["selector"] = "selector_humanonly_B.npz"
        game.manifest_sha = write_json(game.manifest, game.approval)
    elif issue == "selector":
        (game.manifest.parent / entry["selector"]).write_bytes(b"another selector")
    elif issue == "missing half":
        (game.detected / jm.GPU_3060 / f"{game.gid}__h2" / "produced_on.json").unlink()
    else:
        half = game.detected / jm.GPU_3060 / f"{game.gid}__h2" / "produced_on.json"
        rec = jm.read_json(half)
        rec["gpu"] = jm.GPU_4070
        write_json(half, rec)
    with pytest.raises(SystemExit):
        replay_half.replay(game)
    assert not cpu_replays
    assert not (game.out / jm.GPU_3060 / game.gid).exists()


def test_score_j2_uses_game_pair_and_refuses_second_halfs_wrong_selector(
    game,
    cpu_replays,
    tmp_path,
    monkeypatch,
    capsys,
):
    replay_half.replay(game)
    truth_record = {
        "scorable_rows": 2,
        "truth_manifest_sha256": "m",
        "truth_labels_sha256": "l",
    }
    labels = [
        {"frame_idx": n, "action": "ball", "x": 3840.0, "y": 900.0} for n in (2, 201)
    ]
    monkeypatch.setattr(
        render_gate,
        "read_truth_set",
        lambda *_a, **_k: (labels, truth_record, {"frames": labels}),
    )
    score = SimpleNamespace(
        game_dir=game.staged,
        truth_dir=tmp_path / "truth",
        min_labels=2,
        replay_root=game.out,
        manifest=game.manifest,
        manifest_sha=game.manifest_sha,
        out=tmp_path / "score.json",
    )
    render_gate.cmd_score_j2(score)
    assert (
        jm.read_json(score.out)["inputs"]["approval_manifest_sha256"]
        == game.manifest_sha
    )
    assert jm.read_json(score.out)["scored"] == 2

    receipt = game.out / jm.GPU_3060 / game.gid / f"{game.gid}__h2" / "produced_on.json"
    record = jm.read_json(receipt)
    record["inputs"]["selector"] = "0" * 64
    write_json(receipt, record)
    with pytest.raises(SystemExit):
        render_gate.cmd_score_j2(score)
    assert "approved manifest, selector and game.json" in capsys.readouterr().out
