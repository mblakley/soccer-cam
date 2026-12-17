"""B half runs on game.json's axis: phase, segment choice and global keys."""

import json

import pytest

from training.cli import b_segment_detect as bs


@pytest.mark.parametrize(
    ("offset", "stride"), [(0, 16), (5900, 16), (5917, 16), (123, 4)]
)
def test_sample_phase_lands_on_the_global_grid(offset, stride):
    phase = bs.sample_phase(offset, stride)
    assert 0 <= phase < stride
    assert (offset + phase) % stride == 0


def test_segments_and_global_keys():
    meta = {
        "segments": [
            {"seg": "a", "global_offset": 0, "frames": 100},
            {"seg": "b", "global_offset": 100, "frames": 100},
            {"seg": "c", "global_offset": 200, "frames": 100},
        ]
    }
    assert [s["seg"] for s in bs.segments_of(meta, 150, 210)] == ["b", "c"]
    got = bs.to_global({"0": [[1, 2, 0.9, 10]], "48": [[3, 4, 0.8, 9]]}, 200, 150, 210)
    assert got == {"200": [[1, 2, 0.9, 10]]}


def test_rotated_games_are_refused(tmp_path, monkeypatch):
    home = tmp_path / "game"
    home.mkdir()
    (home / "game.json").write_text(
        json.dumps({"video_rotation": -180, "segments": []})
    )
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps([{"game_id": "g", "path": str(home)}]))
    model = tmp_path / "B.onnx"
    model.write_bytes(b"x")
    sha = bs.sha256_file(model)
    with pytest.raises(SystemExit, match="rotated"):
        bs.main(
            [
                "--registry",
                str(reg),
                "--game",
                "g",
                "--half",
                "1",
                "--model",
                str(model),
                "--model-sha256",
                sha,
                "--out",
                "G:/never-created/o",
                "--work",
                "G:/never-created/w",
            ]
        )


def test_model_pin_is_checked(tmp_path):
    model = tmp_path / "B.onnx"
    model.write_bytes(b"x")
    with pytest.raises(SystemExit, match="pinned"):
        bs.main(
            [
                "--registry",
                "r",
                "--game",
                "g",
                "--half",
                "1",
                "--model",
                str(model),
                "--model-sha256",
                "0" * 64,
                "--out",
                "G:/never-created/o",
                "--work",
                "G:/never-created/w",
            ]
        )


def test_half_range_by_phase_name():
    meta = {
        "segments": [{"seg": "a", "global_offset": 0, "frames": 1000}],
        "game_state": [
            {"phase": "second_half", "start": ["a", 600], "end": ["a", 900]}
        ],
    }
    assert bs.half_range(meta, 2) == (600, 900)
    with pytest.raises(SystemExit, match="first_half"):
        bs.half_range(meta, 1)


def test_segment_starting_on_the_last_frame_is_kept():
    meta = {
        "segments": [
            {"seg": "a", "global_offset": 0, "frames": 100},
            {"seg": "b", "global_offset": 100, "frames": 100},
        ]
    }
    assert [s["seg"] for s in bs.segments_of(meta, 50, 100)] == ["a", "b"]
