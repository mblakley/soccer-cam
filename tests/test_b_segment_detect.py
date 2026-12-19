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


def test_only_a_discarded_last_frame_may_be_missing():
    ok = [(0, False), (20, False), (10, False), (30, True)]
    assert bs.tail_discarded(ok, 4)
    assert not bs.tail_discarded(ok, 5)
    assert not bs.tail_discarded([(0, True), (10, False)], 2)
    assert not bs.tail_discarded([(0, True), (10, True)], 2)
    assert not bs.tail_discarded([(0, False), (10, False)], 2)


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


def _evidence_artifact():
    return {
        "candidate_sources": ["B", "Near"],
        "frames": {"0": [[1, 2, 0.9, 10, 0]], "16": [[5, 6, 0.7, 11, 1]]},
        "raw_candidate_frames": {
            "0": [[1, 2, 0.9, 10, 0], [7, 8, 0.4, None, 1]],
            "16": [[3, 4, 0.2, 9, 0], [5, 6, 0.7, None, 1]],
        },
        "people": {"0": [[0, 0, 10, 30, 0.8]], "16": []},
    }


def test_evidence_is_split_by_source_and_keyed_globally():
    got = bs.split_evidence(_evidence_artifact(), 100, 0, 10_000)
    assert got["frames"] == {"100": [[1, 2, 0.9, 10]], "116": [[3, 4, 0.2, 9]]}
    assert got["near_frames"] == {"100": [[7, 8, 0.4]], "116": [[5, 6, 0.7]]}
    assert got["routed_frames"]["116"] == [[5, 6, 0.7, 11, 1]]
    assert got["people"] == {"100": [[0, 0, 10, 30, 0.8]], "116": []}
    # The play window applies to every part.
    assert set(bs.split_evidence(_evidence_artifact(), 100, 110, 200)["people"]) == {
        "116"
    }


def test_evidence_missing_or_partial_stops_the_run():
    art = _evidence_artifact()
    del art["people"]
    with pytest.raises(SystemExit, match="no Near or person rows"):
        bs.split_evidence(art, 0, 0, 100)
    art = _evidence_artifact()
    del art["people"]["16"]
    with pytest.raises(SystemExit, match="same samples"):
        bs.split_evidence(art, 0, 0, 100)
    art = _evidence_artifact()
    art["raw_candidate_frames"]["0"].append([1, 1, 0.5, None, 2])
    with pytest.raises(SystemExit, match="unknown source"):
        bs.split_evidence(art, 0, 0, 100)


def test_evidence_models_go_together_and_are_pinned(tmp_path):
    model = tmp_path / "B.onnx"
    model.write_bytes(b"x")
    near = tmp_path / "near.onnx"
    near.write_bytes(b"n")
    base = [
        "--registry", "r", "--game", "g", "--half", "1", "--model", str(model),
        "--model-sha256", bs.sha256_file(model), "--out", "G:/never-created/o",
        "--work", "G:/never-created/w",
    ]  # fmt: skip
    with pytest.raises(SystemExit, match="go together"):
        bs.main([*base, "--near-model", str(near), "--near-sha256", "0" * 64])
    with pytest.raises(SystemExit, match="near model sha256"):
        bs.main(
            [
                *base,
                "--near-model",
                str(near),
                "--near-sha256",
                "0" * 64,
                "--person-model",
                str(near),
                "--person-sha256",
                "0" * 64,
            ]  # fmt: skip
        )
