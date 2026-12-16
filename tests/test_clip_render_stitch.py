import json

import pytest

from training.cli.clip_render_stitch import SOURCE_BOUND_SCHEMA, load_stitch


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004
    yield None


def _profile(tmp_path):
    game = {
        "camera": "reolink",
        "video_rotation": 0,
        "game_id": "native-game",
        "segments": [
            {"seg": name, "global_offset": first, "frames": 10, "w": 7680, "h": 2160}
            for name, first in (("first", 0), ("later", 10))
        ],
        "game_state": [
            {"phase": "first_half", "start": ["first", 0], "end": ["later", 10]}
        ],
    }
    profile = {
        "schema": SOURCE_BOUND_SCHEMA,
        "game_id": game["game_id"],
        "game_sha256": "a" * 64,
        "source_size": [7680, 2160],
        "decision": "applied",
        "evidence": {
            "summary": "reviewed",
            "sha256": "b" * 64,
            "active_range": [0, 20],
        },
        "windows": [
            {
                "start": 2,
                "end": 8,
                "map": {
                    "seam_x": 3838.5,
                    "half_width": 78,
                    "join_width": 3,
                    "rows": [105, 255],
                    "edge_taper": [16, 16],
                    "right_minus_left_px": [[105, 11, -6], [254, 13, -4]],
                },
            }
        ],
    }
    return game, profile, tmp_path / "profile.json"


def test_stitch_profile_checks_presented_original_bytes(tmp_path):
    from hashlib import sha256

    game, profile, path = _profile(tmp_path)
    clips = {"first.mp4": b"original first", "later.mp4": b"original later"}
    for name, payload in clips.items():
        (tmp_path / name).write_bytes(payload)
    profile["source_sha256"] = {
        name: sha256(data).hexdigest() for name, data in clips.items()
    }
    path.write_text(json.dumps(profile), encoding="utf-8")
    options = {
        "game": game,
        "game_sha256": profile["game_sha256"],
        "segments_dir": tmp_path,
        "start": 0,
        "end": 20,
    }
    load_stitch(path, **options)
    (tmp_path / "later.mp4").write_bytes(b"replaced later")
    with pytest.raises(ValueError, match="source SHA-256 mismatch for later.mp4"):
        load_stitch(path, **options)


def test_stitch_profile_accepts_verified_source_digest_for_slice(tmp_path):
    game, profile, path = _profile(tmp_path)
    profile["source_sha256"] = {"first.mp4": "c" * 64, "later.mp4": "d" * 64}
    path.write_text(json.dumps(profile), encoding="utf-8")
    load_stitch(
        path,
        game=game,
        game_sha256=profile["game_sha256"],
        start=2,
        end=8,
        verified_source_sha256={"first.mp4": "c" * 64},
    )


def test_archived_stitch_profile_replays_without_segment_digests(tmp_path):
    game, profile, path = _profile(tmp_path)
    profile["schema"] = "camera-stitch-profile/1"
    path.write_text(json.dumps(profile), encoding="utf-8")
    load_stitch(path, game=game, game_sha256=profile["game_sha256"], start=0, end=20)
