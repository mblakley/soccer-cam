"""Moments drawn over a game's play by a fixed rule."""

import hashlib
import json

import pytest

from training.experiments.hare import random_moments as rm

GAME = {
    "game_id": "g",
    "segments": [
        {"seg": s, "fps": 20.0, "frames": 40_000, "global_offset": k * 40_000}
        for k, s in enumerate("abc")
    ],
    "game_state": [
        {"phase": "first_half", "start": ["a", 1000], "end": ["b", 10_000]},
        {"phase": "halftime", "start": ["b", 10_000], "end": ["b", 25_000]},
        {"phase": "second_half", "start": ["b", 25_000], "end": ["c", 30_000]},
    ],
}


def test_moments_lie_in_the_play_and_apart_and_never_change(tmp_path):
    got = rm.moments(GAME)
    at = [t for t, *_ in got["moments"]]
    assert len(at) == 100 and at == sorted(at)
    assert all(b - a >= 200 for a, b in zip(at, at[1:], strict=False))
    assert all(any(a <= t < b for a, b in got["play"]) for t in at)
    assert all("abc".index(s) * 40_000 + f == t for t, s, f in got["moments"])
    first = sum(t < got["play"][0][1] for t in at)
    assert 35 < first < 75  # 49,000 of 94,000 frames
    assert rm.moments(GAME) == got
    assert rm.moments(GAME | {"game_id": "h"})["moments"] != got["moments"]


def test_the_list_carries_its_seed_and_checksum(tmp_path):
    (tmp_path / "game.json").write_text(json.dumps(GAME))
    rm.main(["--games", str(tmp_path), "--out", str(tmp_path / "out.json")])
    doc = json.loads((tmp_path / "out.json").read_text())
    text = json.dumps(doc["games"], sort_keys=True, separators=(",", ":"))
    assert doc["games_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert doc["seed"] == rm.SEED and doc["count"] == 100


def test_a_game_without_room_or_halves_is_refused():
    with pytest.raises(SystemExit, match="no room"):
        rm.draw([(0, 1000)], 20.0, 100, "x")
    with pytest.raises(SystemExit, match="no two halves"):
        rm.moments(GAME | {"game_state": GAME["game_state"][:1]})
