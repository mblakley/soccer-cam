"""The swipe set of track mistakes holds jumps no ball can make and the last place before a loss."""

import json

import numpy as np
import pytest

from training.experiments.hare import review_picks

FPS = 20


def seen(t, x):
    return {"frame": t, "xy": [x, 1000.0], "used": True}


def test_jumps_and_losses_are_told_apart():
    track = [seen(0, 100), seen(8, 110), seen(16, 5000), seen(24, 5010)]
    track += [seen(100, 5020), seen(108, 5030)]
    got = review_picks.track_moments(track, FPS, lambda p: 10.0, 10, 1)
    # frames 16 and 24 are closer than two seconds, so only one of them is asked
    assert [(p["t"], p["why"]) for p in got] == [(16, "jumped to")]
    got = review_picks.track_moments(track[3:], FPS, lambda p: 10.0, 10, 1)
    assert [(p["t"], p["why"], p["id"]) for p in got] == [(24, "lost after", "m001")]


def test_half_are_jumps_and_the_draw_is_repeatable():
    track = []
    for i in range(40):  # every 10 s: a jump, then two seconds of nothing
        t, side = i * 200, 5000 * (i % 2)
        track += [seen(t, side), seen(t + 8, side + 2000), seen(t + 160, side + 2000)]
    got = review_picks.track_moments(track, FPS, lambda p: 10.0, 20, 7)
    whys = [p["why"] for p in got]
    assert len(got) == 20 and whys.count("jumped to") == 10
    assert got == review_picks.track_moments(track, FPS, lambda p: 10.0, 20, 7)
    assert all(b["t"] - a["t"] >= 40 for a, b in zip(got, got[1:], strict=False))


def test_the_set_is_written_for_the_page(tmp_path, monkeypatch, mock_file_system):
    segment = {"seg": "a", "global_offset": 0, "frames": 400, "w": 7680, "h": 2160}
    outline = [[0, 1900], [3800, 2150], [7680, 1900], [5000, 300], [2600, 300]]
    game = {"game_id": "heat__2026.05.28_vs_X_away", "segments": [segment]}
    game |= {"field_polygon": outline}
    (tmp_path / "game.json").write_text(json.dumps(game))
    receipt = {"source_sha256": game["game_id"], "source_width": 7680}
    receipt |= {"source_height": 2160, "frame_count": 400, "source_seconds": 20.0}
    receipt["version"] = {"commit": "c"}
    (tmp_path / "cpu-receipt.json").write_text(json.dumps(receipt))
    track = [seen(8, 3000), seen(200, 3000)]
    (tmp_path / "sightings.json").write_text(json.dumps(track))
    monkeypatch.setattr(
        "training.experiments.hare.path_score.ball_diameter", lambda *a: lambda p: 10.0
    )
    picture = np.zeros((2160, 7680, 3), np.uint8)
    monkeypatch.setattr(
        review_picks, "staged_frames", lambda d, s, w, r, t: ((k, picture) for k in w)
    )
    monkeypatch.setattr(review_picks, "add_holdout_args", lambda p: None)

    class Held:
        games = ("heat__2026.06.06_vs_Y_away",)

    monkeypatch.setattr(review_picks, "load_hare_holdout", lambda a: Held)
    args = ["moments", "--track", tmp_path, "--game-dir", tmp_path, "--title", "t"]
    args += ["--stage", tmp_path / "s", "--out"]
    review_picks.main([str(v) for v in [*args, tmp_path / "set"]])
    manifest = json.loads((tmp_path / "set" / "manifest.json").read_text())
    (item,) = manifest["items"]
    assert item["why"] == "lost after" and item["f"] == 8 and item["seg"] == "a"
    assert all((tmp_path / "set" / "images" / n).is_file() for n in item["images"])
    Held.games = (game["game_id"],)
    with pytest.raises(SystemExit):
        review_picks.main([str(v) for v in [*args, tmp_path / "held"]])
