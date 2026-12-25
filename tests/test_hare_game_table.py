"""The whole-game table: what a jump and a loss are, which passages are shown, and that a cut keeps the pictures."""

import json

import av
import numpy as np
import pytest

from training.experiments.hare import clip_film, game_table

FPS = 20.0
SIZE = (7680, 2160)


@pytest.fixture
def mock_ffmpeg():
    """These tests read and write real videos."""


def yaw(*points):
    """A pan through ``(second, degrees)`` points."""
    s, d = zip(*points, strict=True)
    return np.interp(np.arange(round(s[-1] * FPS)) / FPS, s, d)


def test_a_swing_goes_out_and_comes_back_in_time():
    there = yaw((0, 0), (5, 0), (6, 20), (7, 20), (8, 0), (12, 0))
    assert len(game_table.swings(there, FPS, 15)) == 1
    assert len(game_table.swings(-there, FPS, 15)) == 1
    assert game_table.swings(there, FPS, 25) == []
    # it stays there, or takes longer than 4 s to come back
    assert game_table.swings(yaw((0, 0), (5, 0), (6, 20), (12, 20)), FPS, 15) == []
    slow = yaw((0, 0), (5, 0), (6, 20), (11, 20), (12, 0), (15, 0))
    assert game_table.swings(slow, FPS, 15) == []
    twice = np.concatenate([there, there])
    assert len(game_table.swings(twice, FPS, 15)) == 2


def test_only_real_changes_of_direction_count():
    assert game_table.turns(yaw((0, 0), (5, 20))) == 0
    assert game_table.turns(yaw((0, 0), (5, 20), (10, 0), (15, 20))) == 2
    assert game_table.turns(yaw((0, 0), (5, 20), (6, 18), (10, 40))) == 0


def test_losses_end_where_the_judged_time_does():
    state = dict.fromkeys(range(10), "right") | {3: "wrong", 4: "none", 9: "near"}
    state |= {20: "wrong", 21: "right"}
    assert game_table.losses(state) == [(3, 5), (9, 10), (20, 21)]


def test_the_passages_follow_the_rule():
    pan = np.zeros(8000)
    pan[2000:3200] = 10 * np.sin(np.arange(1200) / 60)  # turns
    pan[4000:8000] = np.linspace(0, 60, 4000)  # moves one way only
    segments = [{"global_offset": 0, "frames": 4000}]
    segments.append({"global_offset": 4000, "frames": 4000})
    first = {"fps": FPS, "frames": []}
    state = dict.fromkeys(range(6000, 6400), "right")
    state |= dict.fromkeys(range(6100, 6200), "wrong") | {6300: "none"}
    play = [(0, 8000)]
    got = game_table.passages(
        first, state, [{"yaw": pan}, {"yaw": pan}], segments, play
    )
    assert got["loss"] == [5550, 6750]
    assert 1900 <= got["turns"][0] <= 2100
    assert got["quiet"] == [0, 1200]
    # a loss at a file's edge is shown from inside that file
    near = dict.fromkeys(range(4000, 4050), "wrong")
    got = game_table.passages(first, near, [{"yaw": pan}], segments, play)
    assert got["loss"] == [4000, 5200]


def video(path, pictures):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        stream.options = {"g": "20", "bf": "0", "sc_threshold": "0"}
        for i in range(pictures):
            image = np.full((64, 64, 3), 2 * i, np.uint8)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(image, "rgb24")))
        out.mux(stream.encode())


def shades(path):
    with av.open(str(path)) as src:
        return [f.to_ndarray(format="rgb24").mean() for f in src.decode(video=0)]


def test_a_passage_starts_at_a_key_picture_and_keeps_every_picture(
    tmp_path, mock_file_system
):
    video(tmp_path / "file.mp4", 100)
    got = game_table.cut(tmp_path / "file.mp4", tmp_path / "part.mp4", 47, 90)
    assert got == (40, 50)
    whole, part = shades(tmp_path / "file.mp4"), shades(tmp_path / "part.mp4")
    assert part == pytest.approx(whole[40:90], abs=0.01)


def folder(out, name, pan, ball, marks):
    n = len(pan)
    work = out / name
    work.mkdir(parents=True)
    receipt = {"frame_count": n, "source_seconds": n / FPS, "source_sha256": "game"}
    receipt |= {"source_width": SIZE[0], "source_height": SIZE[1], "every": 8}
    frames = [[p * SIZE[0] / 180, 1000, 40.0] for p in pan]
    seen = [{"frame": t, "xy": [ball, 1000], "used": True} for t in range(0, n, 8)]
    for file, doc in (
        ("cpu-receipt.json", receipt | {"version": {}}),
        ("clip-framer-camera-path.json", {"frames": frames, "g_start": 0, "fps": FPS}),
        ("sightings.json", seen),
        ("marks.json", {"samples": marks}),
        ("field_polygon.json", {"polygon": []}),
    ):
        (work / file).write_text(json.dumps(doc))


def test_the_table_and_the_films_come_from_the_finished_paths(
    tmp_path, mock_file_system, monkeypatch
):
    n = 4000
    marks = [
        {"frame": t, "state": "ball", "source_xy": [3840, 1050 if t < 2010 else 950]}
        for t in range(2000, 2200, 20)
    ]
    marks.append({"frame": 3990, "state": "ball", "source_xy": [3840, 500]})
    out = tmp_path / "out"
    still = np.full(n, 90.0)
    folder(out, "hare", still, 3840, marks)
    folder(out, "release", still, 6000, marks)
    game = {"segments": [{"seg": "a", "global_offset": 0, "frames": n}]}
    (tmp_path / "game.json").write_text(json.dumps(game))
    monkeypatch.setattr(game_table, "in_picture", lambda way, t, xy: True)
    args = ["table", "--out-dirs", out, "--ways", "hare", "release"]
    args += ["--film", "hare", "release", "--game-json", tmp_path / "game.json"]
    args += ["--play", f"0:{n - 20}", "--out", tmp_path / "table.json"]
    game_table.main([str(v) for v in args])
    doc = json.loads((tmp_path / "table.json").read_text())
    ours, theirs = doc["columns"]["hare"], doc["columns"]["release"]
    # the mark after the end of play is left out
    assert (ours["marks"]["rough"], ours["marks"]["marks"]) == (10, 10)
    assert (ours["near"]["marks"], ours["far"]["marks"]) == (1, 9)
    assert theirs["marks"]["rough"] == 0
    assert theirs["losses"]["longer_than"]["5"] == 1
    assert theirs["time"]["wrong"] == 1.0
    assert ours["jumps"]["15"]["count"] == 0
    assert set(doc["passages"]) == {"loss", "turns", "quiet"}

    def pretend(source, clip, first, last):
        clip.write_bytes(b"x")
        start = max(0, first - 10)
        return start, last - start

    drawn = []
    monkeypatch.setattr(game_table, "cut", pretend)
    monkeypatch.setattr(clip_film, "main", drawn.append)
    args = ["films", "--table", tmp_path / "table.json", "--out-dirs", out]
    args += ["--game-dir", tmp_path, "--out", tmp_path / "films"]
    game_table.main([str(v) for v in args])
    assert len(drawn) == 6 and sum("--below" in d for d in drawn) == 3
    work = tmp_path / "films" / "turns" / "path-hare"
    camera = json.loads((work / "clip-framer-camera-path.json").read_text())
    assert len(camera["frames"]) == 1210
    assert json.loads((work / "cpu-receipt.json").read_text())["source_sha256"] != (
        "game"
    )
    game_table.main([str(v) for v in args])  # finished passages are kept
    assert len(drawn) == 6
