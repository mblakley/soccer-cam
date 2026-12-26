"""The whole-game table: what a jump and a loss are, which passages are shown, and that a cut keeps the pictures."""

import csv
import json

import av
import numpy as np
import pytest

from training.experiments.hare import clip_film, game_table

FPS = 20.0
SIZE = (7680, 2160)
FIELD = [[0, 1100], [7680, 1100], [7680, 300], [0, 300]]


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
        ("field_polygon.json", {"polygon": FIELD}),
    ):
        (work / file).write_text(json.dumps(doc))


def test_a_long_run_outside_is_out_of_play_and_a_high_ball_is_not():
    on, off = (100, 500), (100, 1500)
    marks = {0: on, 100: off, 140: off, 200: on, 300: off, 340: off, 400: off, 500: on}
    said = [{"frame": 510, "state": "out_of_play"}, {"frame": 20, "state": "ball"}]
    got = game_table.in_play(marks, marks, said, FIELD, FPS)
    assert got == ({0, 100, 140, 200}, {100, 140})
    # judged frames between two marks of a long run are out with them
    assert game_table.in_play({350: off, 250: on}, marks, said, FIELD, FPS)[0] == {250}


def test_marks_of_one_passage_count_as_one_when_drawn_again():
    base = dict.fromkeys(range(0, 1000, 10), "wrong")
    better = base | dict.fromkeys(range(0, 500, 10), "right")
    one = game_table.right_against(better, base, base, FPS)
    assert (one["more_right"], one["passages"]) == (50, 1)
    assert one["interval"] == [50, 50]
    # the same marks a minute apart: each its own passage
    wide = {t * 120: s for t, s in base.items()}
    more = {t * 120: s for t, s in better.items()}
    many = game_table.right_against(more, wide, wide, FPS)
    assert many["passages"] == 100
    assert 35 <= many["interval"][0] < 45 and 55 < many["interval"][1] <= 65


def test_long_passages_beside_the_field_are_held_against_the_marks():
    n = 1000
    path = np.full((n, 2), [3000.0, 600.0])
    path[200:601, 1] = 1200  # 20 s beside the field
    struck = {"first": 700, "last": 740, "seconds": 2.0}
    struck["path"] = [[700, 3000.0, 1200.0], [740, 3000.0, 1200.0]]
    way = {"fps": FPS, "size": SIZE, "polygon": FIELD, "path": path}
    way |= {"frames": list(range(0, n, 8)), "struck": [struck]}
    way |= {"strike_rounds": 1, "strike_settled": True}
    marks = {300: [6000, 600], 400: [6000, 600], 500: [3000, 1200]}
    marks |= {710: [3000, 1200], 720: [6000, 600]}
    state = {t: "right" if t == 500 else "wrong" for t in marks}
    got = game_table.beside_field(way, state, marks)
    assert got["passages"] == [
        {"at_s": 10.0, "seconds": 20.0, "marks": 3, "right": 1, "elsewhere": True}
    ]
    assert (got["count"], got["seconds"]) == (1, 20)
    assert (got["struck"][0]["marks"], got["struck"][0]["game_ball_was_there"]) == (
        2,
        1,
    )


def test_the_search_is_counted_in_looks_and_pictures():
    column = {"settings": {"looks": 100}}
    pictures = {"hare": 281, "b": 60}
    assert game_table.searched("release-off", column, pictures) == "100 (6,000)"
    assert game_table.searched("both8-plain", column, pictures) == "100 (34,100)"
    assert game_table.searched("reference", column, pictures) == "100"
    assert game_table.searched("b", {"settings": {}}, pictures) == "-"
    some = pictures | {"b-hare3": 3.5, "b-prev3": 3}
    assert game_table.searched("b-hare3", column, some) == "100 (28,450)"
    assert game_table.searched("b-prev3", column, some) == "100 (300)"


def test_hours_on_a_laptop_follow_the_tiles_and_the_looks():
    def hours(way, every, players_every=1):
        settings = {"every": every, "players_every": players_every}
        return game_table.laptop_hours(way, {"settings": settings}, pictures)

    pictures = {"hare": 281, "b": 60, "b-hare3": 3}
    assert abs(hours("release", 4) - 80.6) < 0.1
    assert abs(hours("b-players4", 8, 4) - 37.9) < 0.1
    assert abs(hours("b-hare3", 8, 4) - 7.2) < 0.1
    assert hours("reference", 8) is None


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
    args += ["--against", "release", "--pictures", "hare=281", "b=60"]
    game_table.main([str(v) for v in args])
    doc = json.loads((tmp_path / "table.json").read_text())
    ours, theirs = doc["columns"]["hare"], doc["columns"]["release"]
    # the mark after the end of play is left out
    assert (ours["marks"]["rough"], ours["marks"]["marks"]) == (10, 10)
    assert ours["play_only"]["marks"]["marks"] == 10
    gain = doc["against"]["ways"]["hare"]["all"]
    assert (gain["more_right"], gain["passages"]) == (10, 1)
    assert set(doc["marks_in_play"].values()) == {1}
    causes = {"first": 5, "at_s": 0.2, "seconds": 6.0, "cause": "not seen"}
    causes |= {"instead": "feet", "near": True, "cut_off": False}
    (tmp_path / "causes.json").write_text(json.dumps({"stretches": [causes]}))
    args = ["rows", "--table", tmp_path / "table.json", "--out-dirs", out]
    args += ["--causes", f"hare={tmp_path / 'causes.json'}", "--out", tmp_path / "rows"]
    game_table.main([str(v) for v in args])

    def read(name):
        with (tmp_path / "rows" / f"{name}.csv").open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    lines = read("marks")
    assert len(lines) == 10
    assert (lines[0]["hare_state"], lines[0]["release_state"]) == ("right", "wrong")
    assert (lines[0]["in_play"], lines[0]["outside_brief"]) == ("1", "0")
    assert read("stretches_off_the_ball")[0]["longer_than_s"] == ">5"
    assert read("beside_the_field") == []
    looks = read("looks")
    assert len(looks) == n / 8 and looks[1]["frame"] == "8"
    assert (looks[0]["hare_x"], looks[0]["hare_own"]) == ("3840.0", "1")
    told = read("judged")
    assert len(told) == 181  # the marks and the line between them
    assert [(r["frame"], r["known_y"]) for r in told[:2]] == [("2000", "1050.0"), ("2001", "1045.0")]  # fmt: skip
    assert (told[0]["hare_degrees_off"], told[0]["in_play"]) != ("", "0")
    assert {r["release_state"] for r in told} == {"wrong"}
    outline = json.loads((tmp_path / "rows" / "outline.json").read_text())
    assert (outline["polygon"], outline["ROUGH_DEG"]) == (FIELD, 5.0)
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


def test_the_showcase_takes_good_and_bad_places_by_rule():
    def row(t, side, ours, theirs, on="1"):
        return {"frame": str(t), "side": side, "in_play": on} | {
            "new_state": "right" if ours else "wrong",
            "old_state": "right" if theirs else "wrong",
        }

    marks = [row(1000 + 20 * k, "near", True, False) for k in range(4)]
    marks += [row(3000 + 20 * k, "near", True, False) for k in range(2)]
    marks += [row(5000 + 20 * k, "far", True, True) for k in range(6)]
    marks += [row(7000 + 20 * k, "far", k > 1, True) for k in range(4)]
    marks += [row(9000 + 20 * k, "near", True, False, on="0") for k in range(9)]
    gaps = [
        {"path": "old", "first_frame": "50", "seconds": "9.0"},
        {"path": "new", "first_frame": "8000", "seconds": "6.0"},
        {"path": "new", "first_frame": "8500", "seconds": "2.5"},
    ]
    got = game_table.showcase_places(marks, gaps, "new", "old", 20.0, (4000, 4400))
    assert got == {
        "near-1": (1030, 30),
        "near-2": (3010, 30),
        "corner": (4200, 40),
        "ordinary": (5050, 30),
        "no-position": (8060, 30),
        "worse": (7030, 30),
    }
    same = game_table.showcase_places(marks[:12], gaps, "new", "old", 20.0, None)
    assert "worse" not in same and "corner" not in same


def test_a_stretch_moves_only_as_far_as_its_file_asks():
    room = [(0, 1000), (1000, 3000)]
    assert game_table.around(1500, 600, room) == [1200, 1800]
    assert game_table.around(1100, 600, room) == [1000, 1600]
    assert game_table.around(990, 600, room) == [400, 1000]
