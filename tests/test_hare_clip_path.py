"""Finds from any finder go through the shared path chooser on the same looks and players."""

import hashlib
import json
from contextlib import contextmanager, nullcontext

import numpy as np
import pytest

from training.experiments.hare import clip_finds, clip_path

SIZE = (7680, 2160)


def write(path, doc):
    path.write_text(json.dumps(doc))
    return path


@pytest.fixture
def clip(tmp_path, mock_file_system):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    sha = hashlib.sha256(b"video").hexdigest()
    case = {
        "game_id": "heat__2026.06.10_vs_X_away",
        "source_frame_size": SIZE,
        "field_polygon": [[0, 1000], [7680, 1000], [7680, 300], [0, 300]],
        "labels": [
            {"g": 102, "state": "ball", "x": 5.0, "y": 6.0},
            {"g": 104, "state": "not_visible"},
            {"g": 999, "state": "ball", "x": 1.0, "y": 1.0},
        ],
    }
    frames = [{"g": 100 + i, "pts": 500 + 50 * i} for i in range(20)]
    frame_map = {"source_sha256": sha, "time_base": [1, 1000], "frames": frames}
    return (
        video,
        write(tmp_path / "case.json", case),
        write(tmp_path / "map.json", frame_map),
    )


def test_marks_come_out_in_clip_frames_at_the_measured_speed(clip):
    got, marks = clip_path.read_case(*clip[1:])
    assert (got["n"], got["fps"]) == (20, pytest.approx(20))
    assert marks["samples"] == [
        {"frame": 2, "state": "ball", "source_xy": [5.0, 6.0]},
        {"frame": 4, "state": "not_visible", "source_xy": None},
    ]


def test_every_kind_of_rows_is_read_in_pixels(tmp_path, mock_file_system):
    ball, box = [0.5, 0.5, 0.9, 0.01, 0.0], [0.1, 0.1, 0.2, 0.5, 0.8]
    kinds = {
        "clip": {
            "source_size": SIZE,
            "samples": [
                {"native_frame": 4, "ball_candidates": [ball], "player_boxes": [box]}
            ],
        },
        "half": {
            "width": 7680,
            "height": 2160,
            "frames": [4],
            "balls": [[ball]],
            "player_boxes": [[box]],
        },
        "framer": {
            "frames": {"4": [[3840, 1080, 0.9, 21.6]]},
            "people": {"4": [[768, 216, 1536, 1080]]},
        },
    }
    for name, doc in kinds.items():
        finds, people = clip_path.read_rows(write(tmp_path / f"{name}.json", doc))
        assert finds[4][0] == pytest.approx([3840, 1080, 0.9, 21.6])
        assert people[4][0] == pytest.approx([768, 216, 1536, 1080])
    only_finds = write(tmp_path / "f.json", {"frames": {"0": []}})
    assert clip_path.read_rows(only_finds) == ({0: []}, {})


def test_looks_are_thinned_and_the_best_finds_kept():
    finds = {t: [[t, 0, s / 20] for s in range(20)] for t in range(0, 64, 4)}
    people = {t: [[0, 0, 1, 1]] for t in range(0, 64, 4)}
    got, players = clip_path.thin(finds, people, 16)
    assert list(got) == list(players) == ["0", "16", "32", "48"]
    assert len(got["0"]) == clip_path.TOP and got["0"][0][2] == 0.95
    assert len(clip_path.thin(finds, people, 16, top=15)[0]["0"]) == 15
    with pytest.raises(SystemExit, match="no look every"):
        clip_path.thin({0: [], 32: []}, {0: [], 32: []}, 4)


def test_the_finder_keeps_every_find_and_its_time(clip, tmp_path, monkeypatch):
    seen = {}

    def search(a, folder, gj, segments, session, todo, polygon, pick):
        assert pick is None  # the whole field unless a watch is asked for
        seen.update(folder=folder, gj=gj, segments=segments, todo=todo, floor=a.floor)
        # the first look has no frame before it
        return [0] * 7, ((t, [(1.0, 2.0, 0.06)], 0.5) for t in todo[1:])

    monkeypatch.setattr(clip_finds, "search", search)
    monkeypatch.setattr(clip_finds, "load_model", lambda a: (None, "model"))
    monkeypatch.setattr(clip_finds.run_version, "capture", lambda a: {})
    args = ["--clip", clip[0], "--case", clip[1], "--frame-map", clip[2]]
    args += ["--run", tmp_path, "--stage", tmp_path / "s", "--out", tmp_path / "o.json"]
    clip_finds.main([str(v) for v in args])
    got = json.loads((tmp_path / "o.json").read_text())
    assert seen["todo"] == [0, 4, 8, 12, 16] and seen["floor"] == 0.05
    assert seen["segments"][0]["seg"] == "clip" and seen["folder"] == tmp_path
    assert (got["looks"], got["seconds_per_look"], got["crops_per_look"]) == (4, 0.5, 7)
    assert got["frames"]["0"] == [] and got["frames"]["4"] == [[1.0, 2.0, 0.06]]
    clip[0].write_bytes(b"other")
    with pytest.raises(SystemExit, match="not the one"):
        clip_finds.main([str(v) for v in args[:-1]] + [str(tmp_path / "p.json")])


def test_the_whole_field_is_left_to_another_finder_and_the_ball_to_one_window(
    clip, tmp_path, monkeypatch
):
    """At every frame: Detector B's saved look starts the watch, then one crop follows until a look misses the ball."""
    grid = [(x, 500) for x in range(128, 2000, 192)]
    asked = {}

    def search(a, folder, gj, segments, session, todo, polygon, pick):
        def run():
            for t in todo:
                asked[t] = pick(grid, t)
                # the ball moves 2 px a frame and is not seen at 6
                yield t, [(1000.0 + 2 * t, 500.0, 0.8)] if asked[t] and t != 6 else [], 0.5  # fmt: skip

        return grid, run()

    monkeypatch.setattr(clip_finds, "search", search)
    monkeypatch.setattr(clip_finds, "load_model", lambda a: (None, "model"))
    monkeypatch.setattr(clip_finds.run_version, "capture", lambda a: {})
    theirs = write(tmp_path / "b.json", {"frames": {"0": [], "2": [[1, 1, 0.9, 20]], "4": [[1008, 500, 0.9, 20]], "8": [[1, 1, 0.99, 20]]}})  # fmt: skip
    args = ["--clip", clip[0], "--case", clip[1], "--frame-map", clip[2]]
    args += ["--run", tmp_path, "--stage", tmp_path / "s", "--every", 1, "--first", 10]
    args += ["--one-window", "--whole-from", theirs, "--whole-every", 4]
    args += ["--out", tmp_path / "o.json"]
    with pytest.raises(SystemExit, match="need --watch"):
        clip_finds.main([str(v) for v in args])
    clip_finds.main([str(v) for v in [*args, "--watch", 1]])
    got = json.loads((tmp_path / "o.json").read_text())
    assert [asked[t] for t in range(5)] == [[]] * 5  # nothing for the hare to search
    assert got["frames"]["4"] == [[1008, 500, 0.9, 20]] and got["frames"]["3"] == []
    assert got["whole"] == [0, 4]
    # what it did at the second finder's step, for the counts beside the counted ways
    assert got["best"] == {"4": [1008, 500], "8": [1016, 500]}
    assert got["searched"] == {"0": [], "4": [], "8": [[*asked[8][0], 256]]}
    assert (got["looks_waited_for_it"], got["asked_by"]) == (3, {"no candidate": 2})
    assert asked[5] == [(1008.0, 500.0)] and len(asked[6]) == 1
    assert len(asked[7]) > 1 and set(asked[7]) <= set(grid)  # it was missed at 6
    assert len(asked[8]) == 1 and got["looks"] == 10
    # at 8 nobody asked, so the other finder's better find there is seen by no one
    assert got["frames"]["8"] == [[1016.0, 500.0, 0.8]]
    assert asked[9] == [(pytest.approx(1018, abs=2), 500.0)]
    assert got["windows_per_look"] == 4 / 10 < got["crops_per_look"]  # 5, 6, 8, 9
    assert got["crops_per_look"] == sum(map(len, asked.values())) / 10


def test_a_whole_game_is_searched_in_its_halves_only(
    tmp_path, monkeypatch, mock_file_system
):
    segment = {"frames": 100, "fps": 20.0, "w": 7680, "h": 2160}
    game = {
        "game_id": "heat__2026.05.28_vs_X_away",
        "video_rotation": -180,
        "field_polygon": [[0, 1000], [7680, 1000], [7680, 300], [0, 300]],
        "segments": [
            {"seg": s, "global_offset": 100 * i} | segment for i, s in enumerate("ab")
        ],
        "game_state": [
            {"phase": "first_half", "start": ["a", 10], "end": ["a", 30]},
            {"phase": "second_half", "start": ["b", 0], "end": ["b", 17]},
        ],
    }
    write(tmp_path / "game.json", game)
    seen = {}

    def search(a, folder, gj, segments, session, todo, polygon, pick):
        seen.update(folder=folder, todo=todo, rotation=gj["video_rotation"])
        seen["segments"] = [s["seg"] for s in segments]
        return [0] * 7, ((t, [(1.0, 2.0, 0.6)], 0.5) for t in todo)

    monkeypatch.setattr(clip_finds, "search", search)
    monkeypatch.setattr(clip_finds, "load_model", lambda a: (None, "model"))
    monkeypatch.setattr(clip_finds.run_version, "capture", lambda a: {})
    args = ["--game-dir", tmp_path, "--run", tmp_path, "--stage", tmp_path / "s"]
    args += ["--every", 8, "--out"]
    clip_finds.main([str(v) for v in [*args, tmp_path / "o.json"]])
    assert seen["todo"] == [16, 24, 104, 112] and seen["rotation"] == -180
    assert seen["segments"] == ["a", "b"] and seen["folder"] == tmp_path
    # the path chooser takes the file as this game's
    got = json.loads((tmp_path / "o.json").read_text())
    named = clip_path.read_game(tmp_path, with_marks=False)[0]["source_sha256"]
    assert got["source_sha256"] == named
    part = [*args, tmp_path / "p.json", "--play", "100:117"]
    clip_finds.main([str(v) for v in part])
    assert seen["todo"] == [104, 112]
    with pytest.raises(SystemExit, match="leaves the game"):
        clip_finds.main(
            [str(v) for v in [*part[:-3], tmp_path / "q.json", "--play", "0:999"]]
        )


def test_a_stopped_search_goes_on_where_it_was(tmp_path, monkeypatch, mock_file_system):
    game = {
        "game_id": "heat__2026.05.28_vs_X_away",
        "field_polygon": [[0, 1000], [7680, 1000], [7680, 300], [0, 300]],
        "segments": [{"seg": "a", "global_offset": 0, "frames": 1000, "fps": 20.0, "w": 7680, "h": 2160}],
        "game_state": [{"phase": "first_half", "start": ["a", 0], "end": ["a", 960]}],
    }  # fmt: skip
    write(tmp_path / "game.json", game)
    asked, stop_at = [], [60]

    def search(a, folder, gj, segments, session, todo, polygon, pick):
        def run():
            for n, t in enumerate(todo):
                if n == stop_at[0]:
                    raise KeyboardInterrupt
                asked.append(t)
                yield t, [(float(t), 2.0, 0.6)], 0.5

        return [0] * 7, run()

    monkeypatch.setattr(clip_finds, "search", search)
    monkeypatch.setattr(clip_finds, "load_model", lambda a: (None, "model"))
    code = {"commit": "one"}
    monkeypatch.setattr(clip_finds.run_version, "capture", lambda a: {"code": code})
    args = ["--game-dir", tmp_path, "--run", tmp_path, "--stage", tmp_path / "s"]
    args = [str(v) for v in [*args, "--every", 8, "--out"]]
    out, part = tmp_path / "o.json", tmp_path / "o.json.part"
    with pytest.raises(KeyboardInterrupt):
        clip_finds.main([*args, str(out)])
    assert len(asked) == 60 and not out.exists()
    with part.open("a") as f:
        f.write("[400, [[4")  # killed in the middle of a line
    # other settings or other code do not take it up
    with pytest.raises(SystemExit, match="made otherwise"):
        clip_finds.main([*args, str(out), "--floor", "0.1"])
    code["commit"] = "two"
    with pytest.raises(SystemExit, match="made otherwise"):
        clip_finds.main([*args, str(out)])
    code["commit"], stop_at[0] = "one", 999
    asked.clear()
    clip_finds.main([*args, str(out)])
    assert asked == list(range(400, 960, 8)) and not part.exists()
    got = json.loads(out.read_text())
    assert (got["looks"], got["looks_made_before"], got["seconds_per_look"]) == (120, 50, 0.5)  # fmt: skip
    clip_finds.main([*args, str(tmp_path / "at_once.json")])
    at_once = json.loads((tmp_path / "at_once.json").read_text())
    assert at_once["frames"] == got["frames"] and at_once["looks_made_before"] == 0


def test_a_trial_plans_only_its_own_part(tmp_path, monkeypatch):
    from video_grouper.pipeline.steps import clip_framer

    asked = []

    def solve(art, field, trajectory, settings):
        asked.append(settings)
        track = {"frames": [16], "ball_xy": [[1.0, 2.0]]}
        (tmp_path / "clip-framer-track.json").write_text(json.dumps(track))

    monkeypatch.setattr(clip_framer, "solve_clip_framer", solve)
    clip = {"size": [7680, 2160], "n": 900, "fps": 20.0}
    finds = {"16": [(1.0, 2.0, 0.9)]}
    for only in (None, (10, 90)):
        got = clip_path.choose(clip, "f", finds, {}, tmp_path, only=only)
        assert got == {"16": [1.0, 2.0, "chosen"]}
    whole, part = asked
    assert (whole.select_framer_start, whole.select_framer_end) == (0, None)
    assert (part.select_framer_start, part.select_framer_end) == (10, 90)
    assert part.select_framer_observation_start == 10
    assert part.select_framer_observation_end == 90
    assert part.select_framer_track is None
    clip_path.choose(clip, "f", finds, {}, tmp_path, crowd="metres")
    assert asked[-1].select_framer_track == clip_path.CROWD["metres"]


def test_the_live_search_sees_what_the_replay_says_it_would(
    clip, tmp_path, monkeypatch
):
    from training.experiments.hare.watch import CROP, replay

    grid = [(x, y) for y in range(128, 2000, 192) for x in range(128, 7600, 192)]
    # on a crop centre each time, so one crop decides whether it is seen
    ball = {t: (896.0 + 192 * (t // 8), 320.0, 0.9) for t in range(0, 20, 4)}
    everything = {t: [ball[t], (6080.0, 320.0, 0.3)] for t in ball}

    def search(a, folder, gj, segments, session, todo, polygon, pick):
        def run():
            for t in todo:
                near = pick(grid, t)
                yield (
                    t,
                    [
                        f
                        for f in everything[t]
                        if any(
                            max(abs(g[0] - f[0]), abs(g[1] - f[1])) <= CROP / 2
                            for g in near
                        )
                    ],
                    0.5,
                )

        return grid, run()

    monkeypatch.setattr(clip_finds, "search", search)
    monkeypatch.setattr(clip_finds, "load_model", lambda a: (None, "model"))
    monkeypatch.setattr(clip_finds.run_version, "capture", lambda a: {})
    args = ["--clip", clip[0], "--case", clip[1], "--frame-map", clip[2]]
    args += ["--run", tmp_path, "--stage", tmp_path / "s", "--watch", 3]
    args += ["--out", tmp_path / "o.json"]
    clip_finds.main([str(v) for v in args])
    got = json.loads((tmp_path / "o.json").read_text())
    seen, cost = replay(everything, everything, grid, 20.0, 3)
    assert got["frames"] == {str(t): [list(f) for f in seen[t]] for t in seen}
    assert len(seen[0]) == 2 and all(len(seen[t]) == 1 for t in seen if t)
    assert got["crops_per_look"] == pytest.approx(cost["crops_share"] * len(grid))
    assert got["whole_field_share"] == cost["whole_field_share"] == 0.2


def test_two_halves_are_joined_but_never_overlap(tmp_path, mock_file_system):
    one = write(tmp_path / "1.json", {"frames": {"0": []}, "people": {"0": [1]}})
    two = write(tmp_path / "2.json", {"frames": {"4": []}, "people": {"4": [2]}})
    assert clip_path.join([one, two]) == ({0: [], 4: []}, {0: [1], 4: [2]})
    with pytest.raises(SystemExit, match="another file has"):
        clip_path.join([one, one])


def test_a_whole_game_counts_frames_over_its_segments(tmp_path, mock_file_system):
    game = {
        "game_id": "heat__2026.05.28_vs_X_away",
        "segments": [
            {"seg": s, "global_offset": 100 * i, "frames": 100, "fps": 20.0}
            | {"w": 7680, "h": 2160}
            for i, s in enumerate("ab")
        ],
        "game_state": [
            {"phase": "first_half", "start": ["a", 0], "end": ["a", 99]},
            {"phase": "second_half", "start": ["b", 0], "end": ["b", 99]},
        ],
    }
    write(tmp_path / "game.json", game)
    row = {"seg": "b", "f": 5, "a": "ball", "p": [7.0, 8.0], "src": "human", "ts": 1}
    (tmp_path / "ball_labels.jsonl").write_text(json.dumps(row) + "\n")
    clip, marks = clip_path.read_game(tmp_path)
    assert (clip["n"], clip["fps"], clip["size"]) == (200, 20.0, SIZE)
    assert marks["samples"] == [
        {"frame": 105, "state": "ball", "source_xy": [7.0, 8.0]}
    ]


def test_only_a_ball_lying_still_beside_the_field_is_left_out():
    field = [[100, 100], [1100, 100], [1100, 600], [100, 600]]
    finds = {}
    for t in range(0, 400, 4):  # 20 s at 20 frames a second
        finds[t] = [
            [500 + t % 3, 110, 0.9],  # rests at the line all the time
            [500, 80, 0.1],  # a weak find elsewhere
            [600, 300, 0.8],  # rests on the field: the game ball
            [100 + 2 * t, 95, 0.7],  # rolls along the line
        ]
        if t < 160:
            finds[t].append([900, 90, 0.9])  # waits 8 s for a throw-in
    kept = clip_path.drop_spares(finds, field, 20.0, 10, 25)
    assert all(rows == finds[t][1:] for t, rows in kept.items())
    assert clip_path.drop_spares({0: []}, field, 20.0, 10, 25) == {0: []}


def test_a_find_on_a_head_counts_less_unless_it_is_at_another_players_feet():
    people = {0: [[100, 100, 140, 200], [100, 20, 140, 120]]}
    finds = {
        0: [
            [120, 30, 0.8, 9],  # the far player's head
            [120, 110, 0.8, 9],  # the near player's head, but the far player's feet
            [120, 190, 0.8, 9],  # the near player's feet
            [300, 110, 0.8, 9],  # beside everyone
        ],
        8: [[120, 30, 0.8, 9]],  # no players known here
    }
    out, count = clip_path.doubt_heads(finds, people, 0.25)
    assert count == 1
    assert out[0] == [[120, 30, 0.2, 9], *finds[0][1:]]
    assert out[8] == finds[8]


def test_a_find_beside_the_field_is_charged_and_not_dropped():
    field = [[0, 1000], [7680, 1000], [7680, 300], [0, 300]]
    finds = {0: [[100, 250, 0.9, 9], [100, 280, 0.9], [100, 500, 0.4, 9]], 8: []}
    out, count = clip_path.charge_outside(finds, field, 0.5, 25)
    assert count == 1
    # 50 px outside; 20 px outside is still the line, which is drawn by hand; inside
    assert out == {0: [[100, 250, 0.45, 9], *finds[0][1:]], 8: []}


def test_two_finders_that_see_one_thing_are_surer_together():
    first = {0: [[100, 100, 0.5, 9], [400, 100, 0.3, 7]], 4: [[1, 1, 0.2, 5]]}
    second = {0: [[105, 100, 0.8], [408, 100, 0.2], [402, 100, 0.1], [900, 100, 0.7]]}
    out = clip_path.together(first, second)
    # at the place of the surer one, with the size of the one that knows it
    assert out[0][0] == [105, 100, pytest.approx(0.9), 9]
    # each find joins one other at most
    assert out[0][1] == [400, 100, pytest.approx(0.44), 7]
    assert out[0][2:] == [[900, 100, 0.7], [402, 100, 0.1]]
    assert out[4] == first[4] and len(out) == 2
    assert first[0][0] == [100, 100, 0.5, 9]


def test_players_seen_less_often_stay_where_they_were_seen_last():
    people = {str(t): [t] for t in (4, 12, 20, 28, 36)}
    fewer = clip_path.fewer_players(people, 4)
    assert fewer == {"4": [4], "12": [4], "20": [4], "28": [4], "36": [36]}
    assert clip_path.fewer_players(people, 1) == people
    assert clip_path.fewer_players(people, 0) == {t: [] for t in people}  # never
    # after half-time they are looked for at once
    halves = {str(t): [t] for t in (0, 8, 16, 1000, 1008)}
    fewer = clip_path.fewer_players(halves, 4)
    assert fewer == {"0": [0], "8": [0], "16": [0], "1000": [1000], "1008": [1000]}


def test_one_finder_near_the_camera_and_the_other_beyond():
    near = {0: [[10, 1200, 0.9], [10, 500, 0.8]], 8: [[10, 1000, 0.7]], 16: []}
    far = {0: [[20, 1200, 0.6], [20, 500, 0.5]], 8: [[20, 999, 0.4]]}
    assert clip_path.near_and_far(near, far, 2160) == {
        0: [[10, 1200, 0.9], [20, 500, 0.5]],
        8: [[10, 1000, 0.7], [20, 999, 0.4]],
    }


def test_a_new_start_weighs_the_same_at_every_step_of_the_search():
    from video_grouper.inference.experiment_framer import TrackConfig

    released = clip_path.restart_costs(4)
    assert released == clip_path.RESTART
    assert released["restart_cost"] == TrackConfig().restart_cost
    # twice as long between looks: half the looks, so half the fixed charge
    assert clip_path.restart_costs(8) == {
        "restart_cost": 3.0,
        "restart_deg_cost": 0.125,
    }


FIELD = [[0, 1000], [7680, 1000], [7680, 300], [0, 300]]


def outside_path(first, last, step=8):
    """A path on the field that is beside it, at y = 1100, from ``first`` to ``last``."""
    return {
        str(t): [3000.0, 1100.0 if first <= t <= last else 600.0, "chosen"]
        for t in range(0, 1200, step)
    }


def test_a_passage_beside_the_field_ends_with_a_sighting_on_it():
    path = outside_path(200, 600)
    (passage,) = clip_path.passages_outside(path, FIELD, 20)
    assert (passage[0][0], passage[-1][0]) == (200, 600)
    path["400"] = [3000.0, 600.0, "interp"]  # bridged, not seen
    assert len(clip_path.passages_outside(path, FIELD, 20)) == 1
    path["400"] = [3000.0, 600.0, "chosen"]
    assert len(clip_path.passages_outside(path, FIELD, 20)) == 2
    apart = {t: p for t, p in outside_path(0, 1200).items() if not 300 < int(t) < 520}
    assert len(clip_path.passages_outside(apart, FIELD, 20)) == 2


def test_only_a_long_passage_in_play_is_struck_and_only_what_was_followed():
    path = outside_path(200, 600)
    finds = {
        t: [[p[0], p[1], 0.9], [5000.0, 1100.0, 0.5], [3000.0, 990.0, 0.4]]
        for t, p in path.items()
    }
    everyone = set(map(int, path))
    left, struck = clip_path.strike(finds, path, everyone, FIELD, 20, 16)
    assert [(s["first"], s["last"], s["seconds"]) for s in struck] == [(200, 600, 20)]
    assert left["400"] == finds["400"][1:]  # the find on the field stays, too
    assert left["8"] == finds["8"] and len(finds["400"]) == 3
    assert clip_path.strike(finds, path, everyone, FIELD, 20, 20)[1] == []
    # hardly anybody on the field: play has stopped
    assert clip_path.strike(finds, path, {200, 208}, FIELD, 20, 16)[1] == []


@pytest.mark.parametrize(("again", "rounds", "settled"), [(2, 2, True), (99, 5, False)])
def test_striking_goes_on_until_the_path_settles_or_five_rounds_are_over(
    tmp_path, mock_file_system, monkeypatch, again, rounds, settled
):
    """The path returns to a ball beside the field ``again`` times, each time to another find."""
    n = 1200
    game = {"game_id": "g", "source_sha256": "g", "size": SIZE, "n": n, "fps": 20.0}
    monkeypatch.setattr(clip_path, "read_game", lambda folder: (game, {"samples": []}))
    monkeypatch.setattr(
        "training.experiments.hare.release_check.on_field_counts",
        lambda people, outline, size: dict.fromkeys(people, 22),
    )
    spots = [1100.0 + 100 * k for k in range(8)]
    finds = {
        str(t): [[3000.0, y, 0.9] for y in spots] + [[3000.0, 600.0, 0.2]]
        for t in range(0, n, 8)
    }
    rows = write(tmp_path / "rows.json", {"frames": finds, "people": finds})
    field = write(tmp_path / "field.json", {"polygon": FIELD})
    calls = []

    def choose(clip, field, finds, *more):
        beside = len(calls) < again
        calls.append(finds)
        return {
            t: [*(f[0] if beside else f[-1])[:2], "chosen"] for t, f in finds.items()
        }

    monkeypatch.setattr(clip_path, "choose", choose)
    args = ["--game-dir", tmp_path, "--field", field, "--players", rows, "--finds"]
    args += [rows, "--every", 8, "--strike-outside", 16, "--out", tmp_path / "out"]
    clip_path.main([str(a) for a in args])
    receipt = json.loads((tmp_path / "out" / "cpu-receipt.json").read_text())
    assert (receipt["strike_rounds"], receipt["strike_settled"]) == (rounds, settled)
    assert len(receipt["struck"]) == rounds and len(calls) == rounds + 1


@pytest.mark.parametrize(("run", "looks"), [(1, 1), (3, 3)])
def test_a_second_finder_is_asked_only_where_the_path_is_in_doubt(
    tmp_path, mock_file_system, monkeypatch, run, looks
):
    """The first finder sees nothing for two seconds; the second is asked there, once, and the path is chosen again."""
    game = {"game_id": "g", "source_sha256": "g", "size": SIZE, "n": 800, "fps": 20.0}
    monkeypatch.setattr(clip_path, "read_game", lambda folder: (game, {"samples": []}))
    ball = {str(t): [3000.0 + t, 600.0, 0.5] for t in range(0, 800, 8)}
    first = {t: [] if 400 <= int(t) < 440 else [f] for t, f in ball.items()}
    second = {t: [[*f[:2], 0.9]] for t, f in ball.items()}
    rows = write(tmp_path / "first.json", {"frames": first, "people": first})
    other = write(tmp_path / "second.json", {"frames": second})
    field = write(tmp_path / "field.json", {"polygon": FIELD})
    calls = []

    def choose(clip, field, finds, *more):
        calls.append(finds)
        return {t: [*f[0][:2], "chosen"] for t, f in finds.items() if f}

    monkeypatch.setattr(clip_path, "choose", choose)
    args = ["--game-dir", tmp_path, "--field", field, "--players", rows, "--finds"]
    args += [rows, "--every", 8, "--ask", other, "--ask-run", run]
    clip_path.main([str(a) for a in [*args, "--out", tmp_path / "out"]])
    receipt = json.loads((tmp_path / "out" / "cpu-receipt.json").read_text())
    empty = {t: v for t, v in receipt["asked"].items() if v["why"] == "no find"}
    assert len(empty) == looks and "416" in empty and calls[0]["416"] == []
    given = json.loads((tmp_path / "out" / "looks.json").read_text())["frames"]
    assert all(given[t] == second[t] for t in receipt["asked"])
    assert given["200"] == first["200"]
    assert receipt["ask_settled"] and receipt["ask_rounds"] == 1
    # once to see the doubts, once after asking, and once more with the camera
    assert len(calls) == receipt["choosings"] == 3


def test_a_look_the_second_finder_saw_already_is_not_asked_again():
    finds = {str(t): [] if 400 <= t < 440 else [[3000.0 + t, 600.0, 0.5]] for t in range(0, 800, 8)}  # fmt: skip
    path = {t: [*f[0][:2], "chosen"] for t, f in finds.items() if f}
    second = {t: [[3000.0 + int(t), 600.0, 0.9]] for t in finds}

    def ask(passes, run=1):
        return clip_path.ask_where_in_doubt(finds, path, second, passes, 20.0, lambda *_: True, run)  # fmt: skip

    more, new = ask(set())
    assert "416" in new and more["416"] == second["416"]
    more, left = ask({416})
    assert new.keys() - left.keys() == {"416"} and more["416"] == finds["416"]
    assert ask({int(t) for t in new}) == (finds, {})
    assert {"408", "424"} <= ask({416}, 3)[1].keys()  # the looks beside it still are


def test_a_find_the_path_missed_is_followed_both_ways(tmp_path, mock_file_system, monkeypatch):  # fmt: skip
    """The first finder was given only the spare ball. A look over the whole field shows the ball; from there it is followed back and on."""
    game = {"game_id": "g", "source_sha256": "g", "size": SIZE, "n": 800, "fps": 20.0}
    monkeypatch.setattr(clip_path, "read_game", lambda folder: (game, {"samples": []}))
    spare = [2000.0, 700.0, 0.4]
    ball = {str(t): [3000.0 + t, 600.0, 0.8] for t in range(0, 800, 8)}
    given = {t: [spare, f] if t == "400" else [spare] for t, f in ball.items()}
    rows = write(tmp_path / "first.json", {"frames": given, "people": given, "whole": [400]})  # fmt: skip
    every = {t: [spare, f] for t, f in ball.items()}
    hare = write(tmp_path / "hare.json", {"frames": every})
    field = write(tmp_path / "field.json", {"polygon": FIELD})
    chosen = []

    def choose(clip, field, finds, *more):
        # the spare ball until the ball is seen for a second
        many = sum(len(f) > 1 for f in finds.values()) > 3
        chosen.append(many)
        return {t: [*(f[0] if many else spare)[:2], "chosen"] for t, f in finds.items()}

    monkeypatch.setattr(clip_path, "choose", choose)
    args = ["--game-dir", tmp_path, "--field", field, "--players", rows, "--finds"]
    args += [rows, "--every", 8, "--repair", hare, "--out", tmp_path / "out"]
    clip_path.main([str(a) for a in args])
    receipt = json.loads((tmp_path / "out" / "cpu-receipt.json").read_text())
    assert receipt["followed"]["followers"] == 1 and receipt["ask_settled"]
    assert receipt["followed"]["looks"] == 99 and not receipt["asked"]
    looks = json.loads((tmp_path / "out" / "looks.json").read_text())["frames"]
    assert all(ball[t] in f for t, f in looks.items())
    assert chosen == [False, True, True] and receipt["choosings"] == 3


def test_finds_with_another_number_as_their_score_are_not_dropped():
    from video_grouper.inference import experiment_framer as ef

    rows = [[0.5, 0.5, s, 0.0, 0.0] for s in (0.9, 0.04, 0.0)]
    with clip_path.without_floor():
        assert ef.candidate_rows(rows, *SIZE)[:, 2].tolist() == [0.9, 0.04, 0.0]
    assert ef.candidate_rows(rows, *SIZE)[:, 2].tolist() == [0.9]
    with pytest.raises(ValueError), clip_path.without_floor():
        raise ValueError
    assert ef.FLOOR == 0.05


def test_a_ball_at_rest_is_not_deleted_with_the_weak_finds_around_it():
    from video_grouper.inference import experiment_framer as ef

    times = (
        np.arange(300) * 0.4
    )  # two minutes; weak finds at one spot all along, the ball lies there for 8 s
    weak, ball, post = [1000.0, 900.0, 0.1], [1002.0, 901.0, 0.8], [3000.0, 500.0, 0.7]  # fmt: skip
    rows = [np.array([weak, post] + [ball] * (100 <= k < 120)) for k in range(300)]
    how = {"tight_radius": 0.004, "wide_pass": False}
    kept, n = ef.remove_fixed(times, rows, 2160, **how)
    assert n == 620 and not sum(map(len, kept))
    was = ef.fixed_response_rows
    with clip_path.fixed_by_strength() as told:
        kept, n = ef.remove_fixed(times, rows, 2160, **how)
    # a strong thing that stays, like a white post, goes as before
    assert n == 600 and told == {"strong": 0.5, "spared": 20}
    assert [len(r) for r in kept] == [int(100 <= k < 120) for k in range(300)]
    assert kept[100][0].tolist() == ball and ef.fixed_response_rows is was
    with pytest.raises(ValueError), clip_path.fixed_by_strength():
        raise ValueError
    assert ef.fixed_response_rows is was


def test_without_a_camera_the_ball_takes_the_same_path(tmp_path, mock_file_system):
    pytest.importorskip("scipy")
    from tests.test_flight_arc import LENGTH, WIDTH, PanoramaCamera
    from video_grouper.inference.world_geometry import _touchline_world_points

    camera = PanoramaCamera()

    def seen(x, y, z=0.0):
        return [float(v) for v in camera.pixels(np.array([[x, y, z]]))[0]]

    ground = _touchline_world_points(LENGTH, WIDTH)
    outline = camera.pixels(np.column_stack([ground, np.zeros(len(ground))]))
    field = tmp_path / "field.json"
    field.write_text(json.dumps({"polygon": outline.tolist()}))
    rng = np.random.default_rng(1)
    finds, people = {}, {}
    for t in range(
        0, 1200, 4
    ):  # a ball that rolls to and fro, lost now and then, and a spare one
        x = 47 + 30 * np.sin(t / 150)
        rows = [[*seen(x, 25), 0.8, 14.0]] if rng.random() < 0.8 else []
        finds[str(t)] = rows + [[*seen(20, 63), float(rng.uniform(0.1, 0.9)), 14.0]]
        feet = [seen(x + dx, 25 + dy) for dx in (-9, -3, 3, 9) for dy in (-8, 0, 8)]
        people[str(t)] = [[u - 20, v - 90, u + 20, v] for u, v in feet]
    clip = {"size": (7680, 2160), "n": 1200, "fps": 20.0}
    paths = []
    for name in ("with", "without"):
        out = tmp_path / name
        out.mkdir()
        off = clip_path.without_camera() if name == "without" else nullcontext()
        with off:
            paths.append(clip_path.choose(clip, field, finds, people, out))
    assert paths[0] == paths[1] and len(paths[0]) > 200
    tracks = [
        (tmp_path / n / "clip-framer-track.json").read_text()
        for n in ("with", "without")
    ]
    assert tracks[0] == tracks[1]
    cameras = [
        json.loads((tmp_path / n / "clip-framer-camera-path.json").read_text())
        for n in ("with", "without")
    ]
    assert cameras[0]["frames"] != cameras[1]["frames"]
    # places put in after the choosing move the camera there and nothing else of the ball's track
    lost = [t for t in finds if t not in paths[0]] or list(finds)[-20:]
    put_in = {int(t): (6000.0, 900.0) for t in lost}
    for name, places in (("nothing", {}), ("filled", put_in)):
        out = tmp_path / name
        out.mkdir()
        with clip_path.filling(places):
            path = clip_path.choose(clip, field, finds, people, out)
        assert {t: p for t, p in path.items() if int(t) not in places} == {
            t: p for t, p in paths[0].items() if int(t) not in places
        }
        assert all(path[str(t)][:2] == [*xy] for t, xy in places.items())
        camera = json.loads((out / "clip-framer-camera-path.json").read_text())
        assert (camera["frames"] == cameras[0]["frames"]) == (not places)
    # with a hole of 8 s the camera is planned anew from what it is given there, and every place of the ball stays
    holed = {t: [] if 400 <= int(t) < 560 else rows for t, rows in finds.items()}
    seen_to = {}
    for how in ("now", "line", "mid"):
        out = tmp_path / how
        out.mkdir()
        before = seen_to["now"][0] if seen_to else {}
        with clip_path.aiming(how, people, SIZE, before) if before else nullcontext([]) as given:  # fmt: skip
            path = clip_path.choose(clip, field, holed, people, out)
        camera = json.loads((out / "clip-framer-camera-path.json").read_text())
        seen_to[how] = path, camera["frames"], given
    now, line, mid = (seen_to[how][0] for how in ("now", "line", "mid"))
    new = [str(t) for t in seen_to["line"][2]]
    assert new and seen_to["mid"][2] == seen_to["line"][2]
    for other in (line, mid):
        assert {t: p for t, p in other.items() if t not in new} == {t: p for t, p in now.items() if t not in new}  # fmt: skip
    assert not any(now.get(t, ("", "", ""))[2] == "chosen" for t in new)
    assert all(line[t][:2] != mid[t][:2] for t in new)
    steps = np.diff([line[t][:2] for t in new], axis=0)  # one straight line, evenly
    assert len(steps) > 5 and np.allclose(steps, steps[0], atol=1e-6)
    assert len({json.dumps(frames) for _, frames, _ in seen_to.values()}) == 3
    # a hole at the end: with players the camera does as before, without a single one it stays at the last place
    ends = {t: [] if int(t) >= 1040 else rows for t, rows in finds.items()}
    for crowd in (people, dict.fromkeys(people, [])):
        tracks = []
        for how in ("now", "line"):
            out = tmp_path / f"end-{how}-{any(crowd.values())}"
            out.mkdir()
            aim = clip_path.aiming(how, crowd, SIZE, tracks[0]) if tracks else nullcontext([])  # fmt: skip
            with aim as given:
                tracks.append(clip_path.choose(clip, field, ends, crowd, out, crowd="beside"))  # fmt: skip
        if any(crowd.values()):
            assert tracks[0] == tracks[1] and not given
        else:
            held = [tracks[1][str(t)][:2] for t in range(1160, 1200, 4)]
            assert given and all(xy == held[0] for xy in held)
    # the camera finds its way without a single player, and so does the ball
    out = tmp_path / "nobody"
    out.mkdir()
    nobody = dict.fromkeys(people, [])
    path = clip_path.choose(clip, field, finds, nobody, out, crowd="beside")
    assert len(path) > 200
    camera = json.loads((out / "clip-framer-camera-path.json").read_text())
    assert len(camera["frames"]) == 1200
    from video_grouper.inference import experiment_framer

    assert experiment_framer.blank_bounds.__name__ == "blank_bounds"  # put back


def test_the_finished_path_is_checked_at_a_tile_and_chosen_again(tmp_path, mock_file_system, monkeypatch):  # fmt: skip
    """For four seconds a bag looks better to the first finder than the ball. The second finder sees nothing there, and for four other seconds
    only it sees the ball."""
    game = {"game_id": "g", "source_sha256": "g", "size": SIZE, "n": 800, "fps": 20.0}
    monkeypatch.setattr(clip_path, "read_game", lambda folder: (game, {"samples": []}))
    looks = range(0, 800, 8)
    ball = {t: [3000.0 + t, 600.0, 0.5] for t in looks}
    bag, spot = [5500.0, 900.0, 0.9], [1000.0, 700.0, 0.4]
    first = {str(t): [bag, ball[t]] if 200 <= t < 280 else [spot] if 400 <= t < 480 else [ball[t]] for t in looks}  # fmt: skip
    second = {str(t): [[*ball[t][:2], 0.8]] for t in looks}
    rows = write(tmp_path / "first.json", {"frames": first, "people": first})
    other = write(tmp_path / "second.json", {"frames": second})
    field = write(tmp_path / "field.json", {"polygon": FIELD})
    calls = []

    def choose(clip, field, finds, *more):
        calls.append(finds)
        return {t: [*max(f, key=lambda r: r[2])[:2], "chosen"] for t, f in finds.items() if f}  # fmt: skip

    monkeypatch.setattr(clip_path, "choose", choose)
    args = ["--game-dir", tmp_path, "--field", field, "--players", rows, "--finds"]
    args += [rows, "--every", 8, "--check", other, "--out", tmp_path / "out"]
    clip_path.main([str(a) for a in args])
    receipt = json.loads((tmp_path / "out" / "cpu-receipt.json").read_text())
    did = receipt["checked"]
    # a tile at every look, then at the ten where the path went to the ball, which was in no tile there
    assert did["tiles_by_round"] == [100, 10, 0] and did["tiles"] == 110
    assert {208, 240, 264, 440} <= set(did["refused_first"])
    assert 216 not in did["refused_last"] and 440 in did["refused_last"]
    # the first finder never saw the ball around 440: the whole field is asked for once there
    assert list(receipt["asked"].values()) == [{"why": "refused", "round": 3}]
    (t,) = receipt["asked"]
    assert 400 <= int(t) < 480 and did["never_checked"] == 0
    given = json.loads((tmp_path / "out" / "looks.json").read_text())["frames"]
    assert given[t] == second[t] and given["216"] == second["216"]
    assert len(calls) == receipt["choosings"] == 4
    with pytest.raises(SystemExit, match="alone"):
        clip_path.main([str(a) for a in [*args[:-1], tmp_path / "no", "--ask", other]])


def test_the_path_is_chosen_again_with_a_tile_between_two_looks(tmp_path, mock_file_system, monkeypatch):  # fmt: skip
    game = {"game_id": "g", "source_sha256": "g", "size": SIZE, "n": 1200, "fps": 20.0}
    monkeypatch.setattr(clip_path, "read_game", lambda folder: (game, {"samples": []}))
    # two parts with a hole between them; nothing is found from 80 to 104, which is too long to be filled in
    looks = [*range(0, 200, 8), *range(800, 1000, 8)]
    first = {str(t): [] if 80 <= t <= 104 else [[3000.0 + t, 600.0, 0.5]] for t in looks}  # fmt: skip
    people = {str(t): [[t, 0, t + 9, 9]] for t in range(0, 1200, 4)}
    # the other finder sees the ball, a thing 281 px away and a surer one within the tile
    other = {str(t): [[3000.0 + t, 610.0, 0.4], [3000.0 + t + 281, 600.0, 0.9], [3000.0 + t, 880.0, 0.7]] for t in range(0, 1200, 4)}  # fmt: skip
    rows = write(tmp_path / "first.json", {"frames": first})
    tiles = write(tmp_path / "second.json", {"frames": other, "people": people})
    field = write(tmp_path / "field.json", {"polygon": FIELD})
    calls = []

    def choose(clip, field, finds, people, *more):
        calls.append((finds, people))
        return {t: [*f[-1][:2], "chosen"] for t, f in finds.items() if f}

    monkeypatch.setattr(clip_path, "choose", choose)
    args = ["--game-dir", tmp_path, "--field", field, "--players", tiles, "--finds", rows]  # fmt: skip
    args += ["--every", 8, "--players-every", 4, "--between", tiles]
    clip_path.main([str(a) for a in [*args, "--out", tmp_path / "out"]])
    (_, before), (finds, after) = calls
    between = [t for t in map(int, finds) if t % 8]
    assert list(map(int, finds)) == sorted(map(int, finds))
    assert between == [*range(4, 192, 8), *range(804, 992, 8)]
    assert {t: f for t, f in finds.items() if int(t) % 8 == 0} == first
    assert finds["12"] == [[3012.0, 880.0, 0.7], [3012.0, 610.0, 0.4]]
    assert [t for t in between if not finds[str(t)]] == [76, 84, 92, 100, 108]
    assert all(after[str(t)] == before[str(t - 4)] for t in between)
    receipt = json.loads((tmp_path / "out" / "cpu-receipt.json").read_text())
    assert receipt["between"] == {"looks": 48, "without a place": 5, "without a find": 5}  # fmt: skip
    assert (receipt["every"], receipt["players_every"], receipt["choosings"]) == (4, 8, 2)  # fmt: skip
    assert receipt["looks"] == len(looks) + 48
    # no search for players at all: neither at the looks nor between them
    args[args.index("--players-every") + 1] = 0
    clip_path.main([str(a) for a in [*args, "--out", tmp_path / "none"]])
    assert [f for f, _ in calls[2:]] == [f for f, _ in calls[:2]]
    assert all(p == [] for _, people in calls[2:] for p in people.values())
    assert [p.keys() for _, p in calls[2:]] == [p.keys() for _, p in calls[:2]]
    receipt = json.loads((tmp_path / "none" / "cpu-receipt.json").read_text())
    assert (receipt["every"], receipt["players_every"]) == (4, 0)
    with pytest.raises(SystemExit, match="need the players"):
        clip_path.main([str(a) for a in [*args, "--strike-outside", 5, "--out", tmp_path / "no"]])  # fmt: skip
    with pytest.raises(SystemExit, match="between goes alone"):
        clip_path.main([str(a) for a in [*args, "--ask", tiles, "--out", tmp_path / "no"]])  # fmt: skip
    with pytest.raises(SystemExit, match="looks between"):
        clip_path.main([str(a) for a in [*args[:-1], rows, "--out", tmp_path / "no"]])


def test_a_weak_find_after_a_restart_or_a_break_must_be_confirmed():
    def bad(scores, links, hare_at=(), gap=0.4, choice=None):
        n = len(scores)
        rows = [np.array([[1000.0 + 10 * k, 500.0, s]]) for k, s in enumerate(scores)]
        times = np.arange(n) * gap
        choice = [0] * n if choice is None else choice
        hare = [[[1040.0 + 10 * k, 520.0, 0.1]] if k in hare_at else [] for k in range(n)]  # fmt: skip
        return [k for k, _ in clip_path.unconfirmed(times, rows, np.array(choice), np.array(links, bool), hare)]  # fmt: skip

    on, off = True, False
    # strong finds pass, and so do weak ones linked to them
    assert bad([0.5, 0.2, 0.2, 0.2], [off, on, on, on]) == []
    # a restart on a weak run without the other finder: all of it goes, up to the first strong one
    assert bad([0.5, 0.2, 0.2, 0.2, 0.3, 0.2], [off, off, on, on, on, on]) == [1, 2, 3]
    # confirmed: two of the next three looks linked, the other finder at one of them, not at its own look
    assert bad([0.5, 0.2, 0.2, 0.2], [off, off, on, on], [3]) == []
    assert bad([0.5, 0.2, 0.2, 0.2, 0.2, 0.2], [off, off, on, on, on, on], [1]) == [1, 2, 3, 4, 5]  # fmt: skip
    # the other finder is there, but the path goes elsewhere after one look
    assert bad([0.5, 0.2, 0.2, 0.9], [off, off, on, off], [2, 3]) == [1, 2]
    # one of three missed is allowed, two are not
    assert bad([0.5, 0.2, 0.0, 0.2, 0.2], [off, off, off, on, on], [4], choice=[0, 0, -1, 0, 0]) == []  # fmt: skip
    assert bad([0.5, 0.2, 0.0, 0.0, 0.2], [off, off, off, off, on], [4], choice=[0, 0, -1, -1, 0]) == [1, 4]  # fmt: skip
    # what comes after half-time confirms nothing before it
    rows = [np.array([[1000.0, 500.0, s]]) for s in (0.5, 0.2, 0.9, 0.9)]
    hare = [[[1000.0, 500.0, 0.5]]] * 4
    for times, bad_ones in (([0, 0.4, 0.8, 1.2], []), ([0, 0.4, 900, 900.4], [(1, 0)])):
        links = np.array([off, off, on, on])
        assert clip_path.unconfirmed(np.array(times), rows, np.zeros(4, int), links, hare) == bad_ones  # fmt: skip
    # a link over more than a second is a break
    assert bad([0.5, 0.2, 0.2, 0.2], [off, on, on, on], gap=1.1) == [1, 2, 3]


def test_a_find_outside_the_outline_must_be_confirmed_and_move():
    def bad(x, scores, outside, links=None, hare=True):
        n = len(x)
        rows = [np.array([[float(v), 500.0, s]]) for v, s in zip(x, scores, strict=True)]  # fmt: skip
        links = [k > 0 for k in range(n)] if links is None else links
        there = [r[:, :3].tolist() if hare else [] for r in rows]
        wide = [np.array([10.0 if o else 0.0]) for o in outside]
        return [k for k, _ in clip_path.unconfirmed(np.arange(n) * 0.4, rows, np.zeros(n, int), np.array(links, bool), there, wide)]  # fmt: skip

    out, still, moves = [False] + [True] * 5, [0, 9, 9, 9, 9, 9], [0, 20, 40, 60, 80, 100]  # fmt: skip
    # a thing at rest outside goes although it is linked, not weak by the other measure and seen by both; one that moves stays to its end
    assert bad(still, [0.6] + [0.4] * 5, out) == [1, 2, 3, 4, 5]
    assert bad(moves, [0.6] + [0.4] * 5, out) == []
    assert bad(moves, [0.6] + [0.4] * 5, out, hare=False) == [1, 2, 3, 4, 5]
    # exactly a width is not enough, 0.5 passes by itself and inside the outline nothing changes
    assert bad([0, 5, 10, 15, 20, 25], [0.6] + [0.4] * 5, out) == []
    assert bad([0, 0, 4, 7, 10, 10], [0.6] + [0.4] * 5, out) == [1, 2, 3, 4, 5]
    assert bad(still, [0.6] + [0.5] * 5, out) == []
    assert bad(still, [0.6] + [0.4] * 5, [False] * 6) == []
    # the looks that confirmed a moving one are confirmed; what rests behind them is not
    assert bad([0, 20, 40, 60, 80, 80, 80, 80, 80], [0.6] + [0.4] * 8, [False] + [True] * 8) == [7, 8]  # fmt: skip


def test_how_wide_the_ball_is_at_a_place_outside_the_outline():
    from tests.test_flight_arc import LENGTH, WIDTH, PanoramaCamera
    from video_grouper.inference.world_geometry import _touchline_world_points

    camera = PanoramaCamera()
    ground = _touchline_world_points(LENGTH, WIDTH)
    outline = camera.pixels(np.column_stack([ground, np.zeros(len(ground))]))
    within = camera.pixels(np.array([[LENGTH / 2, WIDTH / 2, 0.0]]))[0]
    lowest = outline[outline[:, 1].argmax()]
    places = [within, [lowest[0], lowest[1] + 50], [within[0], 1.0]]
    got = clip_path.widths_outside(places, outline.tolist(), SIZE)
    assert got[0] == 0 and (got[1:] >= 6).all() and np.isfinite(got).all()
    assert clip_path.widths_outside([within], outline.tolist(), SIZE).tolist() == [0.0]


def test_the_path_is_chosen_again_without_what_nobody_confirms(tmp_path, mock_file_system, monkeypatch):  # fmt: skip
    pytest.importorskip("scipy")
    from tests.test_flight_arc import LENGTH, WIDTH, PanoramaCamera
    from video_grouper.inference.world_geometry import _touchline_world_points

    camera = PanoramaCamera()

    def seen(x, y):
        return [float(v) for v in camera.pixels(np.array([[x, y, 0.0]]))[0]]

    ground = _touchline_world_points(LENGTH, WIDTH)
    outline = camera.pixels(np.column_stack([ground, np.zeros(len(ground))]))
    field = write(tmp_path / "field.json", {"polygon": outline.tolist()})
    looks = range(0, 1600, 8)
    # the ball rolls, is lost for 16 s, and meanwhile something weak creeps along far away
    ball = {t: [*seen(20 + t / 200, 25), 0.8, 14.0] for t in looks}
    thing = {t: [*seen(70 + t / 100, 30), 0.25, 14.0] for t in looks}
    finds = {str(t): [thing[t]] if 480 <= t < 800 else [ball[t]] for t in looks}
    edge = (seen(50, 27)[0], thing[480][0] > ball[480][0])
    people = {t: [] for t in finds}
    clip = {"size": SIZE, "n": 1600, "fps": 20.0}

    def run(name, hare=None):
        out = tmp_path / name
        out.mkdir()
        with clip_path.wary(hare) if hare else nullcontext({}) as did:
            return clip_path.choose(clip, field, finds, people, out, crowd="beside"), did  # fmt: skip

    def at_thing(path):
        return [
            t
            for t, p in path.items()
            if p[2] == "chosen" and (p[0] > edge[0]) == edge[1]
        ]

    before, _ = run("before")
    assert len(at_thing(before)) > 20
    after, did = run("alone", {t: [ball[t]] for t in looks})
    assert not at_thing(after) and did["rounds"] >= 1
    # all of them of the weak run; its last few are not worth a restart by themselves
    assert {s[0] for s in did["taken off"]} <= set(range(480, 800, 8))
    assert len(did["taken off"]) > 20
    assert {t: p for t, p in after.items() if not 400 <= int(t) < 900} == {t: p for t, p in before.items() if not 400 <= int(t) < 900}  # fmt: skip
    # the Hare sees the thing too: nothing changes
    same, did = run("both", {t: [ball[t], thing[t]] for t in looks})
    assert same == before and did["taken off"] == [] and did["rounds"] == 0
    # a chooser that never settles is refused
    monkeypatch.setattr(clip_path, "WARY_ROUNDS", 0)
    with pytest.raises(SystemExit, match="unconfirmed finds after 0 rounds"):
        run("never", {t: [ball[t]] for t in looks})
    monkeypatch.undo()
    # the same through the program itself, from files
    game = {"game_id": "g", "source_sha256": "g", **clip}
    monkeypatch.setattr(clip_path, "read_game", lambda folder: (game, {"samples": []}))
    rows = write(tmp_path / "finds.json", {"frames": finds, "people": people})
    alone = write(tmp_path / "hare.json", {"frames": {str(t): [ball[t]] for t in looks}})  # fmt: skip
    args = ["--game-dir", tmp_path, "--field", field, "--players", rows, "--finds", rows, "--every", 8]  # fmt: skip
    args += ["--crowd", "beside", "--framing", "wide45"]
    clip_path.main([str(a) for a in [*args, "--wary", alone, "--out", tmp_path / "main"]])  # fmt: skip
    path = json.loads((tmp_path / "main" / "hare-track-evidence.json").read_text())["final"]  # fmt: skip
    receipt = json.loads((tmp_path / "main" / "cpu-receipt.json").read_text())
    assert not at_thing(path) and len(receipt["wary"]["taken off"]) > 20
    assert 0 < receipt["wary"]["seconds"] < receipt["choose_seconds"]
    assert receipt["wary"]["finds outside the outline before and after"] is None
    clip_path.main([str(a) for a in [*args, "--wary-field", "--wary", alone, "--out", tmp_path / "field"]])  # fmt: skip
    receipt = json.loads((tmp_path / "field" / "cpu-receipt.json").read_text())
    assert receipt["wary"]["finds outside the outline before and after"] == [0, 0]
    # the camera on the line over the gaps: the same path, the same finds taken off
    first = tmp_path / "main"
    line = ["--wary", alone, "--aim", "line", "--of", first, "--out", tmp_path / "line"]
    clip_path.main([str(a) for a in [*args, *line]])
    assert json.loads((tmp_path / "line" / "hare-track-evidence.json").read_text())["final"] == path  # fmt: skip
    again = json.loads((tmp_path / "line" / "cpu-receipt.json").read_text())
    taken = json.loads((first / "cpu-receipt.json").read_text())["wary"]["taken off"]
    assert again["wary"]["taken off"] == taken and again["aimed"]["looks"] > 0
    with pytest.raises(SystemExit, match="is another|other finds are taken off"):
        clip_path.main([str(a) for a in [*args, *line[2:-1], tmp_path / "no-line"]])
    # its gaps filled from another path, here the one with the thing: the finds that path has are as they were
    clip_path.main([str(a) for a in [*args, "--out", tmp_path / "plain"]])
    fill = ["--wary", alone, "--fill", first, tmp_path / "plain", "--out", tmp_path / "fill"]  # fmt: skip
    clip_path.main([str(a) for a in [*args, *fill]])
    filled = json.loads((tmp_path / "fill" / "hare-track-evidence.json").read_text())["final"]  # fmt: skip
    new = {t for t, p in filled.items() if p[2] == "filled"}
    assert len(new) > 20 and all((filled[t][0] > edge[0]) == edge[1] for t in new)
    assert {t: p for t, p in filled.items() if t not in new} == {t: p for t, p in path.items() if t not in new}  # fmt: skip
    again = json.loads((tmp_path / "fill" / "cpu-receipt.json").read_text())
    assert again["wary"]["taken off"] == taken and again["filled"]["looks"] == len(new)
    with pytest.raises(SystemExit, match="other finds are taken off"):
        clip_path.main([str(a) for a in [*args, *fill[2:-1], tmp_path / "no-fill"]])
    with pytest.raises(SystemExit, match="wary-field needs"):
        clip_path.main([str(a) for a in [*args, "--wary-field", "--out", tmp_path / "no"]])  # fmt: skip
    with pytest.raises(SystemExit, match="wary goes alone"):
        clip_path.main([str(a) for a in [*args, "--wary", alone, "--strike-outside", 5, "--out", tmp_path / "no"]])  # fmt: skip


def test_a_hole_of_any_length_gets_a_straight_line_but_not_half_time():
    nan = float("nan")
    frames = [0, 8, 16, 24, 32, 40, 1000, 1008, 1016]
    x = [nan, 100, nan, nan, nan, 140, nan, 200, nan]
    xy = [[v, 2 * v] for v in x]
    sure = [0.0 if v != v else 1.0 for v in x]
    got, how_sure, given = clip_path.across(frames, [t / 20 for t in frames], xy, sure, 1.0)  # fmt: skip
    assert got[2:5].tolist() == [[110, 220], [120, 240], [130, 260]]
    assert how_sure.round(2).tolist() == [0, 1, 0.6, 0.3, 0.6, 1, 0, 1, 0]
    assert given.tolist() == [2 <= n <= 4 for n in range(9)]
    assert np.isnan(got[[0, 6, 8]]).all()
    # held at the ends of each half: 40 is followed by half-time, 1000 comes before a find
    x[5], sure[5] = nan, 0.0
    xy = [[v, 2 * v] for v in x]
    frames[4], x[4] = 32, 130
    xy[4], sure[4] = [130, 260], 1.0
    got, how_sure, given = clip_path.across(frames, [t / 20 for t in frames], xy, sure, 1.0, True)  # fmt: skip
    assert got[:, 0].tolist() == [100, 100, 110, 120, 130, 130, 200, 200, 200]
    assert how_sure.round(2).tolist() == [0.3, 1, 0.6, 0.6, 1, 0.3, 0.3, 1, 0.3]
    assert given.tolist() == [True, False, True, True, False, True, True, False, True]


def test_the_camera_alone_is_planned_anew_and_the_path_stays(tmp_path, mock_file_system, monkeypatch):  # fmt: skip
    game = {"game_id": "g", "source_sha256": "g", "size": SIZE, "n": 1200, "fps": 20.0}
    monkeypatch.setattr(clip_path, "read_game", lambda folder: (game, {"samples": []}))
    looks = range(0, 400, 8)
    mine = {str(t): [] if 160 <= t <= 200 else [[3000.0 + t, 600.0, 0.5]] for t in looks}  # fmt: skip
    field = write(tmp_path / "field.json", {"polygon": FIELD})
    given: list = []

    def choose(clip, field, finds, *more):
        path = {t: [*f[0][:2], "chosen"] for t, f in finds.items() if f}
        return path | {t: [1.0, 1.0, "interp"] for t in finds if given and t not in path}  # fmt: skip

    @contextmanager
    def aiming(how, people, size, path):
        given.append((how, size))
        yield [int(t) for t in mine if t not in path]
        given.clear()

    monkeypatch.setattr(clip_path, "choose", choose)
    monkeypatch.setattr(clip_path, "aiming", aiming)

    def run(name, finds, *more):
        rows = write(tmp_path / f"{name}.json", {"frames": finds, "people": dict.fromkeys(finds, [])})  # fmt: skip
        out = tmp_path / "out" / name
        args = ["--game-dir", tmp_path, "--field", field, "--players", rows, "--finds", rows]  # fmt: skip
        clip_path.main([str(a) for a in [*args, "--every", 8, *more, "--out", out]])
        return [json.loads((out / f"{n}.json").read_text()) for n in ("hare-track-evidence", "cpu-receipt")]  # fmt: skip

    (tmp_path / "out").mkdir()
    first, _ = run("first", mine)
    same = ("--aim", "mid", "--of", tmp_path / "out" / "first")
    path, receipt = run("mid", mine, *same)
    assert path == first and receipt["choosings"] == 1
    assert receipt["aimed"] == {
        "how": "mid",
        "looks": 6,
        "of": "first",
        "held before": 0,
    }
    other = {t: [[4000.0, 700.0, 0.5]] for t in mine}
    with pytest.raises(SystemExit, match="is another"):
        run("wrong", other, *same)
    with pytest.raises(SystemExit, match="go together"):
        run("no", mine, "--aim", "line")
    with pytest.raises(SystemExit, match="so does --aim"):
        run("no", mine, *same, "--strike-outside", 5)


def test_a_look_without_a_position_gets_the_one_of_the_other_path(tmp_path, mock_file_system, monkeypatch):  # fmt: skip
    game = {"game_id": "g", "source_sha256": "g", "size": SIZE, "n": 1200, "fps": 20.0}
    monkeypatch.setattr(clip_path, "read_game", lambda folder: (game, {"samples": []}))
    looks = list(range(0, 400, 8))
    # nothing at 80, which a straight line goes over, and from 160 to 200
    mine = {str(t): [] if t == 80 or 160 <= t <= 200 else [[3000.0 + t, 600.0, 0.5]] for t in looks}  # fmt: skip
    # the other one sees another thing, but nothing at 176 and from 192 on
    others = {str(t): [] if t == 176 or t >= 192 else [[5000.0, 700.0, 0.5]] for t in looks}  # fmt: skip
    people = {str(t): [] for t in looks}
    field = write(tmp_path / "field.json", {"polygon": FIELD})

    def choose(clip, field, finds, *more):
        return {t: [*f[0][:2], "chosen"] for t, f in finds.items() if f}

    monkeypatch.setattr(clip_path, "choose", choose)

    def run(name, finds, *more):
        rows = write(tmp_path / f"{name}.json", {"frames": finds, "people": people})
        out = tmp_path / "out" / name
        args = ["--game-dir", tmp_path, "--field", field, "--players", rows, "--finds", rows]  # fmt: skip
        clip_path.main([str(a) for a in [*args, "--every", 8, *more, "--out", out]])
        path = json.loads((out / "hare-track-evidence.json").read_text())["final"]
        return path, json.loads((out / "cpu-receipt.json").read_text())

    (tmp_path / "out").mkdir()
    first, _ = run("first", mine)
    run("other", others)
    both = ("--fill", tmp_path / "out" / "first", tmp_path / "out" / "other")
    path, receipt = run("filled", mine, *both)
    new = {t: p for t, p in path.items() if t not in first}
    assert new == {str(t): [5000.0, 700.0, "filled"] for t in (160, 168, 176, 184)}
    assert {t: p for t, p in path.items() if t not in new} == first
    assert list(map(int, path)) == sorted(map(int, path))
    assert receipt["choosings"] == 2
    assert receipt["filled"] == {"looks": 4, "from": "other"}
    # another path than the one to be filled is refused, and so are other options
    with pytest.raises(SystemExit, match="is another"):
        run("wrong", others, *both)
    with pytest.raises(SystemExit, match="fill goes alone"):
        run("no", mine, *both, "--strike-outside", 5)


@pytest.mark.parametrize("keeps", [False, True])
def test_a_ball_behind_twelve_better_things_comes_back_when_they_are_dropped(tmp_path, mock_file_system, monkeypatch, keeps):  # fmt: skip
    """The list of a look is cut to twelve after the check, not before."""
    game = {"game_id": "g", "source_sha256": "g", "size": SIZE, "n": 800, "fps": 20.0}
    monkeypatch.setattr(clip_path, "read_game", lambda folder: (game, {"samples": []}))
    things = [[3000.0 + 10 * k, 600.0, 0.9 - k / 100] for k in range(12)]
    ball = [2900.0, 600.0, 0.5]
    first = {str(t): [*things, ball] for t in range(0, 800, 8)}
    second = {t: [[*ball[:2], 0.3]] for t in first}
    rows = write(tmp_path / "first.json", {"frames": first, "people": first})
    other = write(tmp_path / "second.json", {"frames": second})
    field = write(tmp_path / "field.json", {"polygon": FIELD})
    lists, tops = [], []

    def choose(clip, field, finds, *more):
        lists.append(finds["80"])
        tops.append(more[-1])
        return {t: [*f[0][:2], "chosen"] for t, f in finds.items() if f}

    monkeypatch.setattr(clip_path, "choose", choose)
    args = ["--game-dir", tmp_path, "--field", field, "--players", rows, "--finds", rows]  # fmt: skip
    args += ["--every", 8, "--out", tmp_path / "out"]
    if keeps:
        with pytest.raises(SystemExit, match="goes with --check"):
            clip_path.main([str(a) for a in [*args, "--check-keeps-scores"]])
    else:  # a longer list reaches the chooser whole
        with pytest.raises(SystemExit, match="--top is 1 or more"):
            clip_path.main([str(a) for a in [*args, "--top", 13, "--check", other]])
        clip_path.main([str(a) for a in [*args[:-1], tmp_path / "long", "--top", 13]])
        assert lists.pop() == [*things, ball] and tops.pop() == 13
        receipt = json.loads((tmp_path / "long" / "cpu-receipt.json").read_text())
        assert receipt["finds_a_look"] == 13
    args += ["--check", other] + ["--check-keeps-scores"] * keeps
    clip_path.main([str(a) for a in args])
    assert lists[0] == things  # the first path is that of the finder alone
    given = json.loads((tmp_path / "out" / "looks.json").read_text())["frames"]
    assert given["80"] == [[*ball[:2], 0.5 if keeps else 0.3]]


SQUARE = [[0, 0], [4000, 0], [4000, 2000], [0, 2000]]


def held(lost, places=None, on_again=(), n=300, frames=None, edge=100.0):
    """The holds of a track with a look every 0.4 s that is on a find except at the looks ``lost`` = [first, end)."""
    on = np.ones(n, bool)
    on[lost[0] : lost[1]] = False
    on[list(on_again)] = True
    xy = np.tile([edge, 1000.0], (n, 1))
    for k, at in (places or {}).items():
        xy[k] = at
    frames = np.arange(n) * 8 if frames is None else frames
    return clip_path.exits(frames, frames / 20, on, xy, SQUARE)


def test_the_camera_is_held_where_the_ball_left_the_field():
    # the last find is look 9, the next is look 20: held to 1 s before it, then the place it comes back at
    (h,) = held((10, 20))
    assert (h["from"], h["place"], h["back"]) == (9, (100.0, 1000.0), 20)
    assert h["held"] == list(range(10, 18)) and h["ahead"] == [18, 19]
    # 150 px inside or outside the outline and no more; 2 s without a find and no less
    assert held((10, 20), edge=150.0) and held((10, 20), edge=-150.0)
    assert not held((10, 20), edge=151.0) and not held((10, 20), edge=-151.0)
    assert held((10, 14)) and not held((10, 13))
    # lone finds and pairs in between do not end it, three in a row do; no new hold begins before that
    (h,) = held((10, 60), {25: (100.0, 900.0)}, on_again=(25, 40, 41, *range(50, 60)))
    assert (h["place"], h["back"], h["held"][-1]) == ((100.0, 1000.0), 50, 47)
    # but a find within 2 s is no gap, wherever the track goes on from there
    assert not held((10, 16), {12: (2000.0, 1000.0)}, on_again=(12,))
    # at most 60 s, and then nothing is said of where the ball comes back
    (h,) = held((10, 200))
    assert h["held"] == list(range(10, 160)) and h["ahead"] == [] and h["back"] == 200


def test_no_hold_goes_over_half_time():
    frames = np.arange(300) * 8
    frames[30:] += 5000
    (h,) = held((20, 40), frames=frames)
    assert h["held"] == list(range(20, 30)) and (h["ahead"], h["back"]) == ([], None)
    # a track that ends with the half does not hold where only one look is left
    assert not held((29, 40), frames=frames)
    # and at the end of the recording it stays to the last look
    (h,) = held((290, 300))
    assert h["held"] == list(range(290, 300)) and h["back"] is None


def test_holding_moves_the_camera_and_not_the_ball(tmp_path, mock_file_system, monkeypatch):  # fmt: skip
    """The ball rolls over the right end and comes back there 14 s later, while the players and a spare ball are at the other end."""
    pytest.importorskip("scipy")
    from tests.test_flight_arc import LENGTH, WIDTH, PanoramaCamera
    from video_grouper.inference import continuity_recovery
    from video_grouper.inference.world_geometry import _touchline_world_points

    camera = PanoramaCamera()

    def seen(x, y):
        return [float(v) for v in camera.pixels(np.array([[x, y, 0.0]]))[0]]

    ground = _touchline_world_points(LENGTH, WIDTH)
    outline = camera.pixels(np.column_stack([ground, np.zeros(len(ground))]))
    field = write(tmp_path / "field.json", {"polygon": outline.tolist()})
    finds, people = {}, {}
    for t in range(0, 1200, 8):
        x = LENGTH - 20 + t / 20 if t <= 400 else LENGTH - (t - 680) / 40
        finds[str(t)] = [] if 400 < t < 680 else [[*seen(x, 30), 0.8, 14.0]]
        if t == 520:  # a lone find elsewhere
            finds[str(t)] = [[*seen(30, 30), 0.35, 14.0]]
        near = 25 if 400 < t < 680 else min(x, LENGTH - 10)
        feet = [seen(near + dx, 30 + dy) for dx in (-9, -3, 3, 9) for dy in (-8, 0, 8)]
        people[str(t)] = [[u - 20, v - 90, u + 20, v] for u, v in feet]
    clip = {"size": (7680, 2160), "n": 1200, "fps": 20.0}
    game = {"game_id": "g", "source_sha256": "g", **clip}
    monkeypatch.setattr(clip_path, "read_game", lambda folder: (game, {"samples": []}))
    rows = write(tmp_path / "finds.json", {"frames": finds, "people": people})
    args = ["--game-dir", tmp_path, "--field", field, "--players", rows, "--finds", rows, "--every", 8, "--crowd", "beside", "--framing", "wide45"]  # fmt: skip
    clip_path.main([str(a) for a in [*args, "--out", tmp_path / "now"]])
    clip_path.main([str(a) for a in [*args, "--aim", "exit", "--of", tmp_path / "now", "--out", tmp_path / "hold"]])  # fmt: skip
    clip_path.main([str(a) for a in [*args, "--aim", "exit-back", "--of", tmp_path / "now", "--out", tmp_path / "back"]])  # fmt: skip
    path, middle = {}, {}
    for n in ("now", "hold", "back"):
        path[n] = json.loads((tmp_path / n / "hare-track-evidence.json").read_text())["final"]  # fmt: skip
        frames = json.loads((tmp_path / n / "clip-framer-camera-path.json").read_text())["frames"]  # fmt: skip
        middle[n] = np.array(frames)[:, 0]
    aimed = json.loads((tmp_path / "hold" / "cpu-receipt.json").read_text())["aimed"]
    (h,) = aimed["holds"]
    assert path["now"] == path["hold"] and aimed["how"] == "exit"
    assert (h["from"], h["back"]) == (400, 680) and h["held"][0] == 408
    assert aimed["looks"] == len(h["held"]) + len(h["ahead"]) == 34
    place = h["place"][0]
    # in pixels of a picture 7680 wide for 180 degrees: within 10 degrees of the place all the time
    assert np.abs(middle["hold"][420:660] - place).max() < 430
    assert np.abs(middle["now"][420:660] - place).max() > np.abs(middle["hold"][420:660] - place).max()  # fmt: skip
    # it comes back at the place it left at, so the hold is kept
    again = json.loads((tmp_path / "back" / "cpu-receipt.json").read_text())["aimed"]
    assert again == {**aimed, "how": "exit-back"} and path["back"] == path["now"]
    assert (middle["back"] == middle["hold"]).all()
    assert continuity_recovery.recover_track.__name__ == "recover_track"  # put back


def test_a_hold_is_kept_only_where_the_ball_comes_back(monkeypatch):
    from video_grouper.inference import continuity_recovery

    monkeypatch.setattr(continuity_recovery, "recover_track", lambda f, t, a, xy, sure, **o: (xy, sure, []))  # fmt: skip
    frames = np.arange(60) * 8
    for back, near_back, kept in ((250, False, 1), (250, True, 1), (251, False, 1), (251, True, 0), (None, False, 1), (None, True, 0)):  # fmt: skip
        xy, sure = np.tile([100.0, 1000.0], (60, 1)), np.ones(60)
        sure[10 : 60 if back is None else 20] = 0.0
        xy[20:] = [back or 100.0, 1000.0]
        with clip_path.holding(near_back) as given:
            got, how_sure, _ = continuity_recovery.recover_track(frames, frames / 20, None, xy, sure, polygon=SQUARE)  # fmt: skip
        assert len(given) == kept
        assert (how_sure[10:20] == clip_path.HELD_SURE).all() == bool(kept)
        if not kept:
            assert (got == xy).all() and (how_sure == sure).all()
