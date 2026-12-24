"""Synthetic film-tracking checks. No model sessions or source videos are needed."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from training.experiments.hare import film_tracking as film
from training.experiments.hare import follow


def test_cpu_session_uses_two_threads_and_no_gpu(monkeypatch):
    runtime = SimpleNamespace(
        SessionOptions=SimpleNamespace,
        InferenceSession=lambda path, **kwargs: (path, kwargs),
    )
    monkeypatch.setattr(film, "ort", runtime)
    path, settings = film.cpu_session("synthetic.onnx")
    assert path == "synthetic.onnx"
    assert settings["sess_options"].intra_op_num_threads == 2
    assert settings["providers"] == ["CPUExecutionProvider"]


def test_online_hare_registers_neighbors_and_preserves_native_pixels(
    tmp_path, monkeypatch
):
    spec = {
        "offsets": [-2, 0, 2],
        "crop": 8,
        "diff": True,
        "colour_all": False,
        "pos": True,
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"input": spec}), encoding="utf-8")
    inputs = []

    def run(names, feed):
        assert names == ["heat", "offset"]
        inputs.append(feed["crops"])
        heat = np.zeros((1, 1, 2, 2), np.float32)
        heat[0, 0, 1, 0] = 0.75
        return heat, np.zeros((1, 2, 2, 2), np.float32)

    def session(path):
        assert path == tmp_path / "hare.onnx"
        return SimpleNamespace(run=run)

    monkeypatch.setattr(film, "cpu_session", session)
    hare = film.OnlineHare(5, tmp_path)
    assert hare.keep == 58 and hare.frames.raw == 59 and hare.all_eligible_peaks
    assert hare(2, (10, 9)) is None and not inputs
    images = np.random.default_rng(9).integers(0, 256, (5, 18, 24, 3), np.uint8)
    # The left neighbor scales x, so composing the affines in reverse would
    # move its crop by two pixels. The right neighbor translates in both axes.
    for i, dx, dy, scale in [(0, 1, 3, 2), (2, 2, 1, 1), (4, 5, 0, 1)]:
        hare.accept(i, ((scale, 0, dx), (0, 1, dy)))
        hare.add(i, images[i])
    assert hare(2, (10, 9)) == (8, 11, 0.75)
    assert hare.last_crop == (6, 5, 8)
    assert hare.aligned_crops == 2
    crops = {
        -2: images[0, 7:15, 9:25:2],
        0: images[2, 5:13, 6:14],
        2: images[4, 4:12, 9:17],
    }
    expected = follow.build_input(crops, [-2, 0, 2], True, False, (6, 5, 24, 18))
    np.testing.assert_array_equal(inputs[0], expected[None])
    assert hare(2, (0, 0)) == (2, 6, 0.75)
    assert hare.last_crop == (0, 0, 8)
    # At the top edge, the first two rows of the translated future image agree.
    np.testing.assert_array_equal(inputs[1][0, 5, 0], inputs[1][0, 5, 1])
    assert hare(1, (0, 0)) is None and hare.last_peaks == []
    spec["offsets"] = [-1, 0, 1]
    manifest.write_text(json.dumps({"input": spec}), encoding="utf-8")
    with pytest.raises(ValueError, match="lookahead"):
        film.OnlineHare(5, tmp_path)


def test_a_lost_ball_is_searched_over_the_field_and_b_is_only_the_backup(monkeypatch):
    field = np.array([[100, 300], [1800, 300], [1800, 900], [100, 900]], np.float32)
    seen = {4: [(500.0, 600.0, 0.9), (505.0, 600.0, 0.4), (30.0, 20.0, 0.8)]}

    class Hare:
        frames = SimpleNamespace(selected=4)
        last_crop = (1, 2, 256)
        last_peaks = last_candidate_peaks = last_ranked_peaks = ["its own"]
        boxes = []

        def strip(self, t, box):
            self.boxes.append((t, box))
            self.frames.selected = t + 2
            self.last_crop = None
            self.last_peaks = self.last_candidate_peaks = seen.get(t, [])
            return (0, 0, 0)

    asked = []

    def backup(detector, frame, near, seconds):
        asked.append((near, seconds))
        return [(7.0, 8.0, 0.5)], "local"

    hare = Hare()
    search = film.FieldSearch(hare, field, (1920, 1080), backup)
    # one find per object, best first, and nothing far outside the field
    assert search(None, "f", None, 0.2) == ([(500.0, 600.0, 0.9)], "field")
    assert not asked and hare.frames.selected == 4
    assert hare.last_crop == (1, 2, 256) and hare.last_peaks == ["its own"]
    assert [b for _, b in hare.boxes] == search.strips
    hare.frames.selected = 9
    assert search("B", "f", (1, 2), 0.45) == ([(7.0, 8.0, 0.5)], "local")
    assert asked == [((1, 2), 0.45)] and search.passes == 2


def test_search_uses_native_index_and_records_all_attempts(monkeypatch):
    tile = film.TILE
    wall = 0.0
    monkeypatch.setattr(film, "perf_counter", lambda: wall)
    full = [(10, 10, 0.8, 3)]
    local = [(20, 20, 0.6, 4)]

    def detect(frame):
        nonlocal wall
        wall += 0.75
        return full

    def detect_tiles(frame, rectangle, origins):
        nonlocal wall
        assert origins == [(0, 0), (tile, 0)]
        assert rectangle == (0, 0, 2 * tile, tile)
        wall += 0.25
        return local

    detector = SimpleNamespace(
        origins=[(3 * tile, 0), (tile, 0), (0, 0)],
        detect=detect,
        _detect_tiles=detect_tiles,
    )
    times = [0, 0.3, 0.55, 9, 14.99, 15, 37]
    frames = film.IndexedFrames(10)
    for i in range(len(times)):
        frames.add(i, object())
    recovery = film.RecoverySearch()
    search = film.Search(detector, times, SimpleNamespace(frames=frames), recovery)
    near = (0.75 * tile, 0.25 * tile)
    assert search.detect(frames[0]) == full
    assert search.detect_near_first(frames[1], near) == local
    assert search.detect_near_first(frames[2], near) == []
    assert search.detect_near_first(frames[3], near) == local
    assert search.detect(frames[3]) == full
    assert search.detect(frames[4]) == []
    assert search.detect_near_first(frames[5], near) == local
    assert search.detect_near_first(frames[6], near) == full
    assert search.by_frame == {0: full, 1: local, 3: local + full, 5: local, 6: full}
    assert recovery.full_seconds == 2.25
    assert recovery.local_seconds == 0.75
    assert [r["source_us"] for r in search.scans] == [
        round(times[r["frame"]] * 1e6) for r in search.scans
    ]
    assert all(row["cached"] is False for row in search.scans)
    assert [
        (row["frame"], row["search_mode"], row["wall_s"]) for row in search.scans
    ] == [
        (0, "full", 0.75),
        (1, "local", 0.25),
        (2, "deferred", 0),
        (3, "local", 0.25),
        (3, "full", 0.75),
        (4, "deferred", 0),
        (5, "local", 0.25),
        (6, "full", 0.75),
    ]


def test_slow_and_fast_detectors_choose_the_same_frames_and_tiles(monkeypatch):
    def replay(delay, reverse):
        wall = 0.0
        monkeypatch.setattr(film, "perf_counter", lambda: wall)

        def detect(frame, *args):
            nonlocal wall
            wall += delay
            return [(frame, args[-1] if args else "all")]

        tile = film.TILE
        origins = [(0, 0), (tile, 0), (0, tile), (tile, tile)]
        detector = SimpleNamespace(
            origins=origins[::-1] if reverse else origins,
            detect=detect,
            _detect_tiles=detect,
        )
        recovery = film.RecoverySearch()
        calls = [
            recovery(detector, i, (tile, tile) if i % 3 else None, i / 20)
            for i in range(1801)
        ]
        return calls, recovery.full_seconds, recovery.local_seconds

    fast, full, local = replay(0.001, False)
    slow, slow_full, slow_local = replay(90, True)
    assert fast == slow
    assert fast[1] == ([(1, [(0, 0), (film.TILE, 0)])], "local")
    assert slow_full > full > 0 and slow_local > local > 0
    assert {mode for _, mode in fast} == {"full", "local", "deferred"}


def test_sample_ball_needs_measured_support_and_uses_best_matching_score():
    kinds = ["hare", "tortoise", "back", "outside", "local", "ring", "interp", "hare"]
    track = SimpleNamespace(
        out={i: (8, 7, kind) for i, kind in enumerate(kinds)},
        rows={i: [(8, 7, None), (10, 7, 0.3), (10, 8, 0.95)] for i in range(8)},
    )
    track.rows[2] = []
    track.rows[7] = [(8, 9.01, 0.85)]
    scans = {2: [(8, 7, 0.55)], 4: [(9, 7, 0.9)], 6: [(8, 7, 1.0)]}
    rows = film.sample_ball(track, scans, range(9), lambda xy: xy[0] + xy[1])
    assert rows == {
        i: [[8.0, 7.0, {2: 0.55, 4: 0.9}.get(i, 0.3), 15]] if i < 6 else []
        for i in range(9)
    }
    filtered = film.sample_ball(
        track, scans, range(9), lambda xy: sum(xy), withheld={0: (8, 7), 2: (90, 70)}
    )
    assert filtered == rows | {0: []}
    assert track.out[0] == (8, 7, "hare")


def test_camera_people_follow_clock_empty_measurements_and_earlier_ties():
    measured = {"1": [[2, 4, 6, 8]], "4": []}
    keys = list(map(str, range(6)))
    clock = [0, 0.1, 0.8, 0.9, 1, 1.1]
    people, audit = film.schedule_people(measured, keys, clock)
    assert list(people) == keys
    assert [v["source_frame"] for v in audit.values()] == [1, 1, 4, 4, 4, 4]
    assert audit["1"]["kind"] == audit["4"]["kind"] == "measured"
    assert people["2"] == [] and audit["2"]["kind"] == "proxy"
    assert audit["2"]["source_minus_target_s"] == pytest.approx(0.2)
    people["0"][0][0] = 0
    assert people["1"] == measured["1"] == [[2, 4, 6, 8]]
    _, ties = film.schedule_people({0: [], 2: []}, [1], [0.1, 0.2, 0.3])
    assert ties[1]["source_frame"] == 0


@pytest.mark.parametrize(
    ("measured", "grid", "clock"),
    [
        ({}, [0], [0]),
        ({0: [], "0": []}, [0], [0]),
        ({0: []}, [0, "0"], [0]),
        ({0: []}, [0], [0, 0]),
        ({0: []}, [0], [0, float("nan")]),
        ({1: []}, [0], [0]),
        ({0: []}, [-1], [0]),
    ],
)
def test_player_schedule_rejects_bad_clocks_or_ambiguous_keys(measured, grid, clock):
    with pytest.raises(ValueError):
        film.schedule_people(measured, grid, clock)
