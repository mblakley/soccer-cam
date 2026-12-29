"""The Hare pointer: tile choice, the second scoring, and the two readings."""

import json
from fractions import Fraction
from hashlib import sha256

import av
import numpy as np
import pytest

from video_grouper.inference import exit_hold, hare_confirm, hare_pointer, hare_search
from video_grouper.inference.hare_scorer import edge_px, rescore
from video_grouper.pipeline.base import StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps import ball_detect
from video_grouper.pipeline.steps.ball_select import BallSelectStepConfig
from video_grouper.pipeline.steps.clip_framer import empty_places
from video_grouper.utils.config import load_config

REAL_AV_OPEN = av.open  # before conftest mocks it

SQUARE = np.array([[0, 0], [2000, 0], [2000, 1000], [0, 1000]], np.float32)
ORIGINS = [(0, 0), (496, 0), (992, 0)]
WEIGHTS = {
    "constants": {
        "pers_px": 15,
        "far_s": 10,
        "sure": 0.3,
        "pers_eps": 0.001,
        "score_clip": [1e-4, 1 - 1e-4],
        "edge_clip_px": [-300, 300],
        "line_px": 20,
    },
    "features": ["logit_score", "log_pers3"],
    "forms": {
        "whole game": {
            "mean": [0, 0],
            "scale": [1, 1],
            "coef": [1.0, -1.0],
            "intercept": 0.0,
        }
    },
}


def test_holding_takes_the_tile_whose_centre_is_nearest():
    assert hare_pointer.holding(ORIGINS, 100, 100) == 0
    # in both of the first two tiles
    assert hare_pointer.holding(ORIGINS, 500, 100) == 0
    assert hare_pointer.holding(ORIGINS, 555, 100) == 1
    assert hare_pointer.holding(ORIGINS, 5000, 100) is None


def test_tiles_hold_the_best_finds_and_the_find_of_the_look_before():
    hare = [[1100, 10, 0.9], [100, 10, 0.1]]
    assert hare_pointer.tiles_of_look(ORIGINS, hare, [], 1) == [(992, 0)]
    previous = [[600, 10, 0.2]]
    assert hare_pointer.tiles_of_look(ORIGINS, hare, previous, 1) == [
        (496, 0),
        (992, 0),
    ]
    assert hare_pointer.tiles_of_look(ORIGINS, hare, [[600, 10, 0.19]], 2) == [
        (0, 0),
        (992, 0),
    ]


def test_edge_px_is_positive_inside():
    assert edge_px(SQUARE, np.array([[1000, 500], [1000, -50]])).tolist() == [500, -50]


def test_rescore_ranks_a_thing_that_stays_below_one_that_does_not():
    finds = {t: [[100.0, 100.0, 0.8]] for t in range(0, 800, 8)}
    finds[400].append([900.0, 500.0, 0.8])
    scored = rescore(finds, SQUARE, WEIGHTS, fps=20.0)
    stays, moves = scored[400]
    assert moves[2] > stays[2]
    assert [f[:2] for f in scored[400]] == [f[:2] for f in finds[400]]


def test_rescore_takes_looks_without_finds():
    scored = rescore({0: [], 8: []}, SQUARE, WEIGHTS, fps=20.0)
    assert scored == {0: [], 8: []}


class _Search:
    offsets = [-2, 0, 2]
    polygon = SQUARE

    def __init__(self):
        self.seen = []

    def search(self, pictures):
        self.seen.append(sorted(int(p[0, 0, 0]) for p in pictures.values()))
        return [[100.0, 100.0, 0.9]]


class _Detector:
    origins = ORIGINS

    def __init__(self):
        self.asked = []

    def detect_tiles(self, bgr, origins):
        self.asked.append(origins)
        return [(600.0, 100.0, 0.5, 8.0)] if origins else []


def _video(*counts):
    """A recording; ``counts`` are the frames each further reading decodes."""
    readings = list(counts)

    def frames(wanted):
        count = readings.pop(0) if len(readings) > 1 else readings[0]
        for i in range(count):
            if wanted(i):
                yield i, np.full((2, 2, 3), i, np.uint8)
        return count

    return frames


def test_two_readings_give_the_finds_and_players_of_every_look():
    search, detector, searched = _Search(), _Detector(), []

    def persons(bgr):
        searched.append(int(bgr[0, 0, 0]))
        return [(1, 2, 3, 4)]

    found = hare_pointer.run(
        _video(40), search, persons, detector, WEIGHTS, 20.0, "b-hare1s-prev-fill"
    )
    assert sorted(found["frames"]) == [0, 8, 16, 24, 32]
    assert found["people"].keys() == found["frames"].keys()
    assert found["alone"].keys() == found["frames"].keys()
    assert found["alone"][8] == [[100.0, 100.0, 0.9]]
    # the players at every 4th look, the latest counting at the looks between
    assert searched == [0, 32]
    assert found["people"][24] == [[1.0, 2.0, 3.0, 4.0]]
    # no search where a picture before the first frame would be needed
    assert search.seen == [[6, 8, 10], [14, 16, 18], [22, 24, 26], [30, 32, 34]]
    # the first look has no finds; from the second, the look before adds its tile
    assert (
        detector.asked == [[], [(0, 0)], [(0, 0), (496, 0)]] + [[(0, 0), (496, 0)]] * 2
    )


def test_readings_of_unequal_length_are_refused_though_they_hold_the_same_looks():
    with pytest.raises(ValueError, match="40 and 33 frames"):
        hare_pointer.run(
            _video(40, 33),
            _Search(),
            lambda bgr: [],
            _Detector(),
            WEIGHTS,
            20.0,
            "b-hare2s-prev",
        )


def test_an_outline_that_repeats_its_first_corner_measures_the_same():
    closed = np.vstack((SQUARE, SQUARE[:1]))
    points = np.array([[1000, 500], [1000, -50], [-3, -4]])
    assert edge_px(closed, points).tolist() == edge_px(SQUARE, points).tolist()


def test_search_grid_leaves_out_what_is_far_from_the_field():
    grid = hare_search.search_grid(4000, 2000, 256, SQUARE)
    assert (128, 128) in grid
    assert max(x for x, _ in grid) < 2000 + 200 + 256


def test_ranked_keeps_one_find_an_object_near_the_field():
    found = [(100, 100, 0.5), (110, 100, 0.9), (100, -500, 0.99)]
    assert hare_search.ranked(found, SQUARE) == [[110.0, 100.0, 0.9]]


def test_the_clock_band_is_only_that_of_the_wide_panorama():
    assert hare_search.timestamp_region(7680, 2160) is not None
    assert hare_search.timestamp_region(1920, 1080) is None


def test_read_manifest_refuses_a_changed_model(tmp_path):
    (tmp_path / "hare.onnx").write_bytes(b"model")
    spec = {"offsets": [-2, 0, 2], "crop": 256, "diff": True, "colour_all": False}
    manifest = {"input": spec, "onnx_sha256": sha256(b"model").hexdigest()}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert hare_search.read_manifest(tmp_path)[0] == spec
    (tmp_path / "hare.onnx").write_bytes(b"other")
    with pytest.raises(ValueError, match="does not match"):
        hare_search.read_manifest(tmp_path)


def test_a_fill_way_stands_in_only_where_the_track_has_no_place():
    looks = list(range(0, 320, 8))
    finds = {str(t): [[100.0, 100.0, 0.9]] for t in looks}
    other = {str(t): [[900.0, 500.0, 0.9]] for t in looks}
    # no place in the first track from look 80 to 160, longer than a bridged hole
    track = {
        "frames": looks,
        "ball_xy": [None if 80 <= t <= 160 else [100.0, 100.0] for t in looks],
    }
    alone = {"frames": looks, "ball_xy": [[900.0, 500.0] for _ in looks]}
    places = empty_places(track, finds, alone, other, 0, 20.0)
    assert sorted(places) == list(range(80, 168, 8))
    assert places[80] == (900.0, 500.0)
    # a short hole is bridged by the track itself
    track["ball_xy"] = [None if t == 80 else [100.0, 100.0] for t in looks]
    assert empty_places(track, finds, alone, other, 0, 20.0) == {}


def test_the_cache_binding_holds_the_hare_files(tmp_path):
    for name in ("hare.onnx", "manifest.json", "scorer.json"):
        (tmp_path / name).write_bytes(name.encode())
    info = {"source": "path", "sha256": "a" * 64}
    before = ball_detect._model_identity(
        info | {"hare_sha256": ball_detect._hare_digests(tmp_path)}
    )
    (tmp_path / "scorer.json").write_bytes(b"other weights")
    after = ball_detect._model_identity(
        info | {"hare_sha256": ball_detect._hare_digests(tmp_path)}
    )
    assert before != after


def test_reading_ahead_gives_the_same_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(av, "open", REAL_AV_OPEN)
    path = tmp_path / "video.mp4"
    with av.open(str(path), "w") as box:
        stream = box.add_stream("h264", rate=Fraction(20))
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(30):
            picture = np.full((48, 64, 3), i * 8, np.uint8)
            box.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="bgr24")))
        box.mux(stream.encode())
    (tmp_path / "hare.onnx").write_bytes(b"model")
    (tmp_path / "scorer.json").write_text("{}")

    read = {}

    def run(frames, *_):
        reading = frames(lambda i: i % 8 in (0, 3))
        got = []
        while True:
            try:
                got.append(next(reading))
            except StopIteration as end:
                read["frames"] = got, end.value
                raise RuntimeError("read") from None

    class Closing:
        def __init__(self, *_):
            pass

        def close(self):
            pass

    monkeypatch.setattr(ball_detect, "is_box_query_model", lambda session: True)
    monkeypatch.setattr(ball_detect, "read_manifest", lambda folder: ({}, "h"))
    monkeypatch.setattr(ball_detect, "open_model", lambda *_: None)
    monkeypatch.setattr(ball_detect, "HareSearch", Closing)
    monkeypatch.setattr(ball_detect, "DetrBoxDetector", Closing)
    monkeypatch.setattr(ball_detect.hare_pointer, "run", run)
    got = {}
    for ahead in (False, True):
        cfg = ball_detect.BallDetectStepConfig(
            hare_model_path=str(tmp_path),
            person_model_path=str(tmp_path / "hare.onnx"),
            hardware_decode=False,
            hare_read_ahead=ahead,
        )
        with pytest.raises(RuntimeError, match="read"):
            ball_detect._run_hare_pointer(
                str(path),
                str(tmp_path / "out.json"),
                None,
                SQUARE,
                cfg,
                None,
                False,
                None,
                None,
            )
        got[ahead] = read.pop("frames")
    plain, count = got[False]
    ahead, ahead_count = got[True]
    assert count == ahead_count == 30
    assert (
        [i for i, _ in plain] == [i for i, _ in ahead] == [0, 3, 8, 11, 16, 19, 24, 27]
    )
    assert all(
        np.array_equal(a, b) for (_, a), (_, b) in zip(plain, ahead, strict=True)
    )


def test_reading_ahead_keeps_cached_results_and_the_default_binding(tmp_path):
    step = ball_detect.BallDetectStepConfig
    on, off = (
        step(hare_model_path=str(tmp_path), hare_read_ahead=v) for v in (True, False)
    )
    assert ball_detect._detector_sha256(on) == ball_detect._detector_sha256(off)
    assert ball_detect._detector_sha256(step()) == ball_detect._detector_sha256(
        step(hare_read_ahead=False, hare_on_processor=True)
    )


class _FailsAt:
    """A stand-in chip container: the real decode, failing after ``at`` frames."""

    def __init__(self, path, at):
        self._c = av.open(str(path))
        self.streams, self._at = self._c.streams, at

    def decode(self, video=0):
        for i, frame in enumerate(self._c.decode(video=video)):
            if i == self._at:
                raise av.FFmpegError(-5, "device lost")
            yield frame

    def close(self):
        self._c.close()


def test_a_chip_failure_in_the_second_reading_reads_the_same_pictures(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(av, "open", REAL_AV_OPEN)
    path = tmp_path / "in.mp4"
    with av.open(str(path), "w") as box:
        stream = box.add_stream("h264", rate=Fraction(20))
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(30):
            picture = np.full((48, 64, 3), i * 8, np.uint8)
            box.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="bgr24")))
        box.mux(stream.encode())
    (tmp_path / "hare.onnx").write_bytes(b"model")
    (tmp_path / "scorer.json").write_text("{}")
    openings = []

    def open_chip():
        openings.append(1)
        return _FailsAt(path, 13) if len(openings) == 2 else av.open(str(path))

    def to_bgr(frame):
        return frame.to_ndarray(format="bgr24")

    readings = []

    def run(frames, *_):
        for _reading in range(2):
            reading = frames(lambda i: i % 8 == 0)
            got = []
            while True:
                try:
                    got.append(next(reading))
                except StopIteration as end:
                    readings.append((got, end.value))
                    break
        raise RuntimeError("read")

    class Closing:
        def __init__(self, *_):
            pass

        def close(self):
            pass

    monkeypatch.setattr(ball_detect, "is_box_query_model", lambda session: True)
    monkeypatch.setattr(ball_detect, "read_manifest", lambda folder: ({}, "h"))
    monkeypatch.setattr(ball_detect, "open_model", lambda *_: None)
    monkeypatch.setattr(ball_detect, "HareSearch", Closing)
    monkeypatch.setattr(ball_detect, "DetrBoxDetector", Closing)
    monkeypatch.setattr(ball_detect.hare_pointer, "run", run)
    monkeypatch.setattr(
        ball_detect, "chip_decoder", lambda open_video: ("test", to_bgr, open_chip)
    )
    cfg = ball_detect.BallDetectStepConfig(
        hare_model_path=str(tmp_path), person_model_path=str(tmp_path / "hare.onnx")
    )
    with pytest.raises(RuntimeError, match="read"):
        ball_detect._run_hare_pointer(
            str(path),
            str(tmp_path / "out.json"),
            None,
            SQUARE,
            cfg,
            None,
            False,
            None,
            None,
        )
    (first, count), (second, again) = readings
    assert len(openings) == 2 and count == again == 30
    assert [i for i, _ in first] == [i for i, _ in second] == [0, 8, 16, 24]
    assert all(
        np.array_equal(a, b) for (_, a), (_, b) in zip(first, second, strict=True)
    )


@pytest.mark.parametrize("reading", ["first", "second"])
def test_a_failing_model_closes_the_reading_at_once(reading):
    closed, held = [], []

    def frames(wanted):
        def one():
            try:
                for i in range(40):
                    if wanted(i):
                        yield i, np.zeros((2, 2, 3), np.uint8)
                return 40
            finally:
                closed.append(1)

        held.append(one())  # still referred to, as a traceback would
        return held[-1]

    def fail(*_):
        raise RuntimeError("model")

    search = _Search()
    search.search = fail
    detector = _Detector()
    detector.detect_tiles = fail
    with pytest.raises(RuntimeError, match="model"):
        if reading == "first":
            hare_pointer.search_and_players(frames, search, lambda bgr: [])
        else:
            hare_pointer.detect_tiles(frames, detector, {0: []}, 1)
    assert closed == [1]


def test_far_crops_are_left_out_only_when_asked():
    polygon = np.array(
        [[1000, 600], [3000, 600], [3000, 1400], [1000, 1400]], np.float32
    )
    every = hare_search.search_grid(4096, 2160, 256, polygon)
    kept = hare_search.search_grid(4096, 2160, 256, polygon, skip_far=True)
    assert hare_search.search_grid(4096, 2160, 256, polygon, skip_far=False) == every
    assert set(kept) < set(every)

    def apart(x, y):  # the gap between the crop and this rectangle
        return np.hypot(
            max(1000 - (x + 128), 0, (x - 128) - 3000),
            max(600 - (y + 128), 0, (y - 128) - 1400),
        )

    assert kept == [(x, y) for x, y in every if apart(x, y) <= hare_search.FAR_CROPS_PX]


def test_an_outline_passing_through_a_crop_keeps_it():
    # no corner of the crop within reach, no corner of the outline near: it crosses the middle
    thin = np.array([[0, 500], [2000, 500], [2000, 501], [0, 501]], np.float32)
    assert hare_search.comes_near(1000, 500, 256, thin, 100.0)


@pytest.mark.parametrize("tiled", [True, False])
def test_players_are_searched_for_as_person_tiles_says(tmp_path, monkeypatch, tiled):
    path = tmp_path / "in.mp4"
    monkeypatch.setattr(av, "open", REAL_AV_OPEN)
    with av.open(str(path), "w") as box:
        stream = box.add_stream("h264", rate=Fraction(20))
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        box.mux(stream.encode(av.VideoFrame(64, 48, "yuv420p")))
        box.mux(stream.encode())
    (tmp_path / "hare.onnx").write_bytes(b"model")
    (tmp_path / "scorer.json").write_text("{}")

    class Closing:
        def __init__(self, *_):
            pass

        def close(self):
            pass

    class Tiled:
        def __init__(self, *_):
            pass

        def detect(self, bgr):
            return ["tiled"]

    used = []

    def run(frames, search, persons, *_):
        used.extend(persons(np.zeros((48, 64, 3), np.uint8)))
        raise RuntimeError("asked")

    monkeypatch.setattr(ball_detect, "is_box_query_model", lambda session: True)
    monkeypatch.setattr(ball_detect, "read_manifest", lambda folder: ({}, "h"))
    monkeypatch.setattr(ball_detect, "open_model", lambda *_: None)
    monkeypatch.setattr(ball_detect, "HareSearch", Closing)
    monkeypatch.setattr(ball_detect, "DetrBoxDetector", Closing)
    monkeypatch.setattr(ball_detect, "TiledPersonDetector", Tiled)
    monkeypatch.setattr(ball_detect, "persons", lambda bgr, session: ["whole"])
    monkeypatch.setattr(ball_detect.hare_pointer, "run", run)
    cfg = ball_detect.BallDetectStepConfig(
        hare_model_path=str(tmp_path),
        person_model_path=str(tmp_path / "hare.onnx"),
        hardware_decode=False,
        **({} if tiled else {"person_tiles": False}),
    )
    with pytest.raises(RuntimeError, match="asked"):
        ball_detect._run_hare_pointer(
            str(path),
            str(tmp_path / "out.json"),
            None,
            SQUARE,
            cfg,
            None,
            False,
            None,
            None,
        )
    assert used == ["tiled" if tiled else "whole"]


def _choose_the_first(rows):
    """A chooser that takes each look's first find and links them all."""
    choice = np.array([0 if len(r) else -1 for r in rows])
    return choice, np.array([c >= 0 for c in choice])


def test_a_weak_find_is_taken_up_only_if_it_is_confirmed():
    times = np.arange(6) * 0.4
    weak = np.array([[500.0, 500.0, 0.2]])
    rows = [weak] * 6
    seen = [[[500, 500, 0.9]]] * 6
    size = (2000, 1000)
    choice, _ = hare_confirm.confirmed(
        _choose_the_first, times, rows, seen, SQUARE, size
    )
    assert choice[0] == 0
    choice, _ = hare_confirm.confirmed(
        _choose_the_first, times, rows, [[]] * 6, SQUARE, size
    )
    assert list(choice) == [-1] * 6


def test_a_still_thing_outside_the_outline_is_not_confirmed():
    times = np.arange(6) * 0.4
    outline = np.array(  # a field as the panorama sees it, ten points
        [
            [545, 1313],
            [1953, 1909],
            [4026, 2130],
            [5775, 1898],
            [7315, 1277],
            [5505, 1140],
            [4571, 1176],
            [3978, 1181],
            [3055, 1193],
            [2271, 1164],
        ],
        np.float32,
    )
    seen = [[[3000, 200, 0.9]]] * 6
    rows = [np.array([[3000.0, 200.0, 0.4]])] * 6  # over the far touchline
    choice, _ = hare_confirm.confirmed(
        _choose_the_first, times, rows, seen, outline, (7680, 2160)
    )
    assert list(choice) == [-1] * 6
    rows = [np.array([[3000.0, 1600.0, 0.4]])] * 6  # on the field
    choice, _ = hare_confirm.confirmed(
        _choose_the_first, times, rows, seen, outline, (7680, 2160)
    )
    assert choice[0] == 0


OUTLINE = [[0, 0], [4000, 0], [4000, 2000], [0, 2000]]


def _track(lost, places=None, on_again=(), n=300, frames=None, edge=100.0):
    """A look every 0.4 s, on a find except at the looks ``lost`` = [first, end)."""
    on = np.ones(n, bool)
    on[lost[0] : lost[1]] = False
    on[list(on_again)] = True
    xy = np.tile([edge, 1000.0], (n, 1))
    for k, at in (places or {}).items():
        xy[k] = at
    frames = np.arange(n) * 8 if frames is None else frames
    return frames, frames / 20, on, xy


def _exits(*args, **kwargs):
    return exit_hold.exits(*_track(*args, **kwargs), OUTLINE)


def test_exits_found_near_the_outline_after_a_gap():
    # the last find is look 9, the next is look 20: held to 1 s before it, then the place it comes back at
    (h,) = _exits((10, 20))
    assert (h["from"], h["place"], h["back"]) == (9, (100.0, 1000.0), 20)
    assert h["held"] == list(range(10, 18)) and h["ahead"] == [18, 19]
    # 150 px inside or outside the outline and no more; 2 s without a find and no less
    assert _exits((10, 20), edge=150.0) and _exits((10, 20), edge=-150.0)
    assert not _exits((10, 20), edge=151.0) and not _exits((10, 20), edge=-151.0)
    assert _exits((10, 14)) and not _exits((10, 13))
    # lone finds and pairs do not end it, three in a row do
    (h,) = _exits((10, 60), {25: (100.0, 900.0)}, (25, 40, 41, *range(50, 60)))
    assert (h["back"], h["held"][-1]) == (50, 47)
    # at most 60 s
    (h,) = _exits((10, 200))
    assert h["held"] == list(range(10, 160)) and h["ahead"] == []


def test_no_hold_goes_over_a_break_in_the_looks():
    frames = np.arange(300) * 8
    frames[30:] += 5000
    (h,) = _exits((20, 40), frames=frames)
    assert h["held"] == list(range(20, 30)) and (h["ahead"], h["back"]) == ([], None)


def test_held_moves_the_camera_only_where_the_ball_comes_back_to_that_place():
    for back_x, kept in ((100.0, True), (240.0, True), (260.0, False)):
        frames, times, on, xy = _track((10, 20), {20: (back_x, 1000.0)})
        conf = on.astype(float)
        given = np.tile([2000.0, 500.0], (len(on), 1))
        seen = xy.copy()
        out, sure = exit_hold.held(frames, times, xy, conf, given, conf, OUTLINE)
        assert np.array_equal(xy, seen) and np.all(given == [2000.0, 500.0])
        if not kept:
            assert np.array_equal(out, given) and np.array_equal(sure, conf)
            continue
        assert np.all(out[10:18] == [100.0, 1000.0])
        assert np.all(out[18:20] == [back_x, 1000.0])
        assert np.all(sure[10:20] == exit_hold.HELD_SURE)
        assert np.array_equal(out[20:], given[20:]) and sure[20] == 1.0
    # a gap with no return is not held
    frames, times, on, xy = _track((290, 300))
    conf = on.astype(float)
    out, sure = exit_hold.held(frames, times, xy, conf, xy, conf, OUTLINE)
    assert np.array_equal(sure, conf)


@pytest.mark.parametrize("fails", [False, True])
def test_profiling_ends_and_the_placement_is_reported(tmp_path, monkeypatch, fails):
    monkeypatch.setattr(av, "open", REAL_AV_OPEN)
    path = tmp_path / "in.mp4"
    with av.open(str(path), "w") as box:
        stream = box.add_stream("h264", rate=Fraction(20))
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(9):
            picture = np.full((48, 64, 3), i * 8, np.uint8)
            box.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="bgr24")))
        box.mux(stream.encode())
    (tmp_path / "hare.onnx").write_bytes(b"model")
    (tmp_path / "scorer.json").write_text("{}")
    measured, asked = [], []

    class Closing:
        def __init__(self, *_):
            pass

        def close(self):
            pass

    def run(frames, search, persons, detector, weights, fps, way, ran, first):
        ran()
        ran()
        assert measured == ["session"]  # once, during the run
        if fails:
            raise RuntimeError("model")
        return {
            "frames": {0: []},
            "people": {0: []},
            "tiles_a_look": 1.0,
            "decoded": 9,
            "scored_s": 0.0,
            "hare_finds": {0: []},
        }

    def execution(session, use_gpu, placement):
        asked.append(placement)
        return {"providers": None, "gpu_fallback": False, "warning": None}

    monkeypatch.setattr(ball_detect, "is_box_query_model", lambda session: True)
    monkeypatch.setattr(ball_detect, "read_manifest", lambda folder: ({}, "h"))
    monkeypatch.setattr(ball_detect, "open_model", lambda *_: None)
    monkeypatch.setattr(ball_detect, "HareSearch", Closing)
    monkeypatch.setattr(ball_detect, "DetrBoxDetector", Closing)
    monkeypatch.setattr(ball_detect.hare_pointer, "run", run)
    monkeypatch.setattr(ball_detect, "execution", execution)
    monkeypatch.setattr(
        ball_detect,
        "measure_placement",
        lambda session: measured.append("session") or {"nodes": 1},
    )
    cfg = ball_detect.BallDetectStepConfig(
        hare_model_path=str(tmp_path),
        person_model_path=str(tmp_path / "hare.onnx"),
        hardware_decode=False,
    )
    args = (str(path), str(tmp_path / "out.json"), None, SQUARE, cfg, None)
    if fails:
        with pytest.raises(RuntimeError, match="model"):
            ball_detect._run_hare_pointer(*args, False, None, None)
    else:
        ball_detect._run_hare_pointer(*args, False, None, None)
        assert asked == [{"nodes": 1}, {"nodes": 1}]
    assert len(measured) == 2  # and again at the end, which ends what was not read


def test_a_stopped_run_does_not_repeat_the_first_reading(tmp_path):
    def store(key="k"):
        return hare_pointer.FirstReading(tmp_path / "first.npz", key)

    def go(frames, search, first):
        return hare_pointer.run(
            frames,
            search,
            lambda bgr: [(1.5, 2, 3, 4)],
            _Detector(),
            WEIGHTS,
            20.0,
            "b-hare1s-prev-fill",
            first=first,
        )

    class Stops(_Detector):
        def detect_tiles(self, bgr, origins):
            raise RuntimeError("stopped")

    with pytest.raises(RuntimeError, match="stopped"):
        hare_pointer.run(
            _video(40),
            _Search(),
            lambda bgr: [(1.5, 2, 3, 4)],
            Stops(),
            WEIGHTS,
            20.0,
            "b-hare1s-prev-fill",
            first=store(),
        )
    whole, resumed = _Search(), _Search()
    expected = go(_video(40), whole, None)
    kept = store()
    found = go(_video(40), resumed, kept)
    assert whole.seen and resumed.seen == [] and kept.kept
    assert {k: v for k, v in found.items() if k != "scored_s"} == {
        k: v for k, v in expected.items() if k != "scored_s"
    }
    # what was found in another recording, or with other settings, is not used
    other = _Search()
    go(_video(40), other, store("another"))
    assert other.seen == whole.seen
    # the file now belongs to the last key; a damaged one is not used either
    whole_file = (tmp_path / "first.npz").read_bytes()
    for at in range(0, len(whole_file), 40):  # bad bytes anywhere never fail a run
        bad = bytearray(whole_file)
        bad[at : at + 8] = b"\xff" * 8
        (tmp_path / "first.npz").write_bytes(bad)
        store("another").load()
    (tmp_path / "first.npz").write_bytes(b"PK damaged")
    assert store("another").load() is None
    # a kept first reading of another length than the second is refused
    go(_video(40), _Search(), store())
    with pytest.raises(hare_pointer.ReadingsDiffer):
        go(_video(33), _Search(), store())


def test_finds_still_unconfirmed_after_every_round_are_left_out(monkeypatch):
    monkeypatch.setattr(hare_confirm, "ROUNDS", 1)
    times = np.arange(6) * 0.4
    weak = np.array([[500.0, 500.0, 0.2], [900.0, 500.0, 0.2], [1300.0, 500.0, 0.2]])
    choice, links = hare_confirm.confirmed(
        _choose_the_first, times, [weak] * 6, [[]] * 6, SQUARE, (2000, 1000)
    )
    assert list(choice) == [-1] * 6 and not links.any()


def _bundle(folder, monkeypatch):
    """The small model as Soccer-Cam would come with it."""
    folder.mkdir()
    (folder / "hare.onnx").write_bytes(b"model")
    spec = {"offsets": [-2, 0, 2], "crop": 256, "diff": True}
    (folder / "manifest.json").write_text(
        json.dumps({"input": spec, "onnx_sha256": sha256(b"model").hexdigest()})
    )
    (folder / "scorer.json").write_text(json.dumps(WEIGHTS))
    monkeypatch.setattr(ball_detect, "bundled_model", lambda: folder)
    monkeypatch.setattr(ball_detect, "_is_box_query_session", lambda session: True)
    monkeypatch.setattr(
        ball_detect, "_video_facts", lambda path: (7680, 2160, 20.0, 100)
    )
    return folder


PUBLIC = {"source": "public", "sha256": ball_detect.PUBLIC_MODEL_SHA256}


def test_the_fast_way_is_chosen_for_a_panorama_with_the_public_model(
    tmp_path, monkeypatch
):
    folder = _bundle(tmp_path / "fast", monkeypatch)
    person = tmp_path / "person.onnx"
    person.write_bytes(b"p")

    def reason(info=PUBLIC, **settings):
        cfg = ball_detect.BallDetectStepConfig(
            **{"person_model_path": str(person)} | settings
        )
        return ball_detect._whole_field_reason(cfg, None, info, tmp_path / "v.mp4")

    assert reason() is None
    assert "fast_search is off" in reason(fast_search=False)
    assert "public ball model" in reason({"source": "path", "sha256": "a" * 64})
    assert "settings" in reason(near_model_path="near.onnx")
    assert "person model" in reason(person_model_path="")
    assert "set to 2" in reason(detect_frame_interval=2)
    monkeypatch.setattr(ball_detect, "_video_facts", lambda p: (3840, 1080, 20.0, 100))
    assert "3840 pixels wide" in reason()
    monkeypatch.setattr(ball_detect, "_video_facts", lambda p: (7680, 2160, None, 100))
    assert "frame rate" in reason()
    (folder / "hare.onnx").write_bytes(b"damaged")
    assert "cannot be used" in reason()
    monkeypatch.setattr(ball_detect, "bundled_model", lambda: None)
    assert "without the small model" in reason()


def test_an_install_folder_does_not_change_the_cache_binding(tmp_path, monkeypatch):
    def binding(folder, **settings):
        return ball_detect._detector_sha256(
            ball_detect.BallDetectStepConfig(hare_model_path=str(folder), **settings)
        )

    one = _bundle(tmp_path / "one", monkeypatch)
    first = binding(one)
    two = _bundle(tmp_path / "two", monkeypatch)
    assert binding(two) == first
    assert binding(one) != first  # now somebody's own model
    # results from before the fast way keep their binding
    default = ball_detect.BallDetectStepConfig()
    off = ball_detect.BallDetectStepConfig(fast_search=False)
    assert ball_detect._detector_sha256(default) == ball_detect._detector_sha256(off)


@pytest.mark.asyncio
@pytest.mark.parametrize("differ", [False, True])
async def test_the_step_searches_the_whole_field_when_the_readings_differ(
    tmp_path, monkeypatch, differ
):
    folder = _bundle(tmp_path / "fast", monkeypatch)
    video, field = tmp_path / "v.mp4", tmp_path / "field.json"
    video.write_bytes(b"video")
    field.write_text(json.dumps({"polygon": SQUARE.tolist()}))
    ran = []

    async def open_public(self, ctx, opts=None):
        return object(), dict(PUBLIC)

    def detect(source, out, session, polygon, cfg, info, *args, **kwargs):
        ran.append(cfg.hare_model_path)
        if cfg.hare_model_path and differ:
            raise hare_pointer.ReadingsDiffer("40 and 33 frames")
        assert ("hare_sha256" in info) == bool(cfg.hare_model_path)
        return 1

    monkeypatch.setattr(ball_detect.BallDetectStep, "_open_model", open_public)
    monkeypatch.setattr(ball_detect, "_run_detection_with_session", detect)
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(video), str(tmp_path / "out.mp4")
    )
    manifest.put("input_path", str(video))
    manifest.put("field_polygon_path", str(field))
    ctx = StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)
    cfg = ball_detect.BallDetectStepConfig(device="cpu")
    assert await ball_detect.BallDetectStep(cfg).run(manifest, ctx)
    assert ran == ([str(folder), None] if differ else [str(folder)])
    # started again on the same file: the readings are not tried a second time
    assert await ball_detect.BallDetectStep(cfg).run(manifest, ctx)
    assert ran[-1] == (None if differ else str(folder))
    assert len(ran) == (3 if differ else 2)


def test_a_config_saved_by_an_earlier_release_searches_the_fast_way(tmp_path):
    path = tmp_path / "config.ini"
    path.write_text(  # the ball step exactly as 0.7.2 wrote it
        f"[SCHEMA]\nversion = 6\n[STORAGE]\npath = {tmp_path}\n"
        "[PIPELINE]\nenabled = True\nsteps = ball_detect\n"
        "[PIPELINE.ball_detect]\ntype = ball_detect\ndevice = cuda:0\n"
        "detect_confidence = 0.1\ndetect_frame_interval = 4\n",
        encoding="utf-8",
    )
    saved = load_config(path).pipeline.step_specs["ball_detect"].config
    cfg = ball_detect.BallDetectStepConfig(**saved)
    # what the counted and timed runs used
    assert cfg.fast_search and cfg.person_tiles and cfg.hare_read_ahead
    assert cfg.hare_way == "b-hare2s-prev" and not cfg.hare_skip_far_crops
    select = BallSelectStepConfig()
    assert not select.select_framer_confirm_finds
    assert not select.select_framer_hold_exits


def test_the_small_model_comes_with_soccer_cam_and_names_no_game():
    folder = hare_search.bundled_model()
    assert folder is not None
    manifest = json.loads((folder / "manifest.json").read_bytes())
    scorer = json.loads((folder / "scorer.json").read_bytes())
    assert manifest["onnx_sha256"].startswith("a8dda930")
    if (folder / "hare.onnx").stat().st_size > 1000:  # not a Git LFS pointer
        hare_search.read_manifest(folder)
    # only what the program reads: the training record names games
    assert manifest.keys() == {"input", "onnx_sha256"}
    assert scorer.keys() == {"constants", "features", "forms"}
    assert scorer["forms"].keys() == {"whole game"}
