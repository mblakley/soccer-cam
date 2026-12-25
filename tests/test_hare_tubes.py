"""A find is followed for a few frames and scored again along the way."""

import json

import cv2
import numpy as np
import pytest

from tests.test_hare_field_score import (  # noqa: F401
    BALL,
    GAME,
    SHOE,
    _game,
    mock_ffmpeg,
    mock_file_system,
    scored,
)
from training.experiments.hare import tubes
from training.experiments.hare.follow import FrameStore, HareModel

T, WIDE, HIGH = 20, 700, 500


class Brightness:
    """Stands in for the model: the heat is how bright each 4 x 4 cell of the middle frame is."""

    def run(self, _names, feed):
        red = feed["crops"][0, 0] / 4 + 0.5
        heat = cv2.resize(red, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        return heat[None, None], np.zeros((1, 2, *heat.shape), np.float32)


class WhiteSpots(HareModel):
    """The real model class with a stand-in network, for the small game."""

    def __init__(self, run, session, keep):
        self.spec = {"offsets": [-2, 0, 2], "crop": 256, "diff": True}
        self.spec |= {"colour_all": False, "pos": False}
        self.session, self.keep, self.video_rotation = Brightness(), keep, 0
        self.all_eligible_peaks, self._strip_input = False, None


@pytest.fixture
def model(tmp_path):
    spec = {"offsets": [-2, 0, 2], "crop": 256, "diff": True, "colour_all": False, "pos": False}  # fmt: skip
    (tmp_path / "manifest.json").write_text(json.dumps({"input": spec}))
    m = HareModel(tmp_path, Brightness(), 13)
    m.frames = FrameStore(13, raw=13)
    return m


def add(model, spots, noise=0):
    """Frames around ``T`` with an 8 px square at each ``spots(frame) -> [(x, y, level)]``."""
    rng = np.random.default_rng(0)
    for t in range(T - 6, T + 7):
        img = np.full((HIGH, WIDE, 3), 40, np.int16)
        for x, y, level in spots(t):
            img[y - 4 : y + 4, x - 4 : x + 4] = level
        img += rng.integers(-noise, noise + 1, img.shape, dtype=np.int16)
        model.add(t, np.clip(img, 0, 255).astype(np.uint8))


def size(_):
    return 8.0


def test_a_moving_ball_is_followed_both_ways(model):
    add(model, lambda t: [(300 + 12 * (t - T), 300, 240)])
    path, score = tubes.follow(model, T, (300, 300, 0.9), size)
    assert sorted(path) == list(range(T - 4, T + 5))
    for t, (x, y) in path.items():
        assert (x, y) == pytest.approx((300 + 12 * (t - T), 300), abs=4)
    assert sorted(score) == [t for t in sorted(path) if t != T]  # not scored again
    assert min(score.values()) > 0.8


def test_a_find_that_is_gone_in_the_other_frames_has_a_low_average(model):
    add(model, lambda t: [(300, 300, 240)] if t == T else [])
    got = tubes.tube(model, T, (300, 300, 0.9), size)
    assert got["single"] == 0.9 and got["mean"] < 0.3
    assert len(got["path"]) == 9


def test_the_averaged_input_keeps_what_is_followed_and_blurs_the_rest(model):
    add(model, lambda t: [(300 + 12 * (t - T), 300, 240), (360, 300, 240)], noise=30)
    path = {t: (300.0 + 12 * (t - T), 300.0) for t in range(T - 4, T + 5)}
    seen = {}

    def run(x, x0, y0, w, h):
        seen.update(x=x, at=(x0, y0))
        model.last_candidate_peaks = [(300.0, 300.0, 0.7)]

    model._run = run
    assert tubes.averaged_peaks(model, T, path) == [(300.0, 300.0, 0.7)]
    assert seen["at"] == (172, 172) and seen["x"].shape == (7, 256, 256)
    red = seen["x"][0] / 4 + 0.5
    assert red[125:131, 125:131].mean() == pytest.approx(240 / 255, abs=0.05)
    assert red[125:131, 185:191].mean() < 0.55  # 0.94 in the plain picture
    plain = model.frames[T][172:222, 172:222, 2] / 255
    assert red[:50, :50].std() < 0.6 * plain.std()


def test_a_cut_beyond_the_edge_repeats_the_edge():
    img = np.arange(100, dtype=np.uint8).reshape(10, 10, 1)
    got = tubes.cut(img, -3, 7, 6)
    assert got.shape == (6, 6, 1)
    assert got[0, :, 0].tolist() == [70, 70, 70, 70, 71, 72]
    assert (got[3:] == got[2]).all()


def test_a_strong_peak_far_from_the_expected_place_is_not_taken():
    peaks = [(100, 100, 0.95), (12, 0, 0.4)]
    assert tubes.nearest(peaks, (0, 0), 20) == (12, 0, 0.4)
    assert tubes.nearest(peaks[:1], (0, 0), 20) is None


def find(x, single, mean, average, y=1500):
    path = [[x, y, 0.5]] * 9
    return {"path": path, "single": single, "mean": mean, "input": average, "missed": 0}


def test_won_and_lost_are_counted_against_the_one_frame_score():
    ball, shoe = find(0, 0.5, 0.8, 0.1), find(500, 0.9, 0.2, 0.9)
    won = {"xy": [0, 1500], "edge": 5, "tubes": [shoe, ball]}
    lost = {"xy": [500, 1500], "edge": 5, "tubes": [shoe, ball]}
    empty = {"xy": [0, 100], "edge": -5, "tubes": []}
    got = tubes.count([won, lost, empty])
    assert got["all"]["marks"] == 3 and got["all"]["single"] == 1
    assert got["on_field"]["marks"] == 2
    assert got["near"]["mean"] == {"first": 1, "won": 1, "lost": 1}
    assert got["near"]["input"] == {"first": 1, "won": 0, "lost": 0}
    assert got["far"]["single"] == 0 and got["far"]["marks"] == 1


def rows(game, won, lost, y=1500, same=20):
    ball, shoe = (0.5, 0.9, 0.9), (0.9, 0.1, 0.1)
    good = {"tubes": [find(500, *shoe, y), find(0, *ball, y)]}
    bad = {"tubes": [find(0, *shoe, y), find(500, *ball, y)]}
    keep = {"tubes": [find(0, *ball, y)]}
    return [
        {"game": game, "t": i, "xy": [0, y], "edge": 1, **r}
        for i, r in enumerate([good] * won + [bad] * lost + [keep] * same)
    ]


@pytest.mark.parametrize(
    "parts, holds",
    [
        ([(8, 0), (8, 0), (8, 0), (0, 0)], (True, True, True)),
        ([(8, 0), (8, 0), (7, 0), (0, 0)], (False, True, True)),  # 23
        ([(14, 0), (14, 0), (0, 0), (0, 0)], (True, False, True)),  # two games
        ([(10, 0), (10, 0), (10, 0), (0, 3)], (True, False, True)),  # one loses 3
        ([(10, 0), (10, 0), (10, 0), (1, 2, 500)], (True, True, False)),  # far worse
    ],
)
def test_the_rule_needs_every_part(parts, holds):
    games = {f"g{i}": rows(f"g{i}", *p) for i, p in enumerate(parts)}
    all_rows = [r for part in games.values() for r in part]
    got = tubes.verdict(all_rows, {g: tubes.count(p) for g, p in games.items()}, "mean")
    assert tuple(got["holds"].values()) == holds
    assert got["passes"] == all(holds)


def test_pairs_are_marks_close_together_and_drawn_the_same_every_time():
    marks = {t: (0.0, 1500.0 if t < 500 else 500.0) for t in range(0, 1000, 4)}
    marks |= {2000: (0.0, 500.0), 2008: (0.0, 500.0)}  # too far apart
    starts = [0, 502, 3000]  # a recording ends beside the marks at 500 and 504
    got = tubes.close_pairs(marks, starts)
    assert got == tubes.close_pairs(marks, starts) and len(got) == 2 * tubes.PAIRS
    assert all(u - t == 4 for t, u, *_ in got)
    assert not any(t in (496, 500) for t, *_ in got)
    assert sum(one[1] >= 1000 for _, _, one, _ in got) == tubes.PAIRS


def test_following_can_go_one_way_only(model):
    add(model, lambda t: [(300 + 12 * (t - T), 300, 240)])
    path, score = tubes.follow(model, T, (300, 300), size, ends=(3,))
    assert sorted(path) == [T, T + 1, T + 2, T + 3] and len(score) == 3
    assert path[T + 3] == pytest.approx((336, 300), abs=4)


def test_a_pair_holds_when_the_following_ends_at_the_second_mark():
    row = {"near": True, "frames": 4, "missed": 0, "moved": 80.0, "off": 5.0}
    still = row | {"moved": 3.0, "off": 90.0, "missed": 2}
    got = tubes.held_pairs([row, still, row | {"near": False, "off": 31.0}])
    assert got["near"] == {
        "pairs": 2,
        "held": 1,
        "held_without_following": 1,
        "frames": 8,
        "frames_without_a_peak": 2,
    }
    assert got["far"]["held"] == 0


def test_a_whole_run_on_a_small_game(scored, monkeypatch):  # noqa: F811
    tmp, _, _ = scored
    game = _game(tmp, GAME)
    monkeypatch.setattr(tubes, "HareModel", WhiteSpots)
    monkeypatch.setattr(tubes, "ball_diameter", lambda polygon, wide_high: size)
    marks = [
        {"seg": "s0", "f": f, "a": "ball", "p": BALL, "src": "human", "ts": "t"}
        for f in (8, 12)
    ]
    (game / "ball_labels.jsonl").write_text("\n".join(map(json.dumps, marks)))
    digest = json.loads((tmp / "run" / "manifest.json").read_text())["onnx_sha256"]
    finds = [[*SHOE, 0.9], [*BALL, 0.8], [630.0, 10.0, 0.99]]
    row = {"t": 12, "xy": BALL, "edge": 40.0, "hare": finds}
    doc = {"onnx_sha256": digest, "crops_per_frame": 7, "rows": [row]}
    (tmp / "scores").mkdir()
    (tmp / "scores" / f"{GAME}.json").write_text(json.dumps(doc))
    args = ["--game-dir", str(game), "--run", str(tmp / "run")]
    args += ["--stage", str(tmp / "stage"), "--provider", "CPUExecutionProvider"]
    (tmp / "stage").mkdir(exist_ok=True)

    tubes.main([*args, "--pairs", "--out", str(tmp / "pairs")])
    got = json.loads((tmp / "pairs" / "report.json").read_text())
    assert got["pairs"]["far"]["pairs"] == got["pairs"]["far"]["held"] == 1
    assert not got["follows"]  # no near pair, so nothing is shown for near balls

    args += ["--scores", str(tmp / "scores")]
    tubes.main([*args, "--trial", "--out", str(tmp / "trial")])
    got = json.loads((tmp / "trial" / "report.json").read_text())
    assert got["whole_run_minutes"] >= 0 and "together" not in got
    assert not (tmp / "trial" / "finds.csv").exists()

    tubes.main([*args, "--out", str(tmp / "all")])
    got = json.loads((tmp / "all" / "report.json").read_text())
    assert got["together"]["all"]["marks"] == 1 and not got["rule"]["mean"]["passes"]
    assert (
        got["extra_crops_per_search"] == 18
    )  # two finds on the field, nine crops each
    lines = (tmp / "all" / "finds.csv").read_text().splitlines()
    assert len(lines) == 3 and lines[2].split(",")[9] == "1"


def test_the_finds_are_written_one_a_line(tmp_path):
    tubes.write_finds(rows("g", 1, 0, same=0), tmp_path / "finds.csv")
    head, shoe, ball = (tmp_path / "finds.csv").read_text().splitlines()
    assert head.startswith("game,frame,mark_x,mark_y,near,on_field,rank,x,y,ball")
    assert shoe == "g,0,0,1500,1,1,1,500,1500,0,0.9,0.1,0.1,0"
    assert ball == "g,0,0,1500,1,1,2,0,1500,1,0.5,0.9,0.9,0"
