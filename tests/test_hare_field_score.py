import json
import math
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from training.experiments.hare import common as hc
from training.experiments.hare import (
    field_path,
    follow,
    ignore_still,
    look_speed,
    motion_gate,
    review_picks,
)
from training.experiments.hare import field_score as fs

W, H, N = 640, 384, 24
FIELD = [[40, 40], [600, 40], [600, 340], [40, 340]]
POLYGON = np.asarray(FIELD, np.float32)
GAME = "heat__2030.01.02_vs_Test_home"
HELD = "heat__2030.01.03_vs_Held_home"
BALL, SHOE, OUTSIDE = (300.0, 300.0), (120.0, 100.0), (630.0, 10.0)


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests need the real file system."""


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """These tests write and read a real clip."""


def test_finds_far_outside_the_field_are_dropped_and_one_object_counts_once():
    peaks = [(100, 100, 0.5), (110, 100, 0.9), (20, 100, 0.7), (639, 380, 0.99)]
    assert fs.ranked(peaks, POLYGON, 30) == [(110.0, 100.0, 0.9), (20.0, 100.0, 0.7)]
    assert fs.ranked(peaks, POLYGON, 0) == [(110.0, 100.0, 0.9)]


def test_the_grid_reaches_every_point_of_the_field_and_its_margin():
    field = np.asarray([[900, 500], [6800, 500], [7600, 2100], [200, 2100]], np.float32)
    grid = fs.search_grid(7680, 2160, 256, field, 100)
    rng = np.random.default_rng(0)
    for x, y in rng.uniform((0, 0), (7680, 2160), (3000, 2)):
        if fs.edge_px(field, (x, y)) >= -100:
            assert any(abs(x - cx) <= 128 and abs(y - cy) <= 128 for cx, cy in grid)
    assert len(grid) < 40 * 11


def test_strips_reach_every_point_away_from_their_edges_and_search_less():
    field = np.asarray([[900, 500], [6800, 500], [7600, 2100], [200, 2100]], np.float32)
    strips = fs.field_strips(7680, 2160, field, 100)
    rng = np.random.default_rng(0)
    for x, y in rng.uniform((0, 0), (7680, 2160), (3000, 2)):
        if fs.edge_px(field, (x, y)) < -100:
            continue
        assert any(
            (x0 == 0 or x - x0 >= 32)
            and (x0 + w == 7680 or x0 + w - x >= 32)
            and (y0 == 0 or y - y0 >= 32)
            and (y0 + h == 2160 or y0 + h - y >= 32)
            for x0, y0, w, h in strips
        ), (x, y)
    for x0, y0, w, h in strips:
        assert min(x0, y0) >= 0 and x0 + w <= 7680 and y0 + h <= 2160
        assert w % follow.STRIP_UNIT == h % follow.STRIP_UNIT == 0
    crops = len(fs.search_grid(7680, 2160, 256, field, 100)) * 256**2
    assert sum(w * h for _, _, w, h in strips) < 0.75 * crops


def test_the_quick_strip_input_equals_the_crop_input():
    rng = np.random.default_rng(3)
    big = {o: rng.integers(0, 256, (80, 160, 3), np.uint8) for o in (-2, 0, 2)}
    views = {o: v[8:72, 32:128] for o, v in big.items()}
    whole = {o: np.ascontiguousarray(v) for o, v in views.items()}
    want = hc.build_input(whole, [-2, 0, 2], True, False, None)
    first = hc.build_strip_input(views, [-2, 0, 2])
    assert np.allclose(first, want, atol=1e-6)
    # an earlier answer is written over, and only when it has the same size
    again = hc.build_strip_input(views, [-2, 0, 2], np.full_like(first, 9))
    assert np.array_equal(again, first)
    small = {o: v[:32] for o, v in views.items()}
    assert hc.build_strip_input(small, [-2, 0, 2], first).shape == (7, 32, 96)


def test_a_strip_finds_the_ball_where_a_crop_does(tmp_path):
    def run(names, feed):
        light = feed["crops"][0, 0]
        h, w = light.shape
        heat = light.reshape(h // 4, 4, w // 4, 4).mean((1, 3)) / 4 + 0.5
        return heat[None, None], np.zeros((1, 2, h // 4, w // 4), np.float32)

    spec = {"offsets": [0], "crop": 256, "diff": False, "colour_all": False}
    spec |= {"pos": False}
    (tmp_path / "manifest.json").write_text(json.dumps({"input": spec}))
    model = follow.HareModel(tmp_path, SimpleNamespace(run=run), 2)
    picture = np.zeros((1080, 1920, 3), np.uint8)
    picture[600:608, 1200:1208] = 255
    model.add(0, picture)
    crop, strip = model(0, (1152, 620)), model.strip(0, (0, 480, 1920, 384))
    assert crop == strip and math.dist(strip[:2], (1204, 604)) < 4
    with pytest.raises(ValueError, match="multiples"):
        model.strip(0, (0, 480, 1000, 384))
    with pytest.raises(ValueError, match="outside"):
        model.strip(0, (0, 800, 1920, 384))
    assert model.strip(5, (0, 480, 1920, 384)) is None
    model.spec["ball_px"] = 10
    with pytest.raises(ValueError, match="no strips"):
        model.strip(0, (0, 480, 1920, 384))


def test_crops_grow_where_the_ball_looks_large_and_still_cover_the_field():
    from tests.test_hare import PANO_FIELD
    from training.experiments.hare.common import crop_sides
    from video_grouper.inference.world_geometry import build_field_geometry

    assert crop_sides([4, 10, 15, 20, 40, np.nan], 256, 10).tolist() == [
        256, 256, 384, 512, 512, 256,
    ]  # fmt: skip
    field = np.asarray(PANO_FIELD, np.float32)
    grid = fs.sized_grid(7680, 2160, 256, field, 100, 6)
    assert {g[2] for g in grid} == {256, 384, 512}
    assert len(grid) < len(fs.search_grid(7680, 2160, 256, field, 100))
    size = build_field_geometry(field, image_size=(7680, 2160))
    points = [
        p
        for p in np.random.default_rng(0).uniform((0, 0), (7680, 2160), (3000, 2))
        if fs.edge_px(field, p) >= -80
    ]
    sides = crop_sides(size.expected_ball_diameter_px(np.array(points)), 256, 6)
    missed = [
        p
        for p, side in zip(points, sides, strict=True)
        if not any(
            max(abs(p[0] - x), abs(p[1] - y)) <= s / 2 and abs(s - side) <= 128
            for x, y, s in grid
        )
    ]
    assert not missed


def test_every_near_mark_is_scored_and_the_far_sample_is_repeatable():
    marks = {t: (0.0, 1100.0 if t % 5 == 0 else 500.0) for t in range(50)}
    picked = fs.pick_marks(marks, 1000, 7, 1)
    assert set(range(0, 50, 5)) <= set(picked) and len(picked) == 17
    assert (
        picked == fs.pick_marks(marks, 1000, 7, 1) != fs.pick_marks(marks, 1000, 7, 2)
    )


def test_the_reference_is_read_on_the_nearest_covered_frame(tmp_path):
    path = tmp_path / "ref.jsonl"
    rows = [
        {"_meta": {}},
        {"seg": "s", "f": 9, "x": 1, "y": 1, "conf": 0.9},
        {"seg": "s", "f": 12, "x": 2, "y": 2, "conf": 0.3},
        {"seg": "s", "f": 9, "x": 3, "y": 3, "conf": 0.95},
        {"seg": "other", "f": 10, "x": 4, "y": 4, "conf": 0.99},
    ]
    path.write_text("\n".join(map(json.dumps, rows)))
    got = fs.read_reference(path, {"s": 100}, [110, 120])
    assert got == {110: [(3, 3, 0.95), (1, 1, 0.9)], 120: []}


def test_summary_counts_first_found_silent_and_who_won():
    ball, wrong = (0, 0, 0.5), (500, 500, 0.9)
    rows = [
        {"xy": (0, 1200), "hare": [(0, 1200, 0.9)], "reference": []},
        {"xy": (0, 0), "hare": [wrong, ball], "reference": [ball]},
    ]
    got = fs.summarize(rows, 1000, 30)
    assert got["near"]["hare"] == {
        "first": 1,
        "in_top_3": 1,
        "found": 1,
        "silent": 0,
    }
    assert got["near"]["reference"]["silent"] == 1
    assert (got["far"]["hare"]["first"], got["far"]["hare"]["in_top_3"]) == (0, 1)
    assert (got["all"]["only_hare_first"], got["all"]["only_reference_first"]) == (1, 1)
    rows[0]["reference"] = None
    assert "reference" not in fs.summarize(rows, 1000, 30)["all"]


def test_wrong_finds_are_grouped_by_place_with_those_above_the_ball_first():
    rows = [
        {"t": 1, "xy": BALL, "hare": [(*BALL, 0.8), (*SHOE, 0.7)]},
        {"t": 9, "xy": BALL, "hare": [(*BALL, 0.8), (125.0, 100.0, 0.6)]},
        {"t": 17, "xy": BALL, "hare": [(500.0, 200.0, 0.55), (310.0, 300.0, 0.5)]},
    ]
    got = review_picks.wrong_places(rows, POLYGON, 0.5, 60, 40)
    assert [(p["id"], p["t"], p["above_ball"], p["also"]) for p in got] == [
        ("w001", 17, True, []),
        ("w002", 1, False, [9]),
    ]


def _game(root, game_id):
    av = pytest.importorskip("av")
    d = root / game_id
    d.mkdir()
    with av.open(str(d / "s0.mp4"), "w") as c:
        st = c.add_stream("mpeg4", rate=20)
        st.width, st.height, st.pix_fmt, st.bit_rate = W, H, "yuv420p", 4_000_000
        img = np.full((H, W, 3), (40, 120, 40), np.uint8)
        for x, y in (BALL, SHOE, OUTSIDE):
            cv2.circle(img, (int(x), int(y)), 5, (255, 255, 255), -1)
        for _ in range(N):
            c.mux(st.encode(av.VideoFrame.from_ndarray(img, format="bgr24")))
        c.mux(st.encode())
    segment = {"seg": "s0", "frames": N, "global_offset": 0, "w": W, "h": H}
    phase = {"phase": "first_half", "start": ["s0", 0], "end": ["s0", N]}
    doc = {
        "game_id": game_id,
        "video_rotation": 0,
        "segments": [segment],
        "field_polygon": FIELD,
        "game_state": [phase],
    }
    (d / "game.json").write_text(json.dumps(doc))
    marks = [
        {"seg": "s0", "f": f, "a": "ball", "p": BALL, "src": "human", "ts": "t"}
        for f in (6, 12)
    ]
    (d / "ball_labels.jsonl").write_text("\n".join(map(json.dumps, marks)))
    seen = {"seg": "s0", "f": 6, "x": BALL[0], "y": BALL[1], "conf": 0.9}
    (d / "autocam_detections.jsonl").write_text(json.dumps(seen) + "\n")
    return d


class _WhiteSpots:
    """Stands in for the model: every white spot is a find, the shoe the strongest."""

    def __init__(self, run, session, keep):
        self.spec, self.frames = {"offsets": [-2, 0, 2], "crop": 256}, {}

    def add(self, t, img):
        self.frames[t] = img

    def __call__(self, t, centre):
        assert all(t + o in self.frames for o in self.spec["offsets"])
        self.last_candidate_peaks = [
            (x, y, s)
            for (x, y), s in ((BALL, 0.8), (SHOE, 0.9), (OUTSIDE, 0.99))
            if math.dist((x, y), centre) < 200
            and self.frames[t][int(y), int(x)].min() > 200
        ]
        return (0, 0, 0)

    def many(self, t, centres, batch):
        peaks, self.last_seconds = [], {"model": 0.0}
        for centre in centres:
            self(t, centre[:2])
            peaks += self.last_candidate_peaks
        return peaks

    def strip(self, t, box):
        x0, y0, wide, high = box
        self.last_candidate_peaks = [
            (x, y, s)
            for (x, y), s in ((BALL, 0.8), (SHOE, 0.9), (OUTSIDE, 0.99))
            if x0 <= x < x0 + wide
            and y0 <= y < y0 + high
            and self.frames[t][int(y), int(x)].min() > 200
        ]
        return (0, 0, 0)


@pytest.fixture
def scored(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    (run / "hare.onnx").write_bytes(b"model")
    manifest = {"onnx_sha256": hc.sha256_bytes(b"model")}
    (run / "manifest.json").write_text(json.dumps(manifest))
    session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    ort = SimpleNamespace(
        SessionOptions=SimpleNamespace, InferenceSession=lambda *a, **k: session
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setattr(follow, "HareModel", _WhiteSpots)
    (tmp_path / "holdout.json").write_text(json.dumps({"sets": [], "games": [HELD]}))
    (tmp_path / "registry.json").write_text(json.dumps([{"game_id": HELD}]))
    monkeypatch.setattr(hc, "HOLDOUT_FILE", tmp_path / "holdout.json")
    held = ["--holdout", str(tmp_path / "holdout.json")]
    held += ["--registry", str(tmp_path / "registry.json")]
    held += ["--holdout-sets-dir", str(tmp_path / "sets")]

    def score(game_id):
        game, folder = _game(tmp_path, game_id), tmp_path / f"out-{game_id}"
        args = ["--game-dir", str(game), "--run", str(run), "--out", str(folder)]
        args += [
            "--stage",
            str(tmp_path / "stage"),
            "--near-y",
            "250",
            "--margin",
            "20",
        ]
        return args, game, folder / f"{game_id}.json"

    return tmp_path, score, held


def test_score_then_cut_the_wrong_finds(scored):
    tmp, score, held = scored
    args, game, out = score(GAME)
    fs.main(args)
    doc = json.loads(out.read_text())
    near = doc["summary"]["near"]
    assert near["marks"] == 2
    # the shoe outranks the ball; the spot far outside the field is never a find
    assert near["hare"] == {"first": 0, "in_top_3": 2, "found": 2, "silent": 0}
    assert near["reference"] == {"first": 1, "in_top_3": 1, "found": 1, "silent": 1}
    assert all(len(r["hare"]) == 2 for r in doc["rows"])
    assert not list((tmp / "stage").iterdir())
    with pytest.raises(SystemExit, match="exists"):
        fs.main(args)

    wrong = ["wrong", "--score", str(out), "--game-dir", str(game)]
    wrong += ["--stage", str(tmp / "stage"), "--out", str(tmp / "sheets"), *held]
    review_picks.main(wrong)
    (place,) = json.loads((tmp / "sheets" / "places.json").read_text())["places"]
    assert (place["xy"], place["above_ball"], place["also"]) == (list(SHOE), True, [12])
    assert (tmp / "sheets" / "wrong-1.jpg").stat().st_size > 1000

    answers = tmp / "answers.json"
    said = {"game_id": GAME, "seg": "s0"}
    answers.write_text(
        json.dumps(
            [
                said | {"f": 12, "use": "leave_out"},
                said | {"f": 6, "use": "spare", "xy": [500.0, 200.0]},
                said | {"game_id": "another", "f": 1, "use": "leave_out"},
            ]
        )
    )
    args = ["checked", "--game-dir", str(game), "--answers", str(answers), *held]
    args += ["--places", str(tmp / "sheets" / "places.json")]
    review_picks.main([*args, "--out", str(tmp / "a.json")])
    got = json.loads((tmp / "a.json").read_text())
    assert got["not_ball"] == [{"t": 6, "x": SHOE[0], "y": SHOE[1]}]
    assert (got["leave_out"], got["side"]) == ([12], 192)
    assert got["spare"] == [{"t": 6, "x": 500.0, "y": 200.0}]
    review_picks.main([*args, "--except", "w001", "--out", str(tmp / "b.json")])
    assert json.loads((tmp / "b.json").read_text())["not_ball"] == []
    with pytest.raises(SystemExit, match="no such place"):
        review_picks.main([*args, "--except", "w9", "--out", str(tmp / "c.json")])


def test_wrong_finds_are_asked_about_and_only_clear_answers_are_taught(scored):
    tmp, score, held = scored
    args, game, out = score(GAME)
    fs.main(args)
    ask = ["ask", "--score", str(out), "--game-dir", str(game), "--title", "t"]
    ask += ["--stage", str(tmp / "stage"), "--out", str(tmp / "set"), *held]
    review_picks.main(ask)
    (item,) = json.loads((tmp / "set" / "manifest.json").read_text())["items"]
    assert "b" not in item and (item["seg"], item["f"]) == ("s0", 6)
    assert item["a"]["xy"] == list(SHOE)
    # the clip starts six frames before: the frames before it are left off, not made up
    assert (len(item["images"]), item["center"]) == (8, 3)
    middle = cv2.imread(str(tmp / "set" / "images" / item["images"][item["center"]]))
    x, y = (int(v * 768) for v in item["a"]["at"])
    assert middle[y, x].min() > 200

    def told(name, **answer):
        row = {"game_id": GAME, "seg": "s0", "f": 6, "spot": list(SHOE)}
        (tmp / "labels.json").write_text(json.dumps([row | answer]))
        review_picks.main(
            ["checked", "--game-dir", str(game), "--picks", str(tmp / "labels.json")]
            + ["--out", str(tmp / name), *held]
        )
        doc = json.loads((tmp / name).read_text())
        return doc["not_ball"], doc["spare"], doc["leave_out"]

    spot = [{"t": 6, "x": SHOE[0], "y": SHOE[1]}]
    assert told("a", answer="not_ball", another_ball=False) == (spot, [], [])
    assert told("b", answer="not_ball", another_ball=True) == ([], [], [])
    assert told("c", answer="spare", another_ball=False) == ([], spot, [])
    assert told("d", answer="ball", another_ball=False) == ([], [], [6])
    assert told("e", answer="skip", another_ball=False) == ([], [], [])
    with pytest.raises(SystemExit, match="not one-spot answers"):
        told("f", game_id="another", answer="not_ball", another_ball=False)

    def screened(name, *ids, picks=()):
        review_picks.main(
            [
                "checked",
                "--game-dir",
                str(game),
                "--out",
                str(tmp / name),
                *held,
                *picks,
            ]
            + ["--asked", str(tmp / "set" / "manifest.json"), "--screened", *ids]
        )
        doc = json.loads((tmp / name).read_text())
        return doc["not_ball"], doc["spare"]

    # what the assistant screened is marked as its own, and a person's answer replaces it
    assert screened("g", item["id"]) == ([spot[0] | {"by": "assistant"}], [])
    told("h", answer="spare", another_ball=False)
    picks = ["--picks", str(tmp / "labels.json")]
    assert screened("i", item["id"], picks=picks) == ([], spot)
    told("j", answer="not_ball", another_ball=False)
    assert screened("k", item["id"], picks=picks) == (spot, [])
    with pytest.raises(SystemExit, match="no such item"):
        screened("l", "k999")


def test_a_held_game_is_scored_but_never_cut_for_training(scored):
    tmp, score, held = scored
    args, game, out = score(HELD)
    fs.main(args)
    wrong = ["wrong", "--score", str(out), "--game-dir", str(game)]
    wrong += ["--stage", str(tmp / "stage"), "--out", str(tmp / "sheets"), *held]
    with pytest.raises(SystemExit, match="held out"):
        review_picks.main(wrong)
    assert not (tmp / "sheets").exists()


def test_strips_give_the_same_score_as_crops(scored):
    tmp, score, _ = scored
    args, _, out = score(GAME)
    fs.main(args)
    crops = json.loads(out.read_text())
    args[args.index("--out") + 1] = str(tmp / "strips")
    fs.main([*args, "--strips"])
    strips = json.loads((tmp / "strips" / f"{GAME}.json").read_text())
    assert strips["strips"] and strips["crops_per_frame"] < crops["crops_per_frame"]
    assert strips["summary"] == crops["summary"] and strips["rows"] == crops["rows"]


def test_many_crops_at_once_give_the_same_score(scored):
    tmp, score, _ = scored
    args, _, out = score(GAME)
    fs.main(args)
    args[args.index("--out") + 1] = str(tmp / "batched")
    fs.main([*args, "--batch", "4"])
    one, many = (json.loads((d / f"{GAME}.json").read_text()) for d in (out.parent, tmp / "batched"))  # fmt: skip
    assert 0 < one["median_seconds"] < 60
    assert (one["batch"], many["batch"]) == (None, 4) and one["rows"] == many["rows"]
    # the check that is run on real marks
    call = ["--finds", str(out.parent), str(tmp / "batched"), "--score", "0.05", "--change", "0.01"]  # fmt: skip
    call += ["--least-share", "0.99", "--least-finds", "1"]
    look_speed.main([*call, "--out", str(tmp / "same.json")])
    assert json.loads((tmp / "same.json").read_text())["rows"][1]["same"]
    many["rows"][0]["hare"] = [[5.0, 5.0, 0.99]]
    (tmp / "batched" / f"{GAME}.json").write_text(json.dumps(many))
    with pytest.raises(SystemExit, match="do not find the same"):
        look_speed.main([*call, "--out", str(tmp / "other.json")])


def test_several_games_are_scored_in_turn_and_totalled(scored):
    tmp, score, _ = scored
    args, _, out = score(GAME)
    second = _game(tmp, HELD)
    fs.main([args[0], str(second), *args[1:]])
    assert json.loads(out.read_text())["summary"]["all"]["marks"] == 2
    total = json.loads((out.parent / "total.json").read_text())
    assert total["games"] == [HELD, GAME]
    assert total["summary"]["all"]["marks"] == 4


def test_a_final_check_game_is_refused_before_anything_is_scored(scored):
    tmp, score, _ = scored
    args, _, out = score(GAME)
    gate = _game(tmp, sorted(hc.GATE_GAMES)[0])
    with pytest.raises(SystemExit, match="gate game"):
        fs.main([args[0], args[1], str(gate), *args[2:]])
    assert not out.parent.exists()


def test_a_frame_that_cannot_be_decoded_fails_the_run(scored, monkeypatch):
    _, score, _ = scored
    args, _, out = score(GAME)
    monkeypatch.setattr(fs, "staged_frames", lambda *a: iter(()))
    with pytest.raises(SystemExit, match="not decoded"):
        fs.main(args)
    assert not out.exists()


def test_a_swipe_set_shows_both_spots_without_saying_whose_they_are(scored):
    tmp, _, held = scored
    data = tmp / "data"
    data.mkdir()
    img = np.full((512, 512, 3), 90, np.uint8)
    frame = cv2.imencode(".jpg", img)[1]
    np.savez(data / "case1.npz", **{f"f{k}": frame for k in range(9)})
    row = {"id": "case1", "game_id": GAME, "seg": "s0", "f": 6, "window": [1000, 200]}
    row |= {"marked": [1300.0, 400.0], "other": [1200.0, 420.0]}
    row["npz_sha256"] = hc.sha256_bytes((data / "case1.npz").read_bytes())
    rows = tmp / "rows.json"
    rows.write_text(json.dumps([row]))
    args = ["swipe", "--rows", str(rows), "--data", str(data), "--title", "t", *held]
    review_picks.main([*args, "--out", str(tmp / "set")])
    (item,) = json.loads((tmp / "set" / "manifest.json").read_text())["items"]
    assert (item["a"]["origin"], item["b"]["origin"]) == ("detector", "human")
    assert item["a"]["at"][0] < 0.5 < item["b"]["at"][0]
    assert all((tmp / "set" / "images" / n).exists() for n in item["images"])
    rows.write_text(json.dumps([row | {"game_id": HELD}]))
    with pytest.raises(SystemExit, match="held out"):
        review_picks.main([*args, "--out", str(tmp / "set2")])


def test_a_find_that_never_moves_is_ignored_and_a_ball_that_passes_is_kept():
    still, ball = (100.0, 100.0, 0.9), (105.0, 100.0, 0.8)
    rows = [
        {"t": t, "xy": [500 + t, 300], "hare": [still, (500.0 + t, 300.0, 0.5)]}
        for t in (0, 1000, 2000, 3000)
    ]
    rows.append({"t": 3010, "xy": [900, 900], "hare": [(900.0, 900.0, 0.7)]})
    kept = ignore_still.drop_still(rows, "hare", radius=8, gap=600, seen=3)
    assert [k[0][:2] for k in kept[:4]] == [(500.0 + r["t"], 300.0) for r in rows[:4]]
    assert kept[4] == [(900.0, 900.0, 0.7)]
    # frames close together say nothing about whether a thing moves
    near = [{"t": t, "xy": [0, 0], "hare": [ball]} for t in (0, 100, 200, 300)]
    assert ignore_still.drop_still(near, "hare", 8, 600, 3) == [[ball]] * 4


def test_finished_scores_are_rescored_without_still_finds(scored, tmp_path):
    _, score, _ = scored
    args, _, out = score(GAME)
    fs.main(args)
    doc = json.loads(out.read_text())
    truth = doc["rows"][0]["xy"]
    doc["rows"] = [
        {
            "t": 1000 * i,
            "xy": [truth[0] + 50 * i, 260],
            "edge": 50.0,
            "hare": [[20, 20, 0.9], [truth[0] + 50 * i, 260, 0.5]],
            "reference": [[truth[0] + 50 * i, 260, 0.5]],
        }
        for i in range(4)
    ]
    out.write_text(json.dumps(doc))
    ignore_still.main(["--scores", str(out.parent), "--out", str(tmp_path / "still")])
    total = json.loads((tmp_path / "still" / "total.json").read_text())
    assert total["before"]["all"]["hare"]["first"] == 0
    assert total["summary"]["all"]["hare"]["first"] == 4
    assert total["changes"]["hare"] == {"fixed": 4, "broken": 0}
    assert total["changes"]["reference"] == {"fixed": 0, "broken": 0}
    # still finds on the field stay; finds outside its outline go
    assert total["summary"]["on_field"]["marks"] == 4
    argv = ["--scores", str(out.parent), "--field-only", "--out", str(tmp_path / "in")]
    with pytest.raises(SystemExit, match="game-dir is missing"):
        ignore_still.main(argv)
    ignore_still.main([*argv, "--game-dir", args[1]])
    total = json.loads((tmp_path / "in" / "total.json").read_text())
    assert total["summary"]["on_field"]["hare"]["first"] == 4
    with pytest.raises(SystemExit, match="exists"):
        ignore_still.main(
            ["--scores", str(out.parent), "--out", str(tmp_path / "still")]
        )


def _metre(points):
    return np.full(len(points), 2.2)  # ten px to the metre


def test_the_path_follows_the_ball_past_a_stronger_find_far_away():
    times = [50 * i for i in range(8)]
    finds = [[(100.0 + 20 * i, 200.0, 0.6)] for i in range(8)]
    finds[3].insert(0, (3000.0, 200.0, 0.95))  # one bright shoe across the field
    finds[5] = []  # the ball was hidden once
    route = field_path.link(times, finds, 20, _metre)
    assert [route[t][0] for t in route] == [100, 120, 140, 160, 180, 220, 240]
    assert 250 not in route


def test_the_path_leaves_a_wrong_start_when_the_ball_is_elsewhere():
    finds = [[(3000.0, 200.0, 0.9)]] * 6 + [[(100.0, 200.0, 0.9)]] * 6
    route = field_path.link([50 * i for i in range(12)], finds, 20, _metre)
    assert route[0][0] == 3000 and route[550][0] == 100
    assert field_path.link([0, 50], [[], []], 20, _metre) == {}


def test_a_weak_find_that_fits_is_better_than_none():
    finds = [[(100.0 + 20 * i, 200.0, 0.25)] for i in range(6)]
    assert len(field_path.link([50 * i for i in range(6)], finds, 20, _metre)) == 6


def test_marks_are_checked_against_the_glide_between_finds():
    route = {0: (0.0, 0.0, 0.9), 100: (1000.0, 0.0, 0.9)}
    marks = {50: (560.0, 300.0), 90: (0.0, 100.0)}
    got = field_path.near_marks(route, marks, near_y=250, half_view=100)
    assert got["all"] == {"marks": 2, "in_view": 1}
    assert got["near"] == {"marks": 1, "in_view": 1}
    assert field_path.near_marks({}, marks, 250, 100)["all"]["in_view"] == 0


def test_a_whole_game_is_searched_without_the_marks_and_then_joined(scored):
    tmp, score, _ = scored
    args, _, _ = score(GAME)
    args = args[: args.index("--near-y")]
    field_path.main(["scan", *args, "--step", "4", "--margin", "20"])
    scans = tmp / f"out-{GAME}"
    doc = json.loads((scans / f"{GAME}.json").read_text())
    assert [r["t"] for r in doc["rows"]] == list(range(2, N - 2, 4))
    assert len(doc["marks"]) == 2 and doc["not_decoded"] == []
    assert doc["rows"][0]["hare"][0][:2] == list(SHOE)
    out = tmp / "path.json"
    field_path.main(["path", "--scans", str(scans), "--out", str(out)])
    game = json.loads(out.read_text())["games"][GAME]
    assert game["hare"]["path"]["all"]["marks"] == 2
    with pytest.raises(SystemExit, match="exists"):
        field_path.main(["path", "--scans", str(scans), "--out", str(out)])


def _moving(x, size=6, still=None):
    img = np.full((600, 1200), 90, np.uint8)
    cv2.circle(img, (x, 300), size, 255, -1)
    if still:
        cv2.circle(img, still, 6, 255, -1)
    return img


def test_only_what_moved_is_searched_and_a_big_thing_is_not_ball_sized():
    field = np.full((600, 1200), 255, np.uint8)
    three = [_moving(x, still=(900, 100)) for x in (400, 430, 460)]
    mask = motion_gate.moved(*three, 12, field)
    centres, small = motion_gate.blobs(mask, lambda p: np.full(len(p), 13.0))
    assert small.all() and np.allclose(centres, [[430, 300]], atol=1)
    crops = motion_gate.cover(centres[small], 1200, 600)
    assert len(crops) == 1 and motion_gate.covered(crops, (430, 300))
    assert not motion_gate.covered(crops, (900, 100))
    player = [_moving(x, size=40) for x in (300, 400, 500)]
    centres, small = motion_gate.blobs(
        motion_gate.moved(*player, 12, field), lambda p: np.full(len(p), 13.0)
    )
    assert len(centres) and not small.any()


def test_the_crops_cover_every_point_and_stay_inside_the_picture():
    rng = np.random.default_rng(3)
    points = rng.uniform((30, 30), (1170, 570), (80, 2))
    crops = motion_gate.cover(points, 1200, 600)
    assert all(motion_gate.covered(crops, p) for p in points)
    assert all(128 <= x <= 1072 and 128 <= y <= 472 for x, y in crops)
    assert len(crops) < 40 and motion_gate.cover([], 1200, 600) == []


def test_a_ball_at_rest_is_reported_as_not_covered(scored):
    tmp, score, _ = scored
    args, game, _ = score(GAME)
    out = tmp / "gate.json"
    argv = ["--game-dir", str(game), "--stage", str(tmp / "stage"), "--out", str(out)]
    motion_gate.main([*argv, "--levels", "40"])
    total = json.loads(out.read_text())["total"]["all"]
    assert total["marks"] == 2 and total["40"]["any"]["covered"] == 0
    with pytest.raises(SystemExit, match="exists"):
        motion_gate.main(argv)
