"""Near/mid dataset builder: held-out guard, canvas from geometry, origin jitter, label rules."""

import cv2
import numpy as np
import pytest

from training.data_prep import near_mid_dataset as nm

# Fairport 05.30's field polygon (display orientation, 7680 x 2160).
POLYGON = [
    [184.6, 1198.8],
    [2534.0, 1378.3],
    [3726.2, 1360.4],
    [5361.6, 1318.7],
    [7452.4, 1235.1],
    [5804.9, 453.5],
    [4427.1, 244.6],
    [3714.2, 202.9],
    [3252.9, 226.7],
    [2318.4, 322.2],
]
SIZE = (7680, 2160)

HELD_OUT_IDS = [
    "heat__2026.06.08_vs_Hilton_Heat_Flaitz_away",
    "heat__2026.05.31_vs_Spencerport_gold_2_away",
    "heat__2026.07.12_vs_Niagara_Falls_Soccer_Club_away",
    "heat__2026.07.06_vs_Chili_Vortex_away",
    "heat__2026.06.10_vs_Lakefront_SC_away",
    "heat__2026.05.31_vs_West_Seneca_Sc_away",
    "heat__2026.05.31_vs_West_Seneca_Sc_away_14.40",
    "flash__2026.03.21_vs_Cuyahoga_Valley_SA_home",
    "heat__2026.06.06_vs_Fairport_away",
    "heat__2026.06.06_vs_Lakefront_SC_Sullivan_away",
    "flash__2026.05.09_vs_Cleveland_Force_SC_White_home",
    "heat__2026.06.01_vs_Pittsford_Mustangs_away",
    "heat__2026.05.07_vs_Pittsford_Mustangs_away",
    "heat__2026.05.07_vs_Pittsford_Mustangs_away_18.28",
    "heat__2026.06.07_vs_BU15_-_Flaitz_away",
    "heat__2026.06.15_vs_Irondequoit_away",
    "heat__2026.06.07_vs_Lakefront_SC_home",
    "heat__2026.05.27_vs_Chili_Vortex_away",
]
ADMITTED_IDS = [
    "heat__2026.05.30_vs_Fairport_away",
    "heat__2026.05.28_vs_Fairport_away",
    "heat__2026.05.30_vs_Western_NY_Flash_away",
    "flash__2026.05.10_vs_Upper_90_FC_home",
    "heat__2026.06.04_vs_Irondequoit_away",
    "heat__2025.05.13_vs_GUFC_home",
    "heat__2024.06.20_vs_Chili_away",
]


@pytest.mark.parametrize("game", HELD_OUT_IDS)
def test_every_held_out_game_is_caught(game):
    assert nm.held_out_reason(game)
    with pytest.raises(nm.HeldOutGameError):
        nm.assert_no_held_out(["heat__2026.05.30_vs_Fairport_away", game])


@pytest.mark.parametrize("game", ADMITTED_IDS)
def test_admitted_games_pass(game):
    assert nm.held_out_reason(game) is None
    nm.assert_no_held_out([game])


def test_band_top_is_where_the_router_reaches_the_threshold():
    geometry = nm.game_geometry(POLYGON, SIZE)
    assert geometry.valid
    tops = {t: nm.band_top(geometry, POLYGON, SIZE, t) for t in (10.0, 12.0, 14.0)}
    assert all(v is not None for v in tops.values())
    assert tops[10.0][0] <= tops[12.0][0] <= tops[14.0][0]
    top, smallest = tops[12.0]
    assert 12.0 <= smallest < 13.0
    pts = nm.field_grid(POLYGON, SIZE)
    d = geometry.expected_ball_diameter_px(pts)
    above = pts[:, 1] < top
    assert not np.any(d[above] >= 12.0)
    assert np.any(d[(pts[:, 1] >= top) & (pts[:, 1] < top + 2 * nm.GRID_PX)] >= 12.0)


def test_band_top_refuses_neutral_geometry():
    geometry = nm.game_geometry(None, SIZE)
    assert nm.band_top(geometry, POLYGON, SIZE, 12.0) is None


def _frame(seed=0, size=SIZE):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (54, 192, 3), dtype=np.uint8)
    return cv2.resize(small, size, interpolation=cv2.INTER_CUBIC)


def _crop(frame, canvas, above=nm.MARGIN_PX, below=nm.MARGIN_PX):
    top = max(0, canvas.top - above)
    return frame[top : min(frame.shape[0], canvas.bottom + below)], top


DAHUA = (4096, 1800)
DAHUA_POLYGON = (np.asarray(POLYGON) * [4096 / 7680, 1800 / 2160]).tolist()


@pytest.mark.parametrize(("size", "polygon"), [(SIZE, POLYGON), (DAHUA, DAHUA_POLYGON)])
def test_trainer_canvas_is_the_products_for_game_bit_for_bit(size, polygon):
    from video_grouper.inference.near_detector import NearCanvas, band_canvas

    product = NearCanvas.for_game(size, polygon)
    canvas = nm.BandCanvas.for_game(size, polygon)
    assert canvas.product() == product
    assert (canvas.source_size, canvas.band_rows, canvas.content_size, canvas.size) == (
        product.source_size,
        product.band_rows,
        product.content_size,
        product.size,
    )
    frame = _frame(3, size)
    crop, crop_top = _crop(frame, canvas)
    got = nm.jittered_canvas(crop, crop_top, canvas)
    want = band_canvas(frame, product)
    assert got.dtype == want.dtype and got.shape == want.shape
    np.testing.assert_array_equal(got, want)


def test_canvas_is_padded_to_the_stride_and_maps_points():
    canvas = nm.BandCanvas.for_game(SIZE, POLYGON)
    assert all(s % 32 == 0 for s in canvas.size)
    assert (
        canvas.size[0] >= canvas.content_size[0]
        and canvas.size[1] >= canvas.content_size[1]
    )
    sx, sy = canvas.scale
    np.testing.assert_allclose(
        canvas.to_canvas([[100.0, canvas.top + 10.0]], dx=2.0, dy=3.0),
        [[100.0 * sx - 2.0, 10.0 * sy - 3.0]],
    )
    spec = canvas.spec()
    assert spec["mode"] == "field_v1" and spec["band_rows"] == list(canvas.band_rows)


def test_whole_pixel_offset_is_a_shifted_window():
    frame = _frame(1)
    canvas = nm.BandCanvas.for_game(SIZE, POLYGON)
    crop, crop_top = _crop(frame, canvas)
    assert canvas.scale[0] == 0.5
    got = nm.jittered_canvas(crop, crop_top, canvas, dx=16.0, dy=0.0)
    window = np.full((canvas.bottom - canvas.top, SIZE[0], 3), 114, np.uint8)
    window[:, : SIZE[0] - 32] = frame[canvas.top : canvas.bottom, 32:]
    want = cv2.resize(window, canvas.content_size, interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(got[: want.shape[0], : want.shape[1]], want)


def test_sub_pixel_offset_moves_content_by_that_amount():
    frame = np.full((SIZE[1], SIZE[0], 3), 40, np.uint8)
    frame[1000:1040, 4000:4040] = 220
    canvas = nm.BandCanvas.for_game(SIZE, POLYGON)
    crop, crop_top = _crop(frame, canvas)
    base = nm.jittered_canvas(crop, crop_top, canvas)
    moved = nm.jittered_canvas(crop, crop_top, canvas, dx=0.5, dy=0.5)
    cx, cy = (int(v) for v in canvas.to_canvas([[4020.0, 1020.0]])[0])

    def centroid(img):
        g = img[cy - 30 : cy + 30, cx - 30 : cx + 30, 0].astype(float) - 40
        g[g < 0] = 0
        ys, xs = np.indices(g.shape)
        return np.array([(g * xs).sum(), (g * ys).sum()]) / g.sum()

    np.testing.assert_allclose(centroid(base) - centroid(moved), [0.5, 0.5], atol=0.05)


def test_jitter_refuses_rows_the_stored_crop_lacks():
    canvas = nm.BandCanvas.for_game(DAHUA, DAHUA_POLYGON)
    frame = _frame(0, DAHUA)
    tight, top = _crop(frame, canvas, above=0, below=0)
    assert top > 0 and canvas.bottom < DAHUA[1]
    nm.jittered_canvas(tight, top, canvas)
    with pytest.raises(ValueError):
        nm.jittered_canvas(tight, top, canvas, dy=-16.0)
    with pytest.raises(ValueError):
        nm.jittered_canvas(tight, top, canvas, dy=16.0)


def test_shift_stability_counts_survivors_and_spread():
    frames = [
        {
            "key": 1,
            "balls": [(100.0, 100.0)],
            "canvas_xy": [(50.0, 50.0)],
            "content": (400, 300),
        },
        {
            "key": 2,
            "balls": [(500.0, 500.0)],
            "canvas_xy": [(250.0, 250.0)],
            "content": (400, 300),
        },
        {
            "key": 3,
            "balls": [(20.0, 20.0)],
            "canvas_xy": [(10.0, 10.0)],
            "content": (400, 300),
        },
        {
            "key": 4,
            "balls": [(300.0, 300.0)],
            "canvas_xy": [(150.0, 150.0)],
            "content": (400, 300),
        },
    ]

    def detect(frame, dx, dy):
        if frame["key"] == 1:
            return [[101.0, 100.0, 0.9 - 0.1 * (dx > 10)]]
        if frame["key"] == 2:
            return [[500.0, 500.0, 0.5 if dx == 0 else 0.2]]
        if frame["key"] == 3:
            return [[20.0, 20.0, 0.9]]
        return [[300.0, 300.0, 0.1 if dx == 0 else 0.8]]

    offsets = [(0, 0), (0.5, 0.5), (16, 16)]
    report = nm.shift_stability(detect, frames, offsets, match_px=6.0)
    assert report["counted"] == 2 and report["survived"] == 1
    assert report["survive_share"] == 0.5
    assert report["left_out_near_canvas_edge"] == 1
    assert report["found_only_shifted"] == 1
    with pytest.raises(ValueError):
        nm.shift_stability(detect, frames, [(1, 1), (0, 0)])


def test_trusted_label_rows():
    fixed = {"a": "ball", "p": [1, 2], "src": "human", "frame_fix": {"offset": -1}}
    new = {"a": "ball", "p": [1, 2], "src": "human", "ts": "2026-12-09T16:27:22+00:00"}
    old = {"a": "ball", "p": [1, 2], "src": "human", "ts": "2026-07-02T15:21:32+00:00"}
    machine = {"a": "ball", "p": [1, 2], "src": "autocam", "ts": "2026-12-10T00:00:00"}
    assert nm.trusted_label_row(fixed)
    assert nm.trusted_label_row(new)
    assert nm.trusted_label_row(old) is None
    assert nm.trusted_label_row(machine) is None


def test_tile_labels_follow_the_frame_fix_and_skip_unverified_rows():
    measure = {
        "records": [
            {
                "split": "train",
                "file": "g_100_1000_500.jpg",
                "game": "g",
                "frame": 100,
                "cx": 10.0,
                "cy": 20.0,
                "d": 15.0,
            },
            {
                "split": "train",
                "file": "g_200_1000_500.jpg",
                "game": "g",
                "frame": 200,
                "cx": 10.0,
                "cy": 20.0,
                "d": None,
                "reason": "touches_window",
            },
            {
                "split": "train",
                "file": "g_300_1000_500.jpg",
                "game": "g",
                "frame": 300,
                "cx": 10.0,
                "cy": 20.0,
                "d": 12.0,
            },
            {
                "split": "valid",
                "file": "g_400_1000_500.jpg",
                "game": "g",
                "frame": 400,
                "cx": 10.0,
                "cy": 20.0,
                "d": 12.0,
            },
        ]
    }
    moved = {"g": {100: (99, (1010.0, 520.0)), 300: (301, None)}}
    unverified = {"g": {200: [(1011.0, 521.0)]}}
    balls, counts = nm.tile_balls(measure, moved, unverified)
    assert [(b.frame, b.register["frame"]) for b in balls] == [(99, 100)]
    assert counts["left out: frame fixed to a row with no ball position"] == 1
    assert counts["left out: human row frame not verified"] == 1
    assert balls[0].measured_d == 15.0


def test_box_size_and_weight():
    assert nm.box_size(None, None, 14.0) == (pytest.approx(16.8), "expected")
    assert nm.box_size(None, 20.0, 14.0) == (pytest.approx(24.0), "measured")
    assert nm.box_size(18.0, 20.0, 14.0) == (pytest.approx(21.6), "human")
    assert nm.box_size(None, 20.0, 14.0, 25.0) == (pytest.approx(30.0), "image")
    assert nm.box_size(18.0, 20.0, 14.0, 25.0) == (pytest.approx(21.6), "human")
    ambiguous = nm.Ball("g", 1, 0.0, 0.0, "b_tile", "", measure_reason="touches_window")
    clear = nm.Ball("g", 1, 0.0, 0.0, "b_tile", "", measured_d=14.0)
    assert nm.box_weight(ambiguous) == nm.AMBIGUOUS_WEIGHT
    assert nm.box_weight(clear) == 1.0


def test_machine_runs_need_three_consecutive_samples():
    good = np.array([1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1], dtype=bool)
    np.testing.assert_array_equal(
        nm.machine_runs(good), [0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1]
    )


def test_spaced_caps_and_spaces_frames():
    picked = nm.spaced(list(range(0, 1000, 4)), spacing=25, cap=10)
    assert len(picked) == 10
    assert all(b - a >= 25 for a, b in zip(picked, picked[1:], strict=False))


def test_dedupe_merges_sources_at_one_position():
    a = nm.Ball("g", 5, 100.0, 100.0, "human_label", "h", human_d=14.0)
    b = nm.Ball(
        "g", 5, 102.0, 101.0, "b_tile", "t", measured_d=13.0, register={"frame": 5}
    )
    c = nm.Ball("g", 5, 300.0, 100.0, "b_tile", "t")
    out = nm.dedupe([a, b, c])
    assert len(out) == 2
    assert out[0].source == "human_label+b_tile"
    assert out[0].human_d == 14.0 and out[0].measured_d == 13.0 and out[0].register


def test_hard_spots_are_categorised_and_keep_away_from_the_ball():
    geometry = nm.game_geometry(POLYGON, SIZE)
    ball = (3700.0, 1300.0)
    cands = [
        [3700.0, 1300.0, 0.9],  # the ball itself
        [3720.0, 1310.0, 0.8],  # too close to the ball
        [3000.0, 1250.0, 0.2],  # too weak
        [2000.0, 1200.0, 0.7],  # removed as a fixed response
        [5000.0, 1200.0, 0.7],  # head: top quarter of a person box
        [7000.0, 1700.0, 0.7],  # below the near line
        [4400.0, 1250.0, 0.7],  # on the field
    ]
    kept = [c for c in cands if c[0] != 2000.0]
    people = [[4980.0, 1180.0, 5020.0, 1300.0]]
    spots = nm.hard_spots(cands, kept, ball, POLYGON, people, geometry)
    cats = {(s["x"], s["category"]) for s in spots}
    assert cats == {
        (2000.0, "static spot"),
        (5000.0, "head"),
        (7000.0, "off field"),
        (4400.0, "on field other"),
    }


def test_frame_measure_sizes_a_drawn_ball():
    image = np.full((400, 600, 3), (40, 120, 40), np.uint8)
    cv2.circle(image, (300, 200), 12, (235, 235, 235), -1)
    m = nm.measure_on_frame(image, 300.0, 200.0, 13.0)
    assert m["d"] == pytest.approx(25.0, abs=2.5)
    ball = nm.Ball("g", 1, 300.0, 200.0, "machine_b", "")
    assert nm.box_weight(ball, m) == 1.0
    assert (
        nm.box_weight(ball, {"d": None, "reason": "touches_window"})
        == nm.AMBIGUOUS_WEIGHT
    )


def test_excluded_runs_are_refused(tmp_path):
    run = tmp_path / "nyrush20250517"
    run.mkdir()
    with pytest.raises(ValueError, match="excluded"):
        nm.machine_run(run, lambda name, path: path)


def test_round5_rows_carry_their_registration_tile():
    row = {
        "game": "heat__2026.05.30_vs_Fairport_away",
        "frame": 15935,
        "registration": {
            "frame": 15935,
            "reference": "heat__2026.05.30_vs_Fairport_away_15935_3925_136.jpg",
        },
    }
    assert nm.round5_register(row) == {
        "frame": 15935,
        "tile": row["registration"]["reference"],
        "origin": (3925, 136),
        "tile_frame": 15935,
    }
    assert nm.round5_register({"game": "g", "frame": 1}) is None
    assert nm.round5_register({**row, "frame": 15934})["frame"] == 15934
    with pytest.raises(ValueError):
        nm.round5_register({**row, "frame": 15937})


def test_production_runs_are_refused(tmp_path):
    run = tmp_path / "somegame20250101"
    run.mkdir()
    (run / "spec.json").write_text("{}")
    with pytest.raises(ValueError, match="frame axis"):
        nm.machine_run(run, lambda name, path: path)


def test_partial_half_runs_are_refused(tmp_path):
    run = tmp_path / "somegame__h1"
    run.mkdir()
    (run / "produced_on.json").write_text('{"partial": true, "grid": {}}')
    with pytest.raises(ValueError, match="partial"):
        nm.machine_run(run, lambda name, path: path)


def test_frame_measure_refuses_balls_at_the_edge():
    image = np.full((400, 600, 3), (40, 120, 40), np.uint8)
    cv2.circle(image, (300, 396), 12, (235, 235, 235), -1)
    assert nm.measure_on_frame(image, 300.0, 396.0, 13.0)["reason"] == "frame_edge"
    assert (
        nm.measure_on_frame(image, 300.0, 200.0, float("nan"))["reason"]
        == "no_expected_size"
    )


def test_ignore_region_is_the_ball_box_grown_generously():
    ball = nm.Ball("g", 1, 100.0, 200.0, "human_label", "row", human_d=20.0)
    region = nm.ignore_region(ball, 9.0)
    box = nm.BOX_FACTOR * 20.0
    assert region["ball_side"] == box
    assert region["side"] == max(
        nm.IGNORE_GROWTH * box, box + 2 * nm.IGNORE_MIN_MARGIN_PX
    )
    small = nm.ignore_region(nm.Ball("g", 1, 0.0, 0.0, "round5", "far"), 5.0)
    assert small["side"] == 5.0 * nm.BOX_FACTOR + 2 * nm.IGNORE_MIN_MARGIN_PX
    unknown = nm.ignore_region(nm.Ball("g", 1, 0.0, 0.0, "round5", "far"), float("nan"))
    assert unknown["expected_d"] is None
    assert unknown["ball_side"] == nm.BOX_FACTOR * nm.IGNORE_FALLBACK_D_PX


def _near_run(n=60, stride=16):
    """A half run with Near rows and person boxes: a static response every sample, and on sample
    10 one response of each kind."""
    keys = [k * stride for k in range(n)]
    near = {str(k): [[2000.0, 1250.0, 0.6]] for k in keys}
    people = {str(k): [] for k in keys}
    f = keys[10]
    near[str(f)] += [
        [5000.0, 1200.0, 0.7],  # head or player: top third of a person box
        [7000.0, 1700.0, 0.7],  # below field
        [4400.0, 1250.0, 0.7],  # other
        [3100.0, 1250.0, 0.7],  # beside a human-set ball two samples away
        [3530.0, 1250.0, 0.7],  # beside the tracked ball on the next sample
        [4800.0, 1250.0, 0.2],  # too weak
    ]
    people[str(f)] = [[4980.0, 1180.0, 5020.0, 1300.0, 0.9]]
    near[str(keys[20])] += [[4400.0, 1250.0, 0.7]]  # no tracked ball on that frame
    track = {k: (3700.0, 1300.0) for k in keys if k != keys[20]}
    track[keys[11]] = (3500.0, 1250.0)
    known = {keys[12]: [(3120.0, 1260.0)]}
    det = {"fps": 20.0, "src_h": 2160, "near_frames": near, "people": people}
    return det, track, known, keys


def test_near_hard_negatives_follow_the_rule(monkeypatch):
    geometry = nm.game_geometry(POLYGON, SIZE)
    det, track, known, keys = _near_run()
    monkeypatch.setattr(nm, "NEAR_HARD_CAP_PER_GAME_GROUP", 3)
    out, counts = nm.near_hard_negatives(det, POLYGON, geometry, [], known, track)
    f = keys[10]
    on_f = {(h["x"], h["category"]) for h in out.get(f, [])}
    assert {
        (5000.0, "head or player"),
        (7000.0, "below field"),
        (4400.0, "other"),
    } <= on_f
    assert not {x for x, _ in on_f} & {3100.0, 3530.0, 4800.0}
    assert all(h["source"] == "near" for hs in out.values() for h in hs)
    static = sorted(
        g for g, hs in out.items() for h in hs if h["category"] == "static spot"
    )
    assert len(static) == 3  # capped, spread over the run
    assert static[0] == keys[0] and static[-1] == keys[-1]
    assert keys[20] not in out
    assert counts["left out: no tracked ball on the frame"] == 2
    assert counts["left out: within reach of a known or tracked ball"] == 2


def test_near_hard_negatives_outside_active_play_are_left_out():
    geometry = nm.game_geometry(POLYGON, SIZE)
    det, track, known, keys = _near_run()
    out, counts = nm.near_hard_negatives(
        det, POLYGON, geometry, [(keys[30], keys[-1])], known, track
    )
    assert min(out) >= keys[30]
    assert counts["left out: outside active play"] > 0


def test_near_hard_negative_frame_needs_a_point_outside_ignore_regions(tmp_path):
    canvas = nm.BandCanvas.for_game(SIZE, POLYGON)
    (tmp_path / "crops").mkdir()
    image = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    y = (canvas.top + canvas.bottom) / 2
    track = nm.ignore_region(nm.Ball("g", 5, 3000.0, y, "b_track", ""), 14.0)
    inside = {"x": 3005.0, "y": y, "category": "other", "source": "near"}
    outside = {"x": 4500.0, "y": y, "category": "other", "source": "near"}

    def run(hard, frame):
        rejected = []
        row = nm.cut(
            "g", frame, image, [], "negative", nm.NEAR_HARD_ORIGIN, canvas, {}, {},
            tmp_path, print, rejected, 0, hard, set(), [track],
        )  # fmt: skip
        return row, rejected

    row, rejected = run([inside], 5)
    assert row is None and "ignore region" in rejected[0]["reason"]
    row, _ = run([inside, outside], 6)
    assert row["hard_negatives"] == [outside]
    assert row["ignore"] == [track]
