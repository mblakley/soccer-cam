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


# ---- canvas-scale crops (near_mid_dataset/2) -------------------------------------------------


@pytest.mark.parametrize(("size", "polygon"), [(SIZE, POLYGON), (DAHUA, DAHUA_POLYGON)])
def test_stored_canvas_crop_at_zero_jitter_is_band_canvas_bit_for_bit(size, polygon):
    """Condition 1 (coordinator, 2026-12-17): the stored crop, before JPEG, at zero jitter is the
    product's band_canvas(frame, NearCanvas.for_game(...)) byte for byte."""
    from video_grouper.inference.near_detector import NearCanvas, band_canvas

    frame = _frame(5, size)
    canvas = nm.BandCanvas.for_game(size, polygon)
    crop, end = nm.canvas_crop(frame, canvas)
    want = band_canvas(frame, NearCanvas.for_game(size, polygon))
    got = nm.canvas_crop_input(crop, end, canvas)
    assert got.dtype == want.dtype and got.shape == want.shape
    np.testing.assert_array_equal(got, want)
    # the rows below the band hold enough for the largest jitter
    assert (
        crop.shape[0] - canvas.content_size[1] >= nm.JITTER_CANVAS_PX or end == size[1]
    )


def test_canvas_crop_whole_pixel_offset_is_a_shifted_window():
    canvas = nm.BandCanvas.for_game(SIZE, POLYGON)
    crop, end = nm.canvas_crop(_frame(2), canvas)
    cw, ch = canvas.content_size
    got = nm.canvas_crop_input(crop, end, canvas, dx=16.0, dy=8.0)
    want = np.full((ch, cw, 3), 114, np.uint8)
    want[:, : cw - 16] = crop[8 : 8 + ch, 16:]
    np.testing.assert_array_equal(got[:ch, :cw], want)
    assert (got[ch:] == 114).all()  # the padding stays grey, as band_canvas pads


def test_canvas_crop_jitter_matches_native_jitter_at_an_exact_scale():
    """Where the scale is exactly 0.5 (Reolink's x), whole-pixel jitter of the stored crop is the
    native jitter. (This polygon's band gives y a scale of 0.4997, so y shifts differ slightly.)"""
    canvas = nm.BandCanvas.for_game(SIZE, POLYGON)
    assert canvas.scale[0] == 0.5
    frame = _frame(4)
    crop, end = nm.canvas_crop(frame, canvas)
    native, top = _crop(frame, canvas)
    for dx, dy in ((0, 0), (16, 0), (31, 0), (3, 0)):
        np.testing.assert_array_equal(
            nm.canvas_crop_input(crop, end, canvas, dx, dy),
            nm.jittered_canvas(native, top, canvas, dx, dy),
        )


def test_canvas_crop_sub_pixel_offset_moves_content_by_that_amount():
    frame = np.full((SIZE[1], SIZE[0], 3), 40, np.uint8)
    frame[1000:1040, 4000:4040] = 220
    canvas = nm.BandCanvas.for_game(SIZE, POLYGON)
    crop, end = nm.canvas_crop(frame, canvas)
    base = nm.canvas_crop_input(crop, end, canvas)
    cx, cy = (int(v) for v in canvas.to_canvas([[4020.0, 1020.0]])[0])

    def centroid(img):
        g = img[cy - 30 : cy + 30, cx - 30 : cx + 30, 0].astype(float) - 40
        g[g < 0] = 0
        ys, xs = np.indices(g.shape)
        return np.array([(g * xs).sum(), (g * ys).sum()]) / g.sum()

    for dx, dy in ((0.5, 0.5), (0.25, 0.75), (3.4, 1.6)):
        moved = nm.canvas_crop_input(crop, end, canvas, dx, dy)
        np.testing.assert_allclose(
            centroid(base) - centroid(moved), [dx, dy], atol=0.05
        )


def test_canvas_crop_refuses_rows_it_does_not_hold():
    canvas = nm.BandCanvas.for_game(DAHUA, DAHUA_POLYGON)
    crop, end = nm.canvas_crop(_frame(0, DAHUA), canvas)
    assert canvas.top > 0
    with pytest.raises(ValueError):
        nm.canvas_crop_input(crop, end, canvas, dy=-1.0)
    with pytest.raises(ValueError):
        nm.canvas_crop_input(
            crop[: canvas.content_size[1]], canvas.bottom, canvas, dy=1.0
        )
    nm.canvas_crop_input(crop, end, canvas, dy=nm.JITTER_CANVAS_PX - 0.01)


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
    """A half run with Near rows, B rows and person boxes: a static response every sample, and on
    sample 10 one response of each kind."""
    keys = [k * stride for k in range(n)]
    near = {str(k): [[2000.0, 1250.0, 0.6]] for k in keys}
    people = {str(k): [] for k in keys}
    b_rows = {str(k): [] for k in keys}
    f = keys[10]
    near[str(f)] += [
        [5000.0, 1200.0, 0.7],  # head or player: top third of a person box
        [7000.0, 1700.0, 0.7],  # below field
        [4400.0, 1250.0, 0.7],  # other
        [4100.0, 1250.0, 0.7],  # looks like a ball: B fires there too
        [3100.0, 1250.0, 0.7],  # beside a human-set ball two samples away
        [3530.0, 1250.0, 0.7],  # beside the tracked ball on the next sample
        [4800.0, 1250.0, 0.2],  # too weak
    ]
    b_rows[str(f)] = [[4102.0, 1251.0, 0.5, 0.0]]
    people[str(f)] = [[4980.0, 1180.0, 5020.0, 1300.0, 0.9]]
    near[str(keys[20])] += [[4400.0, 1250.0, 0.7]]  # no tracked ball on that frame
    track = {k: (3700.0, 1300.0) for k in keys if k != keys[20]}
    track[keys[11]] = (3500.0, 1250.0)
    known = {keys[12]: [(3120.0, 1260.0)]}
    det = {
        "fps": 20.0,
        "src_h": 2160,
        "near_frames": near,
        "people": people,
        "frames": b_rows,
    }
    return det, track, known, keys


def test_near_hard_negatives_follow_the_rule():
    geometry = nm.game_geometry(POLYGON, SIZE)
    det, track, known, keys = _near_run()
    out, counts = nm.near_hard_negatives(det, POLYGON, geometry, [], known, track)
    f = keys[10]
    # only the frame with a negative is picked; static spots alone never pick a frame
    assert set(out) == {f}
    on_f = {(h["x"], h["category"]) for h in out[f]}
    assert on_f == {
        (5000.0, "head or player"),
        (7000.0, "below field"),
        (4400.0, "other"),
        (4100.0, "looks like a ball"),
        (
            2000.0,
            "static spot",
        ),  # carried on the picked frame, as an ignore region later
    }
    assert all(h["source"] == "near" for h in out[f])
    assert counts["left out: no tracked ball on the frame"] == 2
    assert counts["left out: within reach of a known or tracked ball"] == 2


def test_near_hard_negative_frames_are_capped_per_group(monkeypatch):
    geometry = nm.game_geometry(POLYGON, SIZE)
    det, track, known, keys = _near_run()
    for i, k in enumerate(keys):
        if k not in (keys[10], keys[20]):  # a response that moves: not a static spot
            det["near_frames"][str(k)].append([4400.0 + 20.0 * i, 1250.0, 0.7])
    monkeypatch.setattr(nm, "NEAR_HARD_CAP_PER_GAME_GROUP", 3)
    out, counts = nm.near_hard_negatives(det, POLYGON, geometry, [], known, track)
    assert counts["frames picked: other"] == 3
    assert min(out) == keys[0] and max(out) == keys[-1]  # spread over the run


def test_near_hard_negatives_outside_active_play_are_left_out():
    geometry = nm.game_geometry(POLYGON, SIZE)
    det, track, known, keys = _near_run()
    out, counts = nm.near_hard_negatives(
        det, POLYGON, geometry, [(keys[30], keys[-1])], known, track
    )
    assert out == {}
    assert counts["left out: outside active play"] > 0


def _cut(
    tmp_path, frame, hard=(), balls=(), kind="negative", origin=None, extra=(), draw=()
):
    canvas = nm.BandCanvas.for_game(SIZE, POLYGON)
    (tmp_path / "crops").mkdir(exist_ok=True)
    image = np.full((SIZE[1], SIZE[0], 3), (40, 120, 40), np.uint8)
    for b in balls:
        if b.measured_d:  # draw the ball the image measure should find
            cv2.circle(
                image, (int(b.x), int(b.y)), int(b.measured_d / 2), (235, 235, 235), -1
            )
    for x, y, d, colour in draw:
        cv2.circle(image, (int(x), int(y)), int(d / 2), colour, -1)
    expected = {id(b): 14.0 for b in balls}
    rejected = []
    row = nm.cut(
        "g", frame, image, list(balls), kind, origin or nm.NEAR_HARD_ORIGIN, canvas, {},
        expected, tmp_path, print, rejected, 0, list(hard), {id(b) for b in balls},
        list(extra),
    )  # fmt: skip
    return row, rejected, canvas


def test_near_hard_negative_frame_needs_a_point_outside_ignore_regions(tmp_path):
    canvas = nm.BandCanvas.for_game(SIZE, POLYGON)
    y = (canvas.top + canvas.bottom) / 2
    track = nm.ignore_region(nm.Ball("g", 5, 3000.0, y, "b_track", ""), 14.0)
    inside = {"x": 3005.0, "y": y, "category": "other", "source": "near"}
    outside = {"x": 4500.0, "y": y, "category": "other", "source": "near"}
    row, rejected, _ = _cut(tmp_path, 5, [inside], extra=[track])
    assert row is None and "ignore region" in rejected[0]["reason"]
    row, _, _ = _cut(tmp_path, 6, [inside, outside], extra=[track])
    assert row["hard_negatives"] == [outside]
    assert row["ignore"] == [track]


def test_static_and_ball_like_spots_are_ignored_only_where_the_image_shows_a_ball(
    tmp_path,
):
    canvas = nm.BandCanvas.for_game(SIZE, POLYGON)
    y = (canvas.top + canvas.bottom) / 2
    white, black = (235, 235, 235), (20, 20, 20)
    static_ball = {
        "x": 2000.0,
        "y": y,
        "category": "static spot",
        "source": "near",
        "expected_d": 14.0,
    }
    ball_like = {
        "x": 2500.0,
        "y": y,
        "category": "looks like a ball",
        "source": "near",
        "expected_d": 14.0,
    }
    static_bag = {
        "x": 5500.0,
        "y": y,
        "category": "static spot",
        "source": "b",
        "expected_d": 14.0,
    }
    head = {"x": 4500.0, "y": y, "category": "head or player", "source": "near"}
    draw = [(2000, y, 16, white), (2500, y, 16, white), (5500, y, 80, black)]
    row, _, _ = _cut(tmp_path, 7, [static_ball, ball_like, static_bag, head], draw=draw)
    assert sorted(h["x"] for h in row["hard_negatives"]) == [4500.0, 5500.0]
    assert sorted((g["x"], g["why"]) for g in row["ignore"]) == [
        (2000.0, "static spot"),
        (2500.0, "looks like a ball"),
    ]
    # only spots that are balls: no negative left, the frame is rejected
    row, rejected, _ = _cut(tmp_path, 8, [static_ball, ball_like], draw=draw[:2])
    assert row is None and rejected


def test_a_ball_in_the_image_is_ignored_whatever_its_category(tmp_path):
    """A still ball is a real ball: off field, on a player or anywhere else, a spot the image shows
    as a ball is an ignore region, never a negative."""
    canvas = nm.BandCanvas.for_game(SIZE, POLYGON)
    y = (canvas.top + canvas.bottom) / 2
    white, black = (235, 235, 235), (20, 20, 20)
    spots = [
        {"x": x, "y": y, "category": cat, "source": src, "expected_d": 14.0}
        for x, cat, src in (
            (1500.0, "off field", "b"),
            (2500.0, "on field other", "b"),
            (3500.0, "below field", "near"),
            (4500.0, "head or player", "near"),
            (5500.0, "other", "near"),
            (6500.0, "below field", "near"),  # a dark bag: stays a negative
        )
    ]
    draw = [(x, y, 16, white) for x in (1500, 2500, 3500, 4500, 5500)]
    draw.append((6500, y, 80, black))
    row, _, _ = _cut(tmp_path, 10, spots, draw=draw)
    assert [h["x"] for h in row["hard_negatives"]] == [6500.0]
    assert row["hard_negatives"][0]["image_check"] == "not a ball in the image"
    assert sorted((g["x"], g["why"], g["source"]) for g in row["ignore"]) == [
        (1500.0, "off field", "b_hard"),
        (2500.0, "on field other", "b_hard"),
        (3500.0, "below field", "near_hard"),
        (4500.0, "head or player", "near_hard"),
        (5500.0, "other", "near_hard"),
    ]
    assert {g["source"] for g in row["ignore"]} <= set(nm.HARD_IGNORE_SOURCES)


def test_a_ball_like_spot_beside_a_box_is_not_an_ignore_region_over_it(tmp_path):
    canvas = nm.BandCanvas.for_game(SIZE, POLYGON)
    y = (canvas.top + canvas.bottom) / 2
    ball = nm.Ball("g", 11, 3000.0, y, "machine_b", "", measured_d=16.0)
    beside = {"x": 3030.0, "y": y, "category": "on field other", "source": "b",
              "expected_d": 14.0}  # fmt: skip
    row, _, _ = _cut(tmp_path, 11, [beside], balls=[ball], kind="positive", origin="x")
    assert [b["x"] for b in row["boxes"]] == [3000.0]
    assert not [g for g in row["ignore"] if g["source"] in nm.HARD_IGNORE_SOURCES]
    assert row["hard_negatives"] == []


def test_machine_box_is_sized_from_the_image_or_ignored():
    b = nm.Ball("g", 1, 0.0, 0.0, "machine_b", "")
    assert nm.machine_box_refusal(b, {"d": 14.0}, 14.0) is None
    assert (
        nm.machine_box_refusal(b, {"d": 40.0}, 14.0) is None
    )  # near the camera: 2-4x is real
    assert "dark patch" in nm.machine_box_refusal(b, {"d": 7.0}, 14.0)
    assert "darker" in nm.machine_box_refusal(b, {"d": 14.0, "polarity": "dark"}, 14.0)
    assert "no clean image fit" in nm.machine_box_refusal(
        b, {"d": None, "reason": "spread"}, 14.0
    )
    assert nm.machine_box_refusal(b, {"d": 60.0}, 14.0)
    held = nm.Ball("g", 1, 0.0, 0.0, "machine_b", "", held=True)
    assert "held" in nm.machine_box_refusal(held, {"d": 14.0}, 14.0)


def test_held_ball_is_above_the_feet_inside_a_person_box():
    person = [[100.0, 100.0, 140.0, 200.0, 0.9]]
    assert nm.held_ball((120.0, 150.0), person)  # chest height
    assert not nm.held_ball((120.0, 190.0), person)  # at the feet
    assert not nm.held_ball((160.0, 150.0), person)  # beside the player


def test_unsized_machine_box_becomes_ignore_and_empty_positive_is_rejected(tmp_path):
    canvas = nm.BandCanvas.for_game(SIZE, POLYGON)
    y = (canvas.top + canvas.bottom) / 2
    drawn = nm.Ball("g", 9, 3000.0, y, "machine_b", "", measured_d=20.0)
    blank = nm.Ball("g", 9, 5000.0, y, "machine_b", "")  # nothing to measure there
    row, _, _ = _cut(tmp_path, 9, balls=[drawn, blank], kind="positive", origin="x")
    assert [b["x"] for b in row["boxes"]] == [3000.0]
    assert row["boxes"][0]["size_source"] == "image"
    assert [g["x"] for g in row["ignore"]] == [5000.0]
    assert "no clean image fit" in row["ignore"][0]["why"]
    row, rejected, _ = _cut(tmp_path, 10, balls=[blank], kind="positive", origin="x")
    assert row is None and "no box left" in rejected[0]["reason"]


def test_hard_share_is_trimmed_from_near_only_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(nm, "HARD_FRAME_SHARE_MAX", 0.4)
    rows = []
    for i in range(10):
        near = i < 6
        crop = tmp_path / f"c{i}.jpg"
        crop.write_bytes(b"x")
        rows.append(
            {
                "crop": crop.name,
                "negative_from": nm.NEAR_HARD_ORIGIN if near else None,
                "hard_negatives": [{"x": 0}] if near else [],
            }
        )
    kept, dropped = nm.trim_hard_share(rows, tmp_path)
    hard = sum(1 for r in kept if r["hard_negatives"])
    assert hard <= 0.4 * len(kept) and dropped == 4  # 2 of 6 rows
    assert len(list(tmp_path.glob("c*.jpg"))) == 6


def test_build_readme_carries_provenance():
    manifest = {
        "schema": nm.SCHEMA,
        "built": "2026-12-17T14:00:00",
        "minutes": 10.5,
        "code_commit": "abc123",
        "builder_sha256": "b" * 64,
        "dataset_sha256": "d" * 64,
        "inputs": {"registry": {"path": "F:/r.json", "sha256": "e" * 64}},
        "counts": {
            "frames": 3,
            "positive_frames": 2,
            "negative_frames": 1,
            "boxes": 2,
            "boxes_by_source": {"machine_b": 2},
        },
    }
    text = nm.build_readme(manifest, "m" * 64)
    for want in (
        "abc123",
        "b" * 64,
        "d" * 64,
        "m" * 64,
        "F:/r.json",
        "e" * 64,
        "canvas scale",
    ):
        assert want in text


def test_a_ball_sized_dark_spot_drops_every_negative_on_its_frame(tmp_path):
    """A dark ball-sized fit (a shadowed or half-hidden ball the light check misses) may be a
    second ball: no spot on that frame is a negative; the frame and its box stay."""
    canvas = nm.BandCanvas.for_game(SIZE, POLYGON)
    y = (canvas.top + canvas.bottom) / 2
    ball = nm.Ball("g", 12, 3000.0, y, "machine_b", "", measured_d=16.0)
    dark = {"x": 5000.0, "y": y, "category": "off field", "source": "b",
            "expected_d": 14.0}  # fmt: skip
    bag = {"x": 6500.0, "y": y, "category": "off field", "source": "b",
           "expected_d": 14.0}  # fmt: skip
    draw = [(5000, y, 16, (20, 20, 20)), (6500, y, 80, (20, 20, 20))]
    row, _, _ = _cut(
        tmp_path, 12, [dark, bag], balls=[ball], kind="positive", origin="x", draw=draw
    )
    assert [b["x"] for b in row["boxes"]] == [3000.0]
    assert row["hard_negatives"] == []
    assert sorted(h["x"] for h in row["hard_negatives_dropped"]) == [5000.0, 6500.0]
    assert {h["dropped"] for h in row["hard_negatives_dropped"]} == {
        nm.SECOND_BALL_DROP
    }


def test_a_spot_reviewed_as_a_ball_is_never_a_negative(tmp_path, monkeypatch):
    canvas = nm.BandCanvas.for_game(SIZE, POLYGON)
    y = (canvas.top + canvas.bottom) / 2
    spots = [
        {"x": x, "y": y, "category": "other", "source": "near", "expected_d": 14.0}
        for x in (2000.0, 5000.0)
    ]
    monkeypatch.setitem(
        nm.REVIEWED_NOT_NEGATIVE, ("g", 13, 2000, round(y)), "a ball at a foot"
    )
    row, _, _ = _cut(tmp_path, 13, spots)
    assert [h["x"] for h in row["hard_negatives"]] == [5000.0]
    assert row["hard_negatives_dropped"][0]["x"] == 2000.0
    assert (
        row["hard_negatives_dropped"][0]["dropped"]
        == "reviewed by eye: a ball at a foot"
    )


def test_at_person_is_below_the_head_or_at_the_feet():
    person = [[100.0, 100.0, 140.0, 200.0, 0.9]]  # a score after the box is ignored
    assert not nm.at_person(
        120.0, 110.0, 10.0, person, 0.25
    )  # head zone: a valid negative
    assert nm.at_person(120.0, 150.0, 10.0, person, 0.25)  # in hands, chest height
    assert nm.at_person(120.0, 198.0, 10.0, person, 0.25)  # at the feet, inside
    assert nm.at_person(147.0, 207.0, 10.0, person, 0.25)  # beside the feet, within d
    assert not nm.at_person(
        155.0, 207.0, 10.0, person, 0.25
    )  # more than d from the feet
    assert not nm.at_person(120.0, 215.0, 10.0, person, 0.25)  # more than d below
    assert not nm.at_person(300.0, 150.0, 10.0, person, 0.25)  # away from the person
    assert not nm.at_person(120.0, 150.0, 10.0, [], 0.25)  # no person boxes


def test_a_spot_at_a_person_is_never_a_negative(tmp_path):
    canvas = nm.BandCanvas.for_game(SIZE, POLYGON)
    y = (canvas.top + canvas.bottom) / 2
    spots = [
        {
            "x": x,
            "y": y,
            "category": "other",
            "source": "near",
            "expected_d": 14.0,
            "at_person": at,
        }  # fmt: skip
        for x, at in ((2000.0, True), (5000.0, False))
    ]
    row, _, _ = _cut(tmp_path, 14, spots)
    assert [h["x"] for h in row["hard_negatives"]] == [5000.0]
    assert [(h["x"], h["dropped"]) for h in row["hard_negatives_dropped"]] == [
        (2000.0, nm.AT_PERSON_DROP)
    ]


def test_spots_from_a_run_without_person_boxes_are_refused_unless_reviewed(
    tmp_path, monkeypatch
):
    """A run without person boxes cannot rule out a ball at a foot: its spots are not negatives,
    except those the eye review kept. The frame and its box stay."""
    canvas = nm.BandCanvas.for_game(SIZE, POLYGON)
    y = (canvas.top + canvas.bottom) / 2
    ball = nm.Ball("g", 15, 3000.0, y, "machine_b", "", measured_d=16.0)
    spots = [
        {
            "x": x,
            "y": y,
            "category": "off field",
            "source": "b",
            "expected_d": 14.0,
            "at_person": False,
            "people_known": False,
        }  # fmt: skip
        for x in (5000.0, 6000.0)
    ]
    monkeypatch.setitem(nm.REVIEWED_NEGATIVE, ("g", 15, 6000, round(y)), "a chair")
    row, _, _ = _cut(tmp_path, 15, spots, balls=[ball], kind="positive", origin="x")
    assert [b["x"] for b in row["boxes"]] == [3000.0]
    assert [(h["x"], h["reviewed_negative"]) for h in row["hard_negatives"]] == [
        (6000.0, "a chair")
    ]
    assert [(h["x"], h["dropped"]) for h in row["hard_negatives_dropped"]] == [
        (5000.0, nm.NO_PEOPLE_DROP)
    ]


def test_b_spots_record_whether_the_run_had_person_boxes():
    geometry = nm.game_geometry(POLYGON, SIZE)
    canvas = nm.BandCanvas.for_game(SIZE, POLYGON)
    y = (canvas.top + canvas.bottom) / 2
    y = canvas.bottom - 20  # near the camera: ball-sized
    assert (
        geometry.expected_ball_diameter_px(np.array([[5000.0, y]]))[0]
        >= nm.MIN_DIAMETER_PX
    )
    cands = [[3000.0, y, 0.9], [5000.0, y, 0.6]]
    for known in (True, False):
        out = nm.hard_spots(
            cands, cands, (3000.0, y), POLYGON, [], geometry, people_known=known
        )
        assert out and all(h["people_known"] is known for h in out)
