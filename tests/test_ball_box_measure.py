"""Ball size measured around a label in a native-resolution tile, and the arms' tile sets."""

import json
import sys

import cv2
import numpy as np
import pytest

from training.cli import ball_box_measure as bbm


def _tile(diameter, cx=280.3, cy=275.6, seed=0, colour=(235, 235, 235), extra=None):
    rng = np.random.default_rng(seed)
    img = np.empty((560, 560, 3), np.uint8)
    img[:] = (60, 120, 70)  # grass
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    s = 8  # draw at 8x for a sub-pixel disc, then area-downsample
    big = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    if extra is not None:  # background objects first; the ball is drawn over them
        extra(big, s)
    if diameter > 0:
        cv2.circle(big, (int(cx * s), int(cy * s)), int(diameter / 2 * s), colour, -1)
    img = cv2.resize(big, (560, 560), interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (0, 0), 0.6)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


@pytest.mark.parametrize("d", [5.0, 8.0, 12.0, 20.0, 32.0])
def test_measures_a_disc_within_20_percent(d):
    side = max(
        8.0, 1.2 * d * 0.7
    )  # a synthetic box smaller than the ball, as B's often are
    r = bbm.measure_ball(_tile(d), 280.3, 275.6, side)
    assert r["d"] is not None, r
    assert abs(r["d"] - d) / d < 0.2, r
    assert r["polarity"] == "light"  # a white ball on grass


def test_sharpening_halo_is_not_counted_as_ball():
    def halo(
        big, s
    ):  # a dark ring 1.5 px wide round a 10 px white ball, as the camera draws
        cv2.circle(
            big, (int(280.3 * s), int(275.6 * s)), int(6.5 * s), (25, 45, 30), -1
        )

    r = bbm.measure_ball(_tile(10.0, extra=halo), 280.3, 275.6, 8.0)
    assert r["d"] is not None and abs(r["d"] - 10.0) / 10.0 < 0.15, r


def test_ball_with_dark_patches_is_measured_whole():
    img = _tile(16.0)
    for dx, dy in ((0, 0), (4, -3), (-4, 3)):
        cv2.circle(img, (280 + dx, 276 + dy), 2, (20, 20, 20), -1)
    r = bbm.measure_ball(img, 280.3, 275.6, 14.0)
    assert r["d"] is not None and abs(r["d"] - 16.0) / 16.0 < 0.2, r


def test_dark_ball_against_sky_is_measured():
    def sky(big, s):
        big[: 300 * s] = (225, 205, 190)

    img = _tile(11.0, cx=280, cy=200, colour=(40, 40, 40), extra=sky)
    r = bbm.measure_ball(img, 280, 200, 8.0)
    assert r["d"] is not None and abs(r["d"] - 11.0) / 11.0 < 0.25, r


def test_no_ball_is_unmeasured():
    r = bbm.measure_ball(_tile(0.0), 280, 275, 10.0)
    assert r["d"] is None


def test_ball_merged_with_a_large_blob_is_unmeasured():
    def player(big, s):
        # a light-shirted player whose edge the ball overlaps
        cv2.rectangle(big, (283 * s, 220 * s), (340 * s, 340 * s), (225, 225, 225), -1)

    r = bbm.measure_ball(_tile(10.0, extra=player), 280.3, 275.6, 12.0)
    assert r["d"] is None and r["reason"] in {
        "touches_window",
        "spread",
        "bounds_ratio",
        "few_estimates",
    }, r


def test_place_of_field_outline():
    poly = np.array([[0, 400], [1000, 300], [1000, 1000], [0, 1000]], np.float32)
    assert bbm.place_of(poly, 500, 600) == "inside"
    assert bbm.place_of(poly, 500, 200) == "above"
    assert bbm.place_of(poly, 1500, 600) == "outside_other"


def test_large_clean_ball_far_above_synthetic_is_kept():
    r = bbm.measure_ball(_tile(36.0), 280.3, 275.6, 12.0)
    assert r["d"] is not None and abs(r["d"] - 36.0) / 36.0 < 0.15, r


def test_large_irregular_dark_object_is_not_taken_for_the_ball():
    def boot(big, s):  # an L of dark pixels round the label, ~40 px across
        cv2.rectangle(big, (262 * s, 258 * s), (300 * s, 266 * s), (15, 15, 15), -1)
        cv2.rectangle(big, (262 * s, 258 * s), (270 * s, 296 * s), (15, 15, 15), -1)

    r = bbm.measure_ball(_tile(0.0, extra=boot), 266.0, 262.0, 12.0)
    assert r["d"] is None, r


def _tiles_dir(tmp_path, games, polygons):
    """A tiny tiles_link (one positive tile per entry) with a registry and each game's game.json."""
    root = tmp_path / "tiles"
    (root / "train").mkdir(parents=True)
    (root / "valid").mkdir()
    imgs, anns = [], []
    for i, (game, d, side) in enumerate(games):
        name = f"{game}_{100 + i}_0_0.jpg"
        cv2.imwrite(
            str(root / "train" / name), _tile(d, seed=i), [cv2.IMWRITE_JPEG_QUALITY, 95]
        )
        imgs.append({"id": i, "file_name": name, "width": 560, "height": 560})
        anns.append(
            {
                "id": i,
                "image_id": i,
                "category_id": 0,
                "bbox": [280.3 - side / 2, 275.6 - side / 2, side, side],
                "area": side * side,
                "iscrowd": 0,
            }
        )
    cats = [{"id": 0, "name": "ball", "supercategory": "none"}]
    (root / "train" / "_annotations.coco.json").write_text(
        json.dumps({"images": imgs, "annotations": anns, "categories": cats})
    )
    (root / "valid" / "_annotations.coco.json").write_text(
        json.dumps({"images": [], "annotations": [], "categories": cats})
    )
    reg = []
    for game, poly in polygons.items():
        gdir = tmp_path / "videos" / game
        gdir.mkdir(parents=True)
        (gdir / "game.json").write_text(json.dumps({"field_polygon": poly}))
        reg.append({"game_id": game, "path": str(gdir)})
    (tmp_path / "registry.json").write_text(json.dumps(reg))
    return root, tmp_path / "registry.json"


def test_arms_drop_excluded_games_and_resize_only_the_resized_arm(
    tmp_path, monkeypatch
):
    a, b = "heat__2026.05.01_vs_A_away", "heat__2026.05.02_vs_B_away"
    excl = "heat__2026.06.01_vs_Pittsford_Mustangs_away"
    whole = [[0, 0], [1000, 0], [1000, 1000], [0, 1000]]
    below = [
        [0, 400],
        [1000, 400],
        [1000, 1000],
        [0, 1000],
    ]  # the labels sit above its far edge
    games = (
        [(a, 9.0, 8.0)] * 21
        + [(a, 12.0, 9.6)] * 35
        + [(a, 16.0, 14.4)] * 21
        + [(a, 24.0, 19.2)] * 21
    )
    games += [
        (a, 0.0, 9.6)
    ] * 2  # unmeasured, inside: the inside x 6.7-10 cell has 35 measured
    games += [(b, 0.0, 14.4)]  # unmeasured, above: no cell, the 10-14 band's median
    # an excluded game with more labels than the kept cell, all far larger than synthetic: had it
    # reached the fallback statistics, the inside x 6.7-10 median would move from 1.5 to 2.5
    games += [(excl, 20.0, 9.6)] * 40
    tiles, reg = _tiles_dir(tmp_path, games, {a: whole, b: below, excl: whole})
    meas = tmp_path / "m.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "x",
            "measure",
            "--tiles",
            str(tiles),
            "--registry",
            str(reg),
            "--out",
            str(meas),
        ],
    )
    bbm.main()
    recs = json.loads(meas.read_bytes())["records"]
    assert {r["place"] for r in recs if r["game"] == a} == {"inside"}
    assert {r["place"] for r in recs if r["game"] == b} == {"above"}
    out = tmp_path / "arms"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "x",
            "arms",
            "--tiles",
            str(tiles),
            "--measure",
            str(meas),
            "--out",
            str(out),
            "--valid-n",
            "5",
        ],
    )
    bbm.main()
    rep = json.loads((out / "arms.json").read_bytes())
    assert rep["dropped_tiles_by_game"] == {excl: 40}
    assert rep["arms"]["control"]["box_source"] == {"original": 101}
    assert rep["arms"]["resized"]["box_source"] == {
        "measured": 98,
        "fallback_cell": 2,
        "fallback_band": 1,
    }
    assert set(rep["cell_ratio"]) == {"inside|6.7-10"}
    assert (
        abs(rep["cell_ratio"]["inside|6.7-10"] - 1.5) < 0.05
    )  # 12 px drawn, 8 synthetic
    ctl = json.loads(
        (out / "control" / "train" / "_annotations.coco.json").read_bytes()
    )
    rsz = json.loads(
        (out / "resized" / "train" / "_annotations.coco.json").read_bytes()
    )
    assert len(ctl["images"]) == len(rsz["images"]) == 101
    assert [x["image_id"] for x in ctl["annotations"]] == [
        x["image_id"] for x in rsz["annotations"]
    ]
    src = {
        x["image_id"]: x["bbox"][2]
        for x in json.loads((tiles / "train" / "_annotations.coco.json").read_bytes())[
            "annotations"
        ]
    }
    assert all(x["bbox"][2] == round(src[x["image_id"]], 1) for x in ctl["annotations"])
    by_id = {x["image_id"]: x["bbox"][2] for x in rsz["annotations"]}
    # measured boxes follow the drawn ball: about 1.2 x its diameter
    for i, (_, d, _) in enumerate(games[:98]):
        assert abs(by_id[i] - max(8.0, 1.2 * d)) / (1.2 * d) < 0.25
    # fallbacks: synthetic diameter x the cell's (else the band's) median ratio
    cell = rep["cell_ratio"]["inside|6.7-10"]
    assert abs(by_id[98] - round(1.2 * 8.0 * cell, 1)) < 0.06
    assert abs(by_id[100] - round(1.2 * 12.0 * rep["band_ratio"]["10-14"], 1)) < 0.06
    # the box stays centred on the label
    a0 = rsz["annotations"][0]["bbox"]
    assert abs(a0[0] + a0[2] / 2 - 280.3) < 0.1 and abs(a0[1] + a0[3] / 2 - 275.6) < 0.1
    v1 = json.loads((out / "control" / "valid" / "_annotations.coco.json").read_bytes())
    v2 = json.loads((out / "resized" / "valid" / "_annotations.coco.json").read_bytes())
    assert [i["file_name"] for i in v1["images"]] == [
        i["file_name"] for i in v2["images"]
    ]
    assert len(v1["images"]) == 5
