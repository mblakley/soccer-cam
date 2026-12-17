"""The near/mid trainer: dataset reading, box mapping under jitter, weights, pins and the loop."""

import hashlib
import json

import cv2
import numpy as np
import pytest

from training.cli import train_near_mid as tn
from training.data_prep.near_mid_dataset import JITTER_CANVAS_PX, SCHEMA
from video_grouper.inference.near_detector import NearCanvas, band_canvas
from video_grouper.inference.world_geometry import polygon_sha256

SOURCE = (256, 128)
GAME = "flash__2026.01.01_vs_Test_home"
# A 10-point field outline: rows 70-110, so for_game's band is 64-116 (15% margin).
POLYGON = [[10 + 59 * i, 110.0] for i in range(5)] + [
    [246 - 59 * i, 70.0] for i in range(5)
]
TOP = 64
SCALE = 0.5
SIZE = [128, 32]


@pytest.fixture(autouse=True)
def small_product_canvas(monkeypatch):
    """The product caps the canvas width at 3840; a 128 cap gives these small frames the
    product's real scale (0.5 for a source twice the cap) through the unmodified for_game."""
    from video_grouper.inference import near_detector

    monkeypatch.setattr(near_detector, "CANVAS", (128, 608))


def game_canvas():
    from training.data_prep.near_mid_dataset import BandCanvas

    return BandCanvas.for_game(SOURCE, POLYGON)


def sha(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def frame_with_balls(balls, value=230):
    image = np.full((SOURCE[1], SOURCE[0], 3), 20, np.uint8)
    rng = np.random.default_rng(7)
    image[..., 1] = rng.integers(10, 40, image.shape[:2])  # some texture
    for x, y in balls:
        cv2.circle(image, (int(round(x)), int(round(y))), 6, (value,) * 3, -1)
    return image


def make_dataset(tmp_path, *, rows=None, sample_weights=(1.0, 1.0, 0.25), init=b"init"):
    """Three rows: one ball, two balls (one weighted 0.5) with a hard negative, a negative."""
    root = tmp_path / "ds"
    (root / "crops").mkdir(parents=True)
    specs = rows or [
        ("positive", [(100.0, 96.0, 1.0)], []),
        ("positive", [(60.0, 100.0, 1.0), (180.0, 90.0, 0.5)], [(220.0, 110.0)]),
        ("negative", [], []),
    ]
    out = []
    for i, (kind, balls, hard) in enumerate(specs):
        from training.data_prep.near_mid_dataset import canvas_crop

        image, end = canvas_crop(
            frame_with_balls([(b[0], b[1]) for b in balls]), game_canvas()
        )
        name = f"crops/flash__2026.01.01_vs_Test_home-{i}.png"  # lossless: tests compare pixels
        cv2.imwrite(str(root / name), image)
        row = {
            "game": GAME,
            "frame": i,
            "kind": kind,
            "crop": name,
            "crop_sha256": sha((root / name).read_bytes()),
            "crop_scale": "canvas",
            "crop_native_rows": [game_canvas().top, end],
            "video_rotation": 0,
            "canvas": game_canvas().spec(),
            "boxes": [
                {
                    "x": b[0],
                    "y": b[1],
                    "side": b[3] if len(b) > 3 else 14.0,
                    "expected_d": 12.0,
                    "size_source": "human",
                    "weight": b[2],
                    "source": "label",
                }
                for b in balls
            ],
            "hard_negatives": [
                {"x": x, "y": y, "score": 0.5, "category": "static spot"}
                for x, y in hard
            ],
        }
        if sample_weights is not None:
            row["sample_weight"] = sample_weights[i]
        out.append(row)
    (root / "dataset.json").write_text(json.dumps({"schema": SCHEMA, "rows": out}))
    manifest = {
        "schema": SCHEMA,
        "games": {
            GAME: {
                "field_polygon": POLYGON,
                "polygon_sha256": polygon_sha256(np.asarray(POLYGON, dtype=np.float64)),
                "canvas": dict(game_canvas().spec(), scale=list(game_canvas().scale)),
            }
        },
        "init": {"sha256": sha(init)},
        "dataset_sha256": sha((root / "dataset.json").read_bytes()),
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def bright_centroid(image, box):
    """Centroid of the bright disc pixels near ``box`` on a canvas image."""
    gray = image.max(axis=2).astype(np.float64)
    x0, y0 = int(max(0, box[0] - 8)), int(max(0, box[1] - 8))
    win = gray[y0 : int(box[1] + 9), x0 : int(box[0] + 9)]
    level = (win.max() + np.median(gray)) / 2
    ys, xs = np.nonzero(win > level)
    weights = win[ys, xs] - level
    return (
        x0 + 0.5 + float((xs * weights).sum() / weights.sum()),
        y0 + 0.5 + float((ys * weights).sum() / weights.sum()),
    )


# ---- dataset --------------------------------------------------------------------------------


def test_reads_rows_canvas_and_weights(tmp_path):
    manifest, rows, data_sha = tn.read_dataset(make_dataset(tmp_path))
    assert len(rows) == 3 and data_sha == manifest["dataset_sha256"]
    assert [r["sample_weight"] for r in rows] == [1.0, 1.0, 0.25]
    canvas = rows[0]["band_canvas"]
    assert canvas.source_size == SOURCE and canvas.top == TOP
    assert canvas.size == tuple(SIZE) and canvas.content_size == (128, 26)
    assert canvas.band_rows == (TOP, 116) and canvas.scale == (SCALE, SCALE)
    assert (
        tn.read_dataset(make_dataset(tmp_path / "b"), max_rows=2)[1][-1]["frame"] == 1
    )


def test_refuses_a_game_held_out_after_the_build(tmp_path, monkeypatch):
    from training.data_prep import near_mid_dataset as nm

    root = make_dataset(tmp_path)
    monkeypatch.setitem(nm.HELD_OUT, ("2026.01.01", "Test"), "held out after the build")
    with pytest.raises(nm.HeldOutGameError):
        tn.read_dataset(root)


def test_missing_sample_weight_is_one(tmp_path):
    _, rows, _ = tn.read_dataset(make_dataset(tmp_path, sample_weights=None))
    assert all(r["sample_weight"] == 1.0 and not r["sample_weight_given"] for r in rows)


def test_refuses_changed_dataset_or_crop(tmp_path):
    root = make_dataset(tmp_path)
    data = json.loads((root / "dataset.json").read_text())
    data["rows"][0]["crop_sha256"] = "0" * 64
    (root / "dataset.json").write_text(json.dumps(data))
    with pytest.raises(SystemExit, match="dataset_sha256"):
        tn.read_dataset(root)
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["dataset_sha256"] = sha((root / "dataset.json").read_bytes())
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="crop_sha256"):
        tn.read_dataset(root)


def test_refuses_row_canvas_unlike_its_game(tmp_path):
    root = make_dataset(tmp_path)
    data = json.loads((root / "dataset.json").read_text())
    data["rows"][1]["canvas"]["band_rows"] = [60, 116]
    (root / "dataset.json").write_text(json.dumps(data))
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["dataset_sha256"] = sha((root / "dataset.json").read_bytes())
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="canvas differs"):
        tn.read_dataset(root)


def test_refuses_a_manifest_canvas_or_polygon_unlike_for_game(tmp_path):
    root = make_dataset(tmp_path)
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["games"][GAME]["canvas"]["band_rows"] = [60, 116]
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="for_game"):
        tn.read_dataset(root)
    manifest["games"][GAME]["canvas"]["band_rows"] = [TOP, 116]
    manifest["games"][GAME]["field_polygon"][0][1] = 111.0
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="polygon_sha256"):
        tn.read_dataset(root)


def test_trainer_canvas_is_for_games_output_bit_for_bit(tmp_path):
    """The trainer's model input for a game (no jitter) is the product's band_canvas on
    NearCanvas.for_game(source_size, polygon), byte for byte."""
    manifest, rows, _ = tn.read_dataset(make_dataset(tmp_path))
    product = NearCanvas.for_game(SOURCE, POLYGON)
    assert rows[0]["band_canvas"].product() == product
    _, spec = tn.game_canvases(manifest)
    assert NearCanvas.from_artifact({"canvas": spec["games"][GAME]}, SOURCE) == product
    frame = frame_with_balls([(100.0, 96.0)])  # row 0's frame
    want = band_canvas(frame, product)
    got = tn.example(rows[0])["image"]
    assert got.dtype == want.dtype and got.shape == want.shape
    assert np.array_equal(got, want)


# ---- box mapping ----------------------------------------------------------------------------


def test_box_stays_on_the_ball_under_jitter(tmp_path):
    """The ball moves with the box under any jitter. Measured against the zero-jitter centroid: the
    disc's drawn centre and the centroid differ by a fixed ~0.35 px, the same at every offset."""
    _, rows, _ = tn.read_dataset(make_dataset(tmp_path))
    row = rows[0]
    canvas = row["band_canvas"]
    crop = cv2.imread(str(row["path"]))
    from training.data_prep.near_mid_dataset import canvas_crop_input

    def error(dx, dy):
        image = canvas_crop_input(crop, row["crop_native_rows"][1], canvas, dx, dy)
        box = canvas.to_canvas([[100.0, 96.0]], dx, dy)[0]
        return np.array(bright_centroid(image, box)) - box[:2]

    base = error(0, 0)
    assert np.all(np.abs(base) < 0.4)
    # the ball sits at canvas (18, 16); offsets keep it whole on the canvas
    for dx, dy in ((0.5, 0.25), (3.3, 7.9), (17.6, 0.4), (31.9, 11.7)):
        # 0.15: this thresholded centroid bends under the sub-pixel resample's blur (the native path
        # reads 0.22 at (0.5, 0.25)); the exact sub-pixel check is
        # test_canvas_crop_sub_pixel_offset_moves_content_by_that_amount (0.05 px)
        assert np.all(np.abs(error(dx, dy) - base) < 0.15), (dx, dy)


def test_box_stays_on_the_ball_under_training_augmentation(tmp_path):
    _, rows, _ = tn.read_dataset(make_dataset(tmp_path))
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(80):
        ex = tn.example(rows[0], rng)
        if not len(ex["boxes"]):
            continue
        box = ex["boxes"][0]
        if not (6 <= box[0] <= SIZE[0] - 6 and 6 <= box[1] <= SIZE[1] - 6):
            continue  # the disc is cut by the canvas edge
        checked += 1
        cx, cy = bright_centroid(ex["image"], box)
        assert abs(cx - box[0]) < 0.6 and abs(cy - box[1]) < 0.6
        assert (
            0.8 * 7 - 1e-6 <= box[2] <= 1.25 * 7 + 1e-6
        )  # side 14 x scale 0.5, then 0.8-1.25
    assert checked >= 10


def test_jitter_draws_cover_sub_pixel_offsets(tmp_path, monkeypatch):
    _, rows, _ = tn.read_dataset(make_dataset(tmp_path))
    seen = []
    real = tn.canvas_crop_input

    def spy(crop, native_end, canvas, dx=0.0, dy=0.0):
        seen.append((dx, dy))
        return real(crop, native_end, canvas, dx, dy)

    monkeypatch.setattr(tn, "canvas_crop_input", spy)
    rng = np.random.default_rng(1)
    for _ in range(20):
        tn.example(rows[0], rng)
    tn.example(rows[0])
    offsets = np.array(seen[:-1])
    assert seen[-1] == (0.0, 0.0)
    assert offsets.min() >= 0 and offsets.max() < JITTER_CANVAS_PX
    assert np.any(offsets % 1 != 0)


def test_several_boxes_weights_and_hard_negative_cells(tmp_path):
    _, rows, _ = tn.read_dataset(make_dataset(tmp_path))
    ex = tn.example(rows[1])
    assert len(ex["boxes"]) == 2 and list(ex["weights"]) == [1.0, 0.5]
    labels = tn.labels_for(ex["boxes"])
    assert labels.shape == (1, 2, 5) and np.all(labels[0, :, 0] == 0)
    hard = rows[1]["band_canvas"].to_canvas([[220.0, 110.0]])
    assert set(ex["must"]) == set(tn.point_cells(hard, tuple(SIZE)))
    assert len(ex["must"]) == 3  # one cell per stride
    negative = tn.example(rows[2])
    assert len(negative["boxes"]) == 0 and tn.labels_for(negative["boxes"]).sum() == 0


def test_cells_follow_yolox_flat_order():
    size = (64, 32)
    assert tn.grid_cells(size) == 8 * 4 + 4 * 2 + 2 * 1
    # (20, 12): stride 8 cell (2, 1) -> 1*8+2; stride 16 (1, 0) -> 32+1; stride 32 (0, 0) -> 40
    assert list(tn.point_cells([[20, 12]], size)) == [10, 33, 40]
    # a box over cell centres (4,4) and (12,4) at stride 8 only
    assert list(tn.box_cells([[8, 4, 10, 2]], size)) == [0, 1]


def test_lost_box_cells_are_ignored(tmp_path):
    root = make_dataset(tmp_path, rows=[("positive", [(100.0, 62.0, 1.0, 24.0)], [])])
    _, rows, _ = tn.read_dataset(root)
    ex = tn.example(rows[0])  # centre one canvas px above the canvas
    assert len(ex["boxes"]) == 0 and len(ex["ignore"]) > 0


# ---- sampling and pins ----------------------------------------------------------------------


def test_epoch_order_permutes_equal_weights_and_samples_by_weight():
    rng = np.random.default_rng(0)
    assert sorted(tn.epoch_order(rng, [1.0] * 5)) == list(range(5))
    counts = np.bincount(
        np.concatenate([tn.epoch_order(rng, [1.0, 1.0, 0.25]) for _ in range(4000)]),
        minlength=3,
    )
    share = counts / counts.sum()
    assert np.allclose(share, [1 / 2.25, 1 / 2.25, 0.25 / 2.25], atol=0.01)


def test_init_sha_refusal(tmp_path):
    root = make_dataset(tmp_path, init=b"the pinned weights")
    manifest = json.loads((root / "manifest.json").read_text())
    good, bad = tmp_path / "good.pth", tmp_path / "bad.pth"
    good.write_bytes(b"the pinned weights")
    bad.write_bytes(b"other weights")
    assert tn.check_init(good, manifest) == b"the pinned weights"
    with pytest.raises(SystemExit, match="differs"):
        tn.check_init(bad, manifest)
    with pytest.raises(SystemExit, match="no init"):
        tn.check_init(good, {})


def test_refuses_c_drive():
    with pytest.raises(SystemExit, match="C:"):
        tn.refuse_c_drive("C:\\runs\\near")
    with pytest.raises(SystemExit, match="C:"):
        tn.refuse_c_drive("c:/runs/near")


def test_peak_rss_is_reported():
    assert tn.peak_rss_bytes() > 1024**2


# ---- loss (torch) ---------------------------------------------------------------------------


def recipe_loss(torch, cells, logits, target):
    """check.py's HardBackgroundBCE, verbatim."""
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, target, reduction="none"
    )
    if logits.shape != (cells, 1):
        return loss
    flat = loss.flatten()
    positives = target.flatten() > 0
    background = flat[~positives]
    return (
        flat[positives].sum()
        + background.topk(min(32, background.numel())).values.sum()
    )


def test_unweighted_loss_is_the_recipe():
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(100, 1, generator=gen)
    target = torch.zeros(100, 1)
    target[[3, 7]] = 1
    bce = tn.hard_background_bce(100)
    assert torch.allclose(bce(logits, target), recipe_loss(torch, 100, logits, target))
    cls = torch.randn(2, 1, generator=gen)
    assert torch.equal(
        bce(cls, torch.ones(2, 1)), recipe_loss(torch, 100, cls, torch.ones(2, 1))
    )


def test_box_weight_reaches_foreground_terms():
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(1)
    logits = torch.randn(100, 1, generator=gen)
    target = torch.zeros(100, 1)
    target[[3, 7]] = 1
    bce = tn.hard_background_bce(100)
    bce.prepare(100, np.array([1.0, 0.5]))
    fg = torch.zeros(100, dtype=torch.bool)
    fg[[3, 7]] = True
    bce.note_assignment(
        fg, torch.tensor([1, 0])
    )  # cell 3 -> box 1 (0.5), cell 7 -> box 0
    per = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, target, reduction="none"
    ).flatten()
    background = per[~fg].topk(32).values.sum()
    expected = 0.5 * per[3] + 1.0 * per[7] + background
    assert torch.allclose(bce(logits, target), expected)
    cls = bce(torch.zeros(2, 1), torch.ones(2, 1))
    assert torch.allclose(cls.flatten(), torch.tensor([0.5, 1.0]) * np.log(2))


def test_hard_negative_and_ignored_cells_in_background():
    torch = pytest.importorskip("torch")
    logits = torch.linspace(-5, 5, 100)[:, None]  # cell 99 strongest, cell 0 weakest
    target = torch.zeros(100, 1)
    per = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, target, reduction="none"
    ).flatten()
    bce = tn.hard_background_bce(100)
    bce.prepare(100, must=[0], ignore=[99])
    expected = per[67:99].sum() + per[0]
    assert torch.allclose(bce(logits, target), expected)


def test_install_loss_weights_iou_and_refuses_cpu_assignment():
    torch = pytest.importorskip("torch")

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bcewithlog_loss = torch.nn.BCEWithLogitsLoss(reduction="none")
            self.iou_loss = torch.nn.L1Loss(reduction="none")

        def get_assignments(self, *args, mode="gpu"):
            fg = torch.zeros(10, dtype=torch.bool)
            fg[[2, 5]] = True
            return None, fg, None, torch.tensor([0, 1]), 2

    head = Head()
    bce = tn.install_loss(head, 10)
    assert head.bcewithlog_loss is bce
    bce.prepare(10, np.array([1.0, 0.25]))
    head.get_assignments(0, 2, 10)
    rows = head.iou_loss(torch.ones(2), torch.zeros(2))
    assert torch.allclose(rows, torch.tensor([1.0, 0.25]))
    with pytest.raises(SystemExit, match="CPU"):
        head.get_assignments(0, 2, 10, "cpu")


def test_train_loop_writes_epochs_and_uses_sample_weights(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    _, rows, _ = tn.read_dataset(make_dataset(tmp_path))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 1, 3)
            self.calls = []

        def forward(self, x, labels):
            self.calls.append((tuple(x.shape), labels.clone()))
            s = self.conv(x / 255).mean()
            z = s * 0
            return {
                "total_loss": s**2,
                "iou_loss": s**2,
                "cls_loss": z,
                "conf_loss": s.abs(),
                "l1_loss": 0.0,
            }

    weights_seen = []
    real = tn.epoch_order

    def spy(rng, weights):
        weights_seen.append(list(weights))
        return real(rng, weights)

    monkeypatch.setattr(tn, "epoch_order", spy)
    model = Model()
    bce = tn.hard_background_bce(tn.grid_cells(tuple(SIZE)))
    out = tmp_path / "out"
    out.mkdir()
    history = tn.train(model, bce, rows, out, "cpu", 2, log=lambda m: None)
    assert weights_seen == [[1.0, 1.0, 0.25]] * 2
    assert len(history) == 2 and history[-1]["steps"] == 2  # ceil(3 / 4) per epoch
    assert len(model.calls) == 6 and model.calls[0][0] == (1, 3, 32, 128)
    saved = torch.load(out / "epoch-02.pth", weights_only=False)
    assert saved["epoch"] == 2 and "conv.weight" in saved["model"]
    assert json.loads((out / "history.json").read_text())[0]["seconds"] >= 0


def _with_ignore(root, row, regions):
    data = json.loads((root / "dataset.json").read_text())
    data["rows"][row]["ignore"] = regions
    (root / "dataset.json").write_text(json.dumps(data))
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["dataset_sha256"] = sha((root / "dataset.json").read_bytes())
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_ignore_regions_get_no_loss_cells_and_move_with_the_image(tmp_path):
    root = _with_ignore(
        make_dataset(tmp_path), 2, [{"x": 150.0, "y": 100.0, "side": 40.0}]
    )
    _, rows, _ = tn.read_dataset(root)
    canvas = rows[2]["band_canvas"]
    ex = tn.example(rows[2])
    centre = tn.point_cells(canvas.to_canvas([[150.0, 100.0]]), canvas.size)
    assert len(centre) and set(centre) <= set(ex["ignore"])
    assert not len(ex["boxes"])
    rng = np.random.default_rng(1)
    # jitter of up to 32 px can carry the region off this 128x32 canvas; most draws keep it
    kept = sum(bool(len(tn.example(rows[2], rng)["ignore"])) for _ in range(40))
    assert kept >= 20
