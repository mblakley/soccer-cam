"""Train the near/mid ball detector (YOLOX-Tiny, one class) on a ``near_mid_dataset/2`` dataset.

A port of round 5's near-band trainer to the dataset ``training/data_prep/near_mid_dataset.py``
writes. The recipe is copied, not re-tuned. Its sources (sha256 of the files read for this port):

- ``near-scale-check-r3/check.py`` sha256
  ``f96ba814f6962560fa7738700949923048640b011261f5c3c7045ee304112846``
  (JARED-LAPTOP ``C:/sc-worker/detector-framer-loop-20261208/near-scale-check-r3/check.py``):
  the model build, ``HardBackgroundBCE`` (every assigned foreground cell plus the 32 strongest
  background cells), ``augment``/``sample``/``batch``, ``train_stage`` (SGD nesterov, momentum 0.9,
  weight decay 5e-4 off biases and batch norm, batch norm frozen, peak lr 0.001 with a squared
  warmup of 80 steps and a cosine to a quarter, batch 1 with gradient accumulation 4, clip 5.0,
  objective ``iou + cls + 0.25 conf + l1``, draws seeded 43, model seeded 0), augmentation (flip,
  colour jitter, scale 0.8-1.25 and shift 0.1 about the canvas centre, grey 114 border).
- ``near-scale-check-r3/near_policy.py`` sha256
  ``79148b044e51689e1370e2a4be9740c30dfd71a2c74b141754009555730e32b4``: ``ARMS`` / ``to_canvas``
  (arm ``band``: native rows 832-2048 at half scale on 3840x608).
- ``near-band-r5/r5.py`` sha256
  ``45835b1f07b3f95e0001b57f58887db6442aed93b6c5ad66162184c4b69ba2b3``: how round 5 called it
  (arm ``band``, 24 epochs, warmup 80 steps, lr 0.001).
- The recipe imported ``build_yolox`` (``training/cli/clean_label_proposals.py`` at c2d36abc: the
  official ``yolox`` package's YOLOX-Tiny with one class, every init tensor of matching shape
  loaded) and ``_forbid_cpu_assignment`` (``training/cli/detr_arms.py`` at 2c4f596d). Neither is
  on this branch; both are reproduced here. Init weights: YOLOX-Tiny base, sha256
  ``9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0`` in round 5.

Changes from the recipe:

1. **Input.** Rows of ``near_mid_dataset/2`` (a crop stored at canvas scale, ``canvas_crop``: the
   product's ``band_canvas`` content plus rows below the band for jitter) on the product's own
   canvas for the game, ``NearCanvas.for_game(source_size, field_polygon)`` (recomputed here from
   the manifest's polygon, never reimplemented), instead of fixed 3840x608 band JPEGs. The model
   input is ``canvas_crop_input(crop, native_end, canvas, dx, dy)``, which at ``dx = dy = 0`` is the
   product's ``band_canvas`` of the frame the builder decoded, bit for bit before JPEG; boxes go native -> canvas with
   ``BandCanvas.to_canvas(xy, dx, dy)`` and sides x ``(sx, sy)`` (the recipe's
   ``to_canvas("band")``). Canvas size varies by game (batch 1, as the recipe).
2. **Origin jitter (new).** Training draws ``dx, dy`` uniform in ``[0, JITTER_CANVAS_PX)`` canvas px
   (real-valued, so sub-pixel offsets occur) per sample; evaluation uses ``0, 0``.
3. **Augmentation on a padded canvas.** The flip is applied to the stored crop before the canvas
   is cut (the recipe flipped its unpadded canvas), so the grey padding stays right and bottom as
   at inference. Colour jitter touches the content region only (padding stays 114). Scale and
   shift are the recipe's, on the whole canvas. Draw order differs, so streams do not match.
4. **Several boxes per image** (the recipe had one). Every box whose centre stays on the canvas
   with sides of at least 2 px (the recipe's visibility rule) is a target; YOLOX's SimOTA assigns
   each foreground cell to one box. A box whose centre leaves the canvas is not a target, and the
   grid cells whose centres lie inside it are left out of the background term, so a known ball is
   never taught as background (new).
5. **Per-box ``weight``** multiplies that box's foreground terms (IoU, objectness and class) on
   each cell assigned to it. Background terms and the division by the number of foreground cells
   are unchanged; all weights 1 gives the recipe's loss.
6. **Per-row ``sample_weight``** drives a weighted sampler: each epoch draws as many rows as the
   dataset holds, with replacement, in proportion to ``sample_weight``, so steps per epoch and the
   schedule are the recipe's. When every row weighs the same (or the field is absent) the epoch is
   the recipe's permutation.
7. **Hard negatives.** The grid cell containing each hard-negative point, at each stride, is always
   in the background term, besides the 32 strongest background cells.
8. **Positives.** The recipe trained a row as positive when the router's geometry put it in the
   near band; here the builder decided which balls are boxed, and every box is a target.
9. **Not ported:** the overfit pre-stage, per-epoch probe and transfer-game scoring
   (``near_policy`` routing), the r3-order epoch selection, the 75-minute stage cap and the exact
   GPU-name check. Every epoch's weights are saved so scoring and selection run elsewhere.
10. **Device.** ``--device cpu|cuda`` (the recipe was CUDA only). The guard against YOLOX falling
    back to CPU target assignment is kept.
11. **Pins.** The init file must match the dataset manifest's ``init.sha256`` (the recipe pinned a
    constant). ``dataset.json`` must match the manifest's ``dataset_sha256``; every crop its
    ``crop_sha256`` (the recipe pinned its dataset and each JPEG).
12. **Output.** ``epoch-NN.pth`` per epoch (``{"model": state_dict, ...}``, the form
    ``export_near_detector`` reads), ``history.json``, ``run.json`` and ``canvas_spec.json``
    (provenance only: per game, the ``for_game`` result and its polygon's sha256; the product
    builds the same canvas from the game record).
13. **Ignore regions (new).** A row's ``ignore`` squares (known balls that are not targets, grown
    generously by the builder) move with the image; the grid cells whose centres lie inside them
    get neither a positive nor a background loss.

    python -m training.cli.train_near_mid --dataset <dir> --init yolox_tiny.pth --out <dir> \\
        [--epochs 24] [--device cpu|cuda] [--max-rows N]
"""

import argparse
import functools
import hashlib
import json
import math
import sys
import time
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np

from training.data_prep.near_mid_dataset import (
    JITTER_CANVAS_PX,
    SCHEMA,
    BandCanvas,
    assert_no_held_out,
    canvas_crop_input,
    held_out_reason,
)
from video_grouper.inference.near_detector import NearCanvas
from video_grouper.inference.world_geometry import polygon_sha256

# The loss hooks read YOLOX 0.3.0's assignment internals; another version could weight the class
# term wrongly without an error.
YOLOX_VERSION = "0.3.0"
RECIPE_INIT_SHA256 = "9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0"
EPOCHS = 24
LR = 0.001
WARM_STEPS = 80
ACCUMULATE = 4
CLIP_NORM = 5.0
WEIGHT_DECAY = 0.0005
SCALE = (0.8, 1.25)
SHIFT = (0.10, 0.10)
TOP_BACKGROUND = 32
DRAW_SEED = 43
MODEL_SEED = 0
STRIDES = (8, 16, 32)
GREY = 114
CANVAS_SCHEMA = "near_mid_canvas/1"


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def emit(path: Path, value) -> None:
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def refuse_c_drive(out) -> None:
    drives = {
        PureWindowsPath(str(out)).drive.upper(),
        Path(out).resolve().drive.upper(),
    }
    if "C:" in drives:
        raise SystemExit(f"--out {out}: never write training output to C:")


# ---- dataset --------------------------------------------------------------------------------


def _positive_finite(value, what: str) -> float:
    v = float(value)
    if not (math.isfinite(v) and v > 0):
        raise SystemExit(f"{what} must be finite and positive, got {value!r}")
    return v


def read_dataset(root: Path, max_rows: int | None = None):
    """``(manifest, rows, dataset sha256)``. Each row gains ``path`` (its crop), ``band_canvas``
    (a ``BandCanvas``) and a numeric ``sample_weight`` (1.0 when the dataset has none). Refuses a
    dataset whose pins, cameras or rows do not check."""
    from PIL import Image  # noqa: PLC0415

    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_bytes())
    if manifest.get("schema") != SCHEMA:
        raise SystemExit(f"{root}: manifest schema is not {SCHEMA}")
    data_sha = sha256_file(root / "dataset.json")
    if manifest.get("dataset_sha256") != data_sha:
        raise SystemExit(
            f"{root}: dataset.json differs from the manifest's dataset_sha256"
        )
    dataset = json.loads((root / "dataset.json").read_bytes())
    if dataset.get("schema") != SCHEMA:
        raise SystemExit(f"{root}: dataset schema is not {SCHEMA}")
    rows = dataset["rows"][:max_rows] if max_rows else dataset["rows"]
    if not rows:
        raise SystemExit(f"{root}: no rows")
    # The held-out list can grow after a dataset is built: check again here, not only in the builder.
    assert_no_held_out(r["game"] for r in rows)
    if any(held_out_reason(Path(r["crop"]).name.split("-")[0]) for r in rows):
        raise SystemExit(f"{root}: a crop file is named for a held-out game")
    canvases, _ = game_canvases(
        manifest
    )  # a bad canvas fails before every crop is hashed
    weighted = {"sample_weight" in r for r in rows}
    if len(weighted) != 1:
        raise SystemExit(f"{root}: sample_weight is on some rows and not others")
    out = []
    for r in rows:
        where = f"{r.get('game')} frame {r.get('frame')}"
        if r.get("kind") not in ("positive", "negative"):
            raise SystemExit(f"{where}: unknown kind {r.get('kind')!r}")
        path = root / r["crop"]
        if sha256_file(path) != r["crop_sha256"]:
            raise SystemExit(f"{where}: crop differs from its crop_sha256")
        canvas = canvases.get(r["game"])
        if canvas is None:
            raise SystemExit(f"{where}: the manifest has no canvas for its game")
        if r["canvas"] != canvas.spec():
            raise SystemExit(
                f"{where}: row canvas differs from its game's for_game canvas"
            )
        with Image.open(path) as im:
            width, height = im.size
        top, end = (int(v) for v in r["crop_native_rows"])
        cw, ch = canvas.content_size
        below = (
            round((end - canvas.bottom) * canvas.scale[1]) if end > canvas.bottom else 0
        )
        if (
            r.get("crop_scale") != "canvas"
            or top != canvas.top
            or (width, height) != (cw, ch + below)
        ):
            raise SystemExit(f"{where}: crop is not this game's canvas crop")
        if cw != canvas.source_size[0] * canvas.scale[0]:
            # the flip mirrors the crop's content: it needs the whole width at one scale
            raise SystemExit(f"{where}: canvas content is not the full frame width")
        key = "{}x{}".format(*canvas.source_size)
        for b in r["boxes"]:
            _positive_finite(b["weight"], f"{where}: box weight")
            _positive_finite(b["side"], f"{where}: box side")
        out.append(
            dict(
                r,
                path=path,
                band_canvas=canvas,
                camera=key,
                sample_weight_given="sample_weight" in r,
                sample_weight=_positive_finite(
                    r.get("sample_weight", 1.0), f"{where}: sample_weight"
                ),
            )
        )
    return manifest, out, data_sha


def check_init(path: Path, manifest: dict) -> bytes:
    """The init checkpoint's bytes, refused unless they hash to the manifest's ``init.sha256``."""
    expected = str((manifest.get("init") or {}).get("sha256") or "").lower()
    if len(expected) != 64:
        raise SystemExit("the dataset manifest pins no init.sha256")
    blob = Path(path).read_bytes()
    if sha256_bytes(blob) != expected:
        raise SystemExit(
            f"--init {path}: sha256 {sha256_bytes(blob)} differs from the manifest's {expected}"
        )
    return blob


def game_canvases(manifest: dict) -> tuple[dict, dict]:
    """``({game: BandCanvas}, provenance)``. Each game's canvas is the product's own
    ``NearCanvas.for_game(source_size, field_polygon)``, recomputed here from the polygon the
    manifest records (its sha256 checked) and refused unless it equals the canvas the builder wrote.
    The provenance (written as ``canvas_spec.json``) records the ``for_game`` inputs and result per
    game; the product builds the same canvas from the game record at inference."""
    canvases, games = {}, {}
    for gid, g in sorted((manifest.get("games") or {}).items()):
        spec = g.get("canvas")
        if not spec:
            continue
        polygon = np.asarray(g["field_polygon"], dtype=np.float64)
        if polygon_sha256(polygon) != g["polygon_sha256"]:
            raise SystemExit(f"{gid}: field polygon differs from its polygon_sha256")
        source = tuple(int(v) for v in spec["source_size"])
        canvas = BandCanvas.for_game(source, polygon)
        if canvas.product() != NearCanvas.for_game(source, polygon):
            raise SystemExit(f"{gid}: training canvas differs from the product's")
        if canvas.spec() != {k: spec[k] for k in canvas.spec()}:
            raise SystemExit(
                f"{gid}: the manifest's canvas is not NearCanvas.for_game's"
            )
        canvases[gid] = canvas
        games[gid] = dict(
            canvas.spec(),
            built_by="video_grouper.inference.near_detector.NearCanvas.for_game",
            polygon_sha256=g["polygon_sha256"],
        )
    if not canvases:
        raise SystemExit("the dataset manifest lists no game canvases")
    return canvases, {"schema": CANVAS_SCHEMA, "provenance_only": True, "games": games}


# ---- examples -------------------------------------------------------------------------------


def grid_cells(size) -> int:
    """Number of YOLOX grid cells (strides 8, 16, 32) for a canvas (the recipe's ``anchors``)."""
    return sum((size[0] // s) * (size[1] // s) for s in STRIDES)


def point_cells(points, size) -> np.ndarray:
    """Flat YOLOX cell indices (levels in stride order, row-major) holding each canvas point."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    found, offset = [], 0
    for s in STRIDES:
        gw, gh = size[0] // s, size[1] // s
        gx, gy = np.floor(pts[:, 0] / s), np.floor(pts[:, 1] / s)
        ok = (gx >= 0) & (gx < gw) & (gy >= 0) & (gy < gh)
        found.append(offset + (gy[ok] * gw + gx[ok]).astype(np.int64))
        offset += gw * gh
    return np.unique(np.concatenate(found)) if found else np.zeros(0, np.int64)


def box_cells(boxes, size) -> np.ndarray:
    """Flat cell indices whose centres lie inside any ``(cx, cy, w, h)`` box."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    found, offset = [], 0
    for s in STRIDES:
        gw, gh = size[0] // s, size[1] // s
        cx = (np.arange(gw) + 0.5) * s
        cy = (np.arange(gh) + 0.5) * s
        for x, y, w, h in boxes:
            xs = np.flatnonzero(np.abs(cx - x) <= w / 2)
            ys = np.flatnonzero(np.abs(cy - y) <= h / 2)
            found.append(offset + (ys[:, None] * gw + xs[None, :]).ravel())
        offset += gw * gh
    return np.unique(np.concatenate(found)) if found else np.zeros(0, np.int64)


def _affine(points, matrix):
    """The recipe's convention: pixel-index affine, centres on the continuous half-pixel grid."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return (p - 0.5) @ matrix[:, :2].T + matrix[:, 2] + 0.5


def augment(im, boxes, points, rng, content):
    """The recipe's colour jitter, then scale and shift about the canvas centre. Colour touches the
    ``content`` region only. Returns the image, the moved boxes and the moved points."""
    height, width = im.shape[:2]
    shape = np.array([width, height], dtype=np.float64)
    boxes = np.array(boxes, dtype=np.float64).reshape(-1, 4)
    scale = float(np.exp(rng.uniform(*np.log(SCALE))))
    shift = rng.uniform(-1, 1, 2) * SHIFT * shape
    contrast, saturation = rng.uniform(0.8, 1.2, 2)
    brightness = float(rng.uniform(-16, 16))
    im = im.copy()
    cw, ch = content
    region = np.ascontiguousarray(im[:ch, :cw])
    # Saturation about the pixel's grey, contrast about the image mean, then brightness, in one saturating pass.
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    im[:ch, :cw] = cv2.addWeighted(
        region,
        contrast * saturation,
        cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
        contrast * (1 - saturation),
        (1 - contrast) * cv2.mean(gray)[0] + brightness,
    )
    matrix = np.array(
        [
            [scale, 0, (1 - scale) * (width - 1) / 2 + shift[0]],
            [0, scale, (1 - scale) * (height - 1) / 2 + shift[1]],
        ]
    )
    im = cv2.warpAffine(
        im,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(GREY, GREY, GREY),
    )
    boxes[:, :2] = _affine(boxes[:, :2], matrix)
    boxes[:, 2:] *= scale
    return im, boxes, _affine(points, matrix)


def example(row, rng=None) -> dict:
    """One model input and its targets. Only training passes a generator (flip, origin jitter,
    colour, scale, shift); evaluation is the inference canvas (``dx = dy = 0``).

    Returns ``image`` (HxWx3 uint8 BGR), ``boxes`` (n x 4 canvas cx, cy, w, h, the targets),
    ``weights`` (n), ``ignore`` (cell indices inside the row's ignore regions and inside boxes whose
    centre left the canvas: no positive and no background loss there), ``must`` (cell indices
    holding a hard negative) and ``cells`` (grid cells of this canvas)."""
    canvas: BandCanvas = row["band_canvas"]
    crop = cv2.imread(str(row["path"]), cv2.IMREAD_COLOR)
    width, height = canvas.source_size
    if crop is None or crop.shape[1] != canvas.content_size[0]:
        raise ValueError(f"{row['path']}: unreadable or wrong-sized crop")
    # Targets first, then ignore regions; both move with every flip, jitter and augmentation.
    regions = list(row["boxes"]) + list(row.get("ignore") or [])
    n = len(row["boxes"])
    native = np.array([[b["x"], b["y"]] for b in regions], np.float64).reshape(-1, 2)
    sides = np.array([b["side"] for b in regions], np.float64).reshape(-1, 1) * [
        canvas.scale
    ]
    weights = np.array([b["weight"] for b in row["boxes"]], np.float64)
    hard = np.array(
        [[h["x"], h["y"]] for h in row.get("hard_negatives") or []], np.float64
    ).reshape(-1, 2)
    dx = dy = 0.0
    if rng is not None:
        if rng.random() < 0.5:
            crop = np.ascontiguousarray(crop[:, ::-1])
            native[:, 0] = width - native[:, 0]
            hard[:, 0] = width - hard[:, 0]
        dx, dy = (float(v) for v in rng.uniform(0, JITTER_CANVAS_PX, 2))
    image = canvas_crop_input(crop, row["crop_native_rows"][1], canvas, dx, dy)
    boxes = np.c_[canvas.to_canvas(native, dx, dy), sides.reshape(-1, 2)]
    points = canvas.to_canvas(hard, dx, dy)
    if rng is not None:
        image, boxes, points = augment(image, boxes, points, rng, canvas.content_size)
    boxes, ignored = boxes[:n], boxes[n:]
    w, h = canvas.size
    visible = (
        (boxes[:, 0] >= 0)
        & (boxes[:, 0] < w)
        & (boxes[:, 1] >= 0)
        & (boxes[:, 1] < h)
        & (boxes[:, 2:].min(axis=1, initial=np.inf) >= 2)
    )
    return {
        "image": image,
        "boxes": boxes[visible],
        "weights": weights[visible],
        "ignore": box_cells(np.r_[boxes[~visible], ignored], canvas.size),
        "must": point_cells(points, canvas.size),
        "cells": grid_cells(canvas.size),
    }


def labels_for(boxes) -> np.ndarray:
    """YOLOX targets ``(1, max(n, 1), 5)`` of ``(class 0, cx, cy, w, h)``; an all-zero row is no box."""
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    out = np.zeros((1, max(len(boxes), 1), 5), np.float32)
    out[0, : len(boxes), 1:] = boxes
    return out


def epoch_order(rng, weights) -> np.ndarray:
    """One epoch's row indices: the recipe's permutation when every row weighs the same, else as
    many rows as there are, drawn with replacement in proportion to ``weights``."""
    w = np.asarray(weights, dtype=np.float64)
    if np.all(w == w[0]):
        return rng.permutation(len(w))
    return rng.choice(len(w), size=len(w), replace=True, p=w / w.sum())


def lr_at(step, total, warm, peak):
    if step < warm:
        return peak * ((step + 1) / warm) ** 2
    progress = (step - warm) / max(total - warm - 1, 1)
    return peak * (0.25 + 0.75 * 0.5 * (1 + math.cos(math.pi * progress)))


# ---- loss -----------------------------------------------------------------------------------


@functools.cache
def _loss_classes():
    import torch  # noqa: PLC0415

    class HardBackgroundBCE(torch.nn.Module):
        """The recipe's loss: every assigned foreground and the ``top_k`` strongest dense background
        responses. Added: per-box weights on the foreground terms, background cells that are
        always kept (hard negatives) and cells left out of the background (lost boxes).

        ``prepare`` is called before each one-image forward; YOLOX's target assignment reports its
        foreground cells and their boxes through ``note_assignment``."""

        def __init__(self, cells: int, top_k: int = TOP_BACKGROUND):
            super().__init__()
            self.top_k = top_k
            self.prepare(cells)

        def prepare(self, cells, box_weights=None, must=(), ignore=()):
            self.cells = int(cells)
            self.box_weights = box_weights
            self.must = np.asarray(must, dtype=np.int64)
            self.ignore = np.asarray(ignore, dtype=np.int64)
            self.fg_weights = None

        def note_assignment(self, fg_mask, matched_gt_inds):
            if self.box_weights is not None:
                w = torch.as_tensor(self.box_weights, dtype=torch.float32)
                self.fg_weights = w.to(matched_gt_inds.device)[matched_gt_inds]

        def forward(self, logits, target):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, target, reduction="none"
            )
            if logits.shape != (self.cells, 1):
                # the class term, one row per foreground cell
                if self.fg_weights is None:
                    return loss
                return loss * self.fg_weights.to(loss.dtype)[:, None]
            flat = loss.flatten()
            positives = target.flatten() > 0
            foreground = flat[positives]
            if self.fg_weights is not None:
                if len(self.fg_weights) != len(foreground):
                    raise RuntimeError("foreground cells and assigned boxes differ")
                foreground = foreground * self.fg_weights.to(flat.dtype)
            background = ~positives
            if self.ignore.size:
                background[torch.as_tensor(self.ignore, device=flat.device)] = False
            index = torch.nonzero(background).flatten()
            chosen = torch.zeros_like(background)
            if index.numel():
                top = flat[index].topk(min(self.top_k, index.numel())).indices
                chosen[index[top]] = True
            if self.must.size:
                forced = torch.zeros_like(background)
                forced[torch.as_tensor(self.must, device=flat.device)] = True
                chosen |= forced & background
            return foreground.sum() + flat[chosen].sum()

    class WeightedRows(torch.nn.Module):
        """A per-row loss (YOLOX's IoU term over foreground cells) times each cell's box weight."""

        def __init__(self, inner, weights):
            super().__init__()
            self.inner = inner
            self.weights = weights  # callable: the current foreground weights, or None

        def forward(self, pred, target):
            loss = self.inner(pred, target)
            w = self.weights()
            return loss if w is None else loss * w.to(loss.dtype)

    return HardBackgroundBCE, WeightedRows


def hard_background_bce(cells: int, top_k: int = TOP_BACKGROUND):
    return _loss_classes()[0](cells, top_k)


def install_loss(head, cells: int):
    """Put the recipe's loss on a YOLOX head, with box weights, and refuse a silent CPU fallback in
    target assignment (YOLOX 0.3.0 retries on the CPU after a CUDA out-of-memory error)."""
    _, weighted_rows = _loss_classes()
    bce = hard_background_bce(cells)
    head.bcewithlog_loss = bce
    head.iou_loss = weighted_rows(head.iou_loss, lambda: bce.fg_weights)
    original = head.get_assignments

    def guarded(*args, **kw):
        if kw.get("mode") == "cpu" or (
            args and isinstance(args[-1], str) and args[-1] == "cpu"
        ):
            raise SystemExit(
                "YOLOX fell back to the CPU for target assignment (CUDA out of memory); refusing."
            )
        result = original(*args, **kw)
        bce.note_assignment(result[1], result[3])
        return result

    head.get_assignments = guarded
    return bce


# ---- model and training ---------------------------------------------------------------------


def build_model(blob: bytes):
    """YOLOX-Tiny (the official ``yolox`` package, Apache-2.0) with one class, every init tensor of
    matching shape loaded (the 80-class head's class branch is not), seeded as the recipe."""
    import io  # noqa: PLC0415

    import torch  # noqa: PLC0415
    import yolox  # noqa: PLC0415
    from yolox.exp import get_exp  # noqa: PLC0415

    if yolox.__version__ != YOLOX_VERSION:
        raise SystemExit(
            f"yolox {yolox.__version__}: the loss hooks are for {YOLOX_VERSION}"
        )

    torch.manual_seed(MODEL_SEED)
    exp = get_exp(None, "yolox-tiny")
    exp.num_classes = 1
    model = exp.get_model()
    ck = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
    state = ck.get("model", ck)
    own = model.state_dict()
    keep = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(keep, strict=False)
    return model, {"loaded": len(keep), "not_loaded": sorted(set(own) - set(keep))}


def group_params(model):
    import torch  # noqa: PLC0415

    decay, protected = [], []
    for module in model.modules():
        for name, param in module.named_parameters(recurse=False):
            if param.requires_grad:
                if name == "bias" or isinstance(
                    module, torch.nn.modules.batchnorm._BatchNorm
                ):
                    protected.append(param)
                else:
                    decay.append(param)
    assert len({id(p) for p in decay + protected}) == sum(
        p.requires_grad for p in model.parameters()
    )
    return [
        {"params": decay, "weight_decay": WEIGHT_DECAY},
        {"params": protected, "weight_decay": 0.0},
    ]


def set_training(model):
    import torch  # noqa: PLC0415

    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def peak_rss_bytes() -> int:
    """This process's peak resident memory."""
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415
        from ctypes import wintypes  # noqa: PLC0415

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32")
        psapi = ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(Counters),
            wintypes.DWORD,
        ]
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        if not psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            raise OSError("GetProcessMemoryInfo failed")
        return int(counters.PeakWorkingSetSize)
    import resource  # noqa: PLC0415

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def forward(model, bce, ex: dict, device: str):
    """One image through the model in training mode: the YOLOX loss dict."""
    import torch  # noqa: PLC0415

    x = torch.from_numpy(
        np.ascontiguousarray(ex["image"].transpose(2, 0, 1), dtype=np.float32)
    )[None].to(device)
    labels = torch.from_numpy(labels_for(ex["boxes"])).to(device)
    bce.prepare(
        ex["cells"],
        ex["weights"] if len(ex["weights"]) else None,
        ex["must"],
        ex["ignore"],
    )
    return model(x, labels)


def train(model, bce, rows, out: Path, device: str, epochs: int, log=print):
    """The recipe's ``train_stage`` (full stage) on ``rows``. Writes ``epoch-NN.pth`` and
    ``history.json`` each epoch and returns the history."""
    import torch  # noqa: PLC0415

    rng = np.random.default_rng(DRAW_SEED)
    opt = torch.optim.SGD(group_params(model), lr=0.0, momentum=0.9, nesterov=True)
    per_epoch = math.ceil(len(rows) / ACCUMULATE)
    total_steps = per_epoch * epochs
    weights = [r["sample_weight"] for r in rows]
    step = 0
    rate = 0.0
    history = []
    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        set_training(model)
        order = epoch_order(rng, weights)
        accum: dict = {}
        drawn = {"rows": len(order), "boxes": 0, "lost_boxes": 0, "hard_cells": 0}
        for start in range(0, len(order), ACCUMULATE):
            group = order[start : start + ACCUMULATE]
            rate = lr_at(step, total_steps, WARM_STEPS, LR)
            for g in opt.param_groups:
                g["lr"] = rate
            opt.zero_grad(set_to_none=True)
            for i in group:
                ex = example(rows[i], rng)
                drawn["boxes"] += len(ex["boxes"])
                drawn["lost_boxes"] += len(rows[i]["boxes"]) - len(ex["boxes"])
                drawn["hard_cells"] += len(ex["must"])
                losses = forward(model, bce, ex, device)
                loss = (
                    losses["iou_loss"]
                    + losses["cls_loss"]
                    + 0.25 * losses["conf_loss"]
                    + losses["l1_loss"]
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite objective")
                (loss / len(group)).backward()
                for key in ("total_loss", "iou_loss", "cls_loss", "conf_loss"):
                    accum[key] = accum.get(key, 0) + float(losses[key].detach())
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), CLIP_NORM, error_if_nonfinite=True
            )
            opt.step()
            step += 1
            accum["max_grad_norm_before_clip"] = max(
                accum.get("max_grad_norm_before_clip", 0), float(norm)
            )
        seconds = time.monotonic() - started
        item = {
            "epoch": epoch,
            "steps": step,
            "lr": rate,
            "seconds": round(seconds, 2),
            "peak_rss_bytes": peak_rss_bytes(),
            "drawn": drawn,
            "losses": {
                k: v / len(order) if k.endswith("loss") else v for k, v in accum.items()
            },
        }
        if device.startswith("cuda"):
            item["peak_vram_bytes"] = int(torch.cuda.max_memory_allocated())
        checkpoint = out / f"epoch-{epoch:02d}.pth"
        torch.save(
            {
                "model": model.state_dict(),
                "stage": "full",
                "epoch": epoch,
                "arm": "near_mid",
            },
            checkpoint.with_suffix(".partial"),
        )
        checkpoint.with_suffix(".partial").replace(checkpoint)
        item["weights_sha256"] = sha256_file(checkpoint)
        history.append(item)
        emit(out / "history.json", history)
        vram = (
            f" peak_vram {item['peak_vram_bytes'] / 2**30:.2f} GiB"
            if "peak_vram_bytes" in item
            else ""
        )
        log(
            f"epoch {epoch}/{epochs} {seconds:.1f} s/epoch lr {rate:.6f} "
            f"losses {json.dumps(item['losses'])} peak_rss {item['peak_rss_bytes'] / 2**30:.2f} GiB{vram}"
        )
    return history


def main(argv=None) -> None:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(
        description="Train the near/mid YOLOX-Tiny ball detector on a near_mid_dataset/2 dataset."
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args(argv)

    def log(msg):
        print(msg, flush=True)

    refuse_c_drive(args.out)
    if args.epochs < 1 or (args.max_rows is not None and args.max_rows < 1):
        raise SystemExit("--epochs and --max-rows must be at least 1")
    if args.out.exists() and any(args.out.iterdir()):
        # A run that stopped before training wrote no run.json; its folder may be reused.
        if (args.out / "run.json").exists():
            raise SystemExit(f"--out {args.out} holds a run")
    started = time.monotonic()
    manifest, rows, data_sha = read_dataset(args.dataset, args.max_rows)
    blob = check_init(args.init, manifest)
    _, spec = game_canvases(manifest)
    log(
        f"dataset {args.dataset}: {len(rows)} rows "
        f"({sum(r['kind'] == 'positive' for r in rows)} positive), "
        f"cameras {sorted({r['camera'] for r in rows})}, read in {time.monotonic() - started:.1f} s"
    )

    import torch  # noqa: PLC0415

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda but no CUDA device")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    model, info = build_model(blob)
    args.out.mkdir(parents=True, exist_ok=True)
    emit(args.out / "canvas_spec.json", spec)
    bce = install_loss(model.head, grid_cells(rows[0]["band_canvas"].size))
    model.to(args.device)

    from training.cli.ball_box_measure import code_revision  # noqa: PLC0415

    record = {
        "trainer_sha256": sha256_file(__file__),
        "code_commit": code_revision(),
        "args": {k: str(v) for k, v in vars(args).items()},
        "dataset_sha256": data_sha,
        "manifest_sha256": sha256_file(args.dataset / "manifest.json"),
        "init_sha256": sha256_bytes(blob),
        "init_is_recipe_base": sha256_bytes(blob) == RECIPE_INIT_SHA256,
        "init": info,
        "rows": len(rows),
        "sample_weight_given": rows[0]["sample_weight_given"],
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "torch": torch.__version__,
        "canvas_spec_sha256": sha256_file(args.out / "canvas_spec.json"),
        "complete": False,
    }
    emit(args.out / "run.json", record)
    history = train(model, bce, rows, args.out, args.device, args.epochs, log)
    record.update(
        complete=True,
        minutes=round((time.monotonic() - started) / 60, 2),
        last_weights=history[-1]["weights_sha256"],
        peak_rss_bytes=peak_rss_bytes(),
    )
    emit(args.out / "run.json", record)
    log(f"done: {args.out} ({record['minutes']} min)")


if __name__ == "__main__":
    main()
