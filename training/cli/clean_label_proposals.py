"""Ball-label proposals from open, commercially licensed detectors (no third-party ball model).

Feasibility tooling for "clean labels": can open detectors plus a person's confirmations replace
the per-frame ball detections the reference_label reference_model was built on? Three subcommands:

``propose``  run one labeler over a game's frames and write raw candidates (``{seg,f,x,y,conf}``
             per row, the ``autocam_detections.jsonl`` schema, so ``build_reference_label_dataset
             --detections-name`` can consume them). ``--frames gt`` = the human-GT frames (for
             measuring), ``--frames active`` = every ``--stride``-th frame of active play.
``score``    raw recall / precision of a proposal file vs the game's human GT, by field-depth band
             (far / mid / near thirds of :func:`curve_depth`), at several confidence floors.
``clicks``   simulate a person confirming proposals: the existing tracker strings proposals into
             runs; each run costs one confirm/reject click, and every GT ball no confirmed run
             covers costs one seed click. Human GT stands in for the person (oracle).

Labelers (licences checked for code AND weights; see EXPERIMENTS):

* ``rfdetr``  RF-DETR base, COCO-pretrained, class "sports ball" (Apache-2.0).
* ``owlv2``   OWLv2 base patch16 ensemble, text query (Apache-2.0).
* ``gdino``   Grounding DINO tiny, text query (Apache-2.0).

The frame is tiled over the field band (polygon bounding box) so a 4-8 px far ball reaches the
detector at native resolution or upscaled (``--scale``). Run on the GPU box (videos are local)::

    python -m training.cli.clean_label_proposals propose --labeler rfdetr --frames gt \
        --game-dir "F:/Heat_2012s/2026.05.27 - vs Chili Vortex (away)" --out G:/.../chili_rfdetr_gt.jsonl
    python -m training.cli.clean_label_proposals score --props G:/.../chili_rfdetr_gt.jsonl \
        --game-dir "F:/Heat_2012s/2026.05.27 - vs Chili Vortex (away)"
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import math
import os
import re
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from training.cli.detr_arms import (  # the writer's guard
    DFINE_HUB_BASE,
    PRETRAINED_HUB_MODELS,
    checked_default_weights,
    checked_model_source,
    checked_weights,
    require_published_run,
    rfdetr_default_weights,
)
from training.data_prep import reference_label_dataset as dd

BANDS = ("far", "mid", "near")


# ---------------------------------------------------------------------------
# Game inputs
# ---------------------------------------------------------------------------


def load_game(game_dir: Path) -> dict:
    gj = json.loads((game_dir / "game.json").read_text(encoding="utf-8"))
    return gj


def human_gt(game_dir: Path, offsets: dict[str, int], exclusions=None):
    """``(balls {g: (x, y)}, novis {g})`` from ``ball_labels.jsonl`` rows with ``src == "human"``
    only — model-sourced rows are never used, as GT or as training input. The shared loader
    applies the exclusion list (DECISIONS 2026-12-05 (g))."""
    ex = exclusions if exclusions is not None else dd.default_exclusions()
    p = game_dir / "ball_labels.jsonl"
    if not p.exists():
        ex.require_no_entries(load_game(game_dir)["game_id"])
        return {}, set()
    return dd.load_human_labels(
        p, offsets, src="human", exclusions=ex, game_id=load_game(game_dir)["game_id"]
    )


def depth_band(xy, edges) -> str:
    d = dd.curve_depth(xy[0], xy[1], *edges)
    return BANDS[min(2, int(d * 3))]


def field_band_rect(polygon, w: int, h: int, *, above: int = 160, below: int = 60):
    """``(x0, y0, x1, y1)`` covering the field polygon, with room above for airborne balls."""
    p = np.asarray(polygon, float)
    y0 = max(0, int(p[:, 1].min()) - above)
    y1 = min(h, int(p[:, 1].max()) + below)
    x0 = max(0, int(p[:, 0].min()) - 40)
    x1 = min(w, int(p[:, 0].max()) + 40)
    return x0, y0, x1, y1


def tiles(rect, tile: int, overlap: int):
    x0, y0, x1, y1 = rect
    xs = list(range(x0, max(x0 + 1, x1 - tile + 1), tile - overlap)) or [x0]
    if xs[-1] + tile < x1:
        xs.append(max(x0, x1 - tile))
    ys = list(range(y0, max(y0 + 1, y1 - tile + 1), tile - overlap)) or [y0]
    if ys[-1] + tile < y1:
        ys.append(max(y0, y1 - tile))
    return [(x, y) for y in ys for x in xs]


# ---------------------------------------------------------------------------
# Labelers: detect(list[RGB uint8 tiles]) -> list[list[(cx, cy, conf)]] in tile px
# ---------------------------------------------------------------------------


def weights_sha256(weights: str | None) -> str | None:
    """The digest of weights from a published run, as :func:`require_published_run` checked
    it (a file's sha256; a directory's per-file digest map, hashed). Called before and after a
    library loads them (:func:`library_weights_record`), so the bytes loaded are the bytes
    checked."""
    if not weights:
        return None
    return require_published_run(weights)


def model_device(obj, depth: int = 4) -> str | None:
    """The device of a model's first parameter, found on ``obj`` or its nested ``.model``
    attributes (libraries wrap the torch module); None if no parameter is found."""
    for _ in range(depth + 1):
        params = getattr(obj, "parameters", None)
        if callable(params):
            try:
                return str(next(iter(params())).device)
            except (StopIteration, TypeError):
                pass
        obj = getattr(obj, "model", None)
        if obj is None:
            return None
    return None


def require_device(lab, want: str) -> None:
    """Refuse unless the labeler's model actually sits on ``want`` (e.g. cuda), by device
    type (torch reports cuda:0): a library that silently places the model on the CPU is a
    fallback, not allowed in a certified run. The labeler must already have placed its model
    (RFDETRLabeler does so with a warm-up prediction)."""
    got = model_device(getattr(lab, "model", None))
    if got is None or got.split(":")[0] != want.split(":")[0]:
        raise SystemExit(
            f"--device {want}: the model is on {got or 'an unknown device'}"
        )


def library_weights_record(weights, sha_before, labeler, **kw) -> dict:
    """Producer record for a labeler whose library loads ``weights`` itself: hashed before and
    after the load (the bytes cannot be hashed on the library's own read), refused if they
    differ."""
    # (no weights: a pinned default, loaded from a private copy of its checked bytes)
    if weights and weights_sha256(weights) != sha_before:
        raise SystemExit(f"{weights}: changed while the model loaded")
    return {
        "labeler": labeler,
        "weights": str(weights) if weights else None,
        "weights_sha256": sha_before,
        # no weights: the library's own COCO-pretrained default (a caller that loaded the
        # default from a checked path says so in ``kw``)
        "pretrained_default": not weights,
        **kw,
    }


def _dist_version(name: str) -> str | None:
    """An installed distribution's version (rfdetr 1.12.1 has no ``__version__``)."""
    import importlib.metadata  # noqa: PLC0415

    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _state_module(obj, depth: int = 4):
    """The torch module under a library wrapper (obj, obj.model, obj.model.model, ...)."""
    for _ in range(depth + 1):
        if callable(getattr(obj, "state_dict", None)) and callable(
            getattr(obj, "parameters", None)
        ):
            return obj
        obj = getattr(obj, "model", None)
        if obj is None:
            return None
    return None


def check_loaded_state(model, checked: bytes, weights: str) -> None:
    """Refuse unless the loaded network's state is exactly the checkpoint's ``model`` state:
    the same keys, and every tensor equal (a parameter left at random init fails).

    ``checked`` is the checkpoint's bytes as checked against its publication, held in memory
    (detr_arms.checked_weights): the library loaded from a private copy of them, which a
    process of the same account could still have replaced before the load (round-7 review
    (6)), so the comparison is with those bytes, never a second read of a path."""
    import io  # noqa: PLC0415

    import torch  # noqa: PLC0415

    net = _state_module(model)
    if net is None:
        raise SystemExit(f"{weights}: no torch module found to check the load against")
    ck = torch.load(io.BytesIO(checked), map_location="cpu", weights_only=False)
    want = ck.get("model") if isinstance(ck, dict) else None
    if not isinstance(want, dict):
        raise SystemExit(f"{weights}: no 'model' state in the checkpoint")
    got = net.state_dict()
    if set(got) != set(want):
        miss, extra = sorted(set(got) - set(want)), sorted(set(want) - set(got))
        raise SystemExit(
            f"{weights}: loaded only partly ({len(miss)} model keys not in the checkpoint "
            f"{miss[:3]}, {len(extra)} checkpoint keys not used {extra[:3]})"
        )
    diff = [
        k
        for k, v in got.items()
        if v.shape != want[k].shape or not torch.equal(v.cpu(), want[k].cpu())
    ]
    if diff:
        raise SystemExit(
            f"{weights}: {len(diff)} tensors differ from the checkpoint {diff[:3]}"
        )


class _LogCatch(logging.Handler):
    """Collects log records whose message contains ``needle``."""

    def __init__(self, needle: str):
        super().__init__(logging.WARNING)
        self.needle, self.hits = needle, []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if self.needle in msg:
            self.hits.append(msg)


class RFDETRLabeler:
    """COCO-pretrained RF-DETR ("sports ball" class), or a fine-tuned checkpoint
    (``weights``; every class counts as ball). ``variant`` = rfdetr class suffix."""

    def __init__(
        self,
        floor: float,
        weights: str | None = None,
        variant: str = "Base",
        device: str | None = None,
    ):
        import rfdetr  # noqa: PLC0415

        cls = getattr(rfdetr, f"RFDETR{variant}")
        kw = {"device": device} if device else {}
        # the library opens a path itself: it gets a private copy of the checked bytes; no
        # weights = the variant's default from rfdetr's cache, through the same check
        src = weights or rfdetr_default_weights(variant)
        stack = ExitStack()
        if weights:
            # the checked bytes are kept to compare the loaded network with (check_loaded_state)
            path, sha, checked = stack.enter_context(
                checked_weights(weights, keep_bytes=True)
            )
        else:
            path, sha = stack.enter_context(checked_default_weights(variant))
            checked = None
        try:
            self._load(cls, kw, weights, path, floor, device, checked)
        finally:
            stack.close()
            del checked
        self.provenance = library_weights_record(
            weights,
            sha,
            "rfdetr",
            default_weights=None if weights else src,
            pretrained_default=not weights,
            variant=variant,
            floor=floor,
            # the device the model's parameters are on (None if not found), not the request
            device=model_device(self.model),
            device_requested=device,
            library_version=getattr(rfdetr, "__version__", None)
            or _dist_version("rfdetr"),
        )

    def _load(self, cls, kw, weights, path, floor, device, checked) -> None:
        from rfdetr.assets.coco_classes import COCO_CLASSES  # noqa: PLC0415

        # rfdetr reports a checkpoint that loaded only partly (parameters left at random
        # init) as a log warning: caught here and refused
        partial = _LogCatch("loaded only partially")
        rlog = logging.getLogger("rf-detr")
        # rfdetr's logger level comes from LOG_LEVEL; a level above WARNING (or a global
        # logging.disable) would hide the warning, so both are lifted for the load
        level, disabled = rlog.level, logging.root.manager.disable
        off = rlog.disabled
        rlog.disabled = False
        rlog.setLevel(logging.WARNING)
        logging.disable(logging.NOTSET)
        rlog.addHandler(partial)
        try:
            if weights:
                self.model = cls(pretrain_weights=path, **kw)
                self.ball_ids = None
            else:
                self.model = cls(pretrain_weights=path, **kw)
                self.ball_ids = {
                    k for k, v in COCO_CLASSES.items() if v == "sports ball"
                }
        finally:
            rlog.removeHandler(partial)
            rlog.disabled = off
            rlog.setLevel(level)
            logging.disable(disabled)
        if partial.hits:
            raise SystemExit(f"{weights}: {partial.hits[0]}")
        if weights:
            # independent of logging: the loaded network must hold exactly the checkpoint's
            # tensors (every key, every value), before the model moves to its device
            check_loaded_state(self.model, checked, str(weights))
        self.floor = floor
        # rfdetr keeps the model on the CPU until the first predict() and moves it there: one
        # throwaway prediction on a blank image puts it in place now, so the device checked
        # and recorded below is the one every dump frame runs on (no dump frame is used)
        try:
            self.model.predict([np.zeros((64, 64, 3), np.uint8)], threshold=floor)
        except (
            AssertionError,
            RuntimeError,
        ) as e:  # torch: no such device / no CUDA build
            raise SystemExit(
                f"--device {device or '(library default)'}: the model could not be placed "
                f"there ({e})"
            ) from e

    def detect(self, imgs):
        dets = self.model.predict(list(imgs), threshold=self.floor)
        if not isinstance(dets, list):
            dets = [dets]
        out = []
        for d in dets:
            rows = []
            for (a, b, c, e), conf, cls in zip(
                d.xyxy, d.confidence, d.class_id, strict=False
            ):
                if self.ball_ids is None or int(cls) in self.ball_ids:
                    rows.append(
                        (
                            (a + c) / 2,
                            (b + e) / 2,
                            float(conf),
                            float(max(c - a, e - b)),
                        )
                    )
            out.append(rows)
        return out


class DFINELabeler:
    """D-FINE (transformers port): COCO-pretrained "sports ball", or a fine-tuned directory
    saved with ``save_pretrained`` (every class counts as ball)."""

    def __init__(
        self, floor: float, weights: str | None = None, device: str | None = None
    ):
        import torch  # noqa: PLC0415
        from transformers import (  # noqa: PLC0415
            AutoImageProcessor,
            AutoModelForObjectDetection,
        )

        src = weights or DFINE_HUB_BASE
        # the pinned hub base: its weights' digest and commit, as checked_model_source checks
        pin = None if weights else PRETRAINED_HUB_MODELS[DFINE_HUB_BASE]
        sha = weights_sha256(weights) if weights else pin["sha256"]["model.safetensors"]
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # a published run loads from a private copy of its checked bytes (config included)
        with checked_model_source(src) as path:
            self.proc = AutoImageProcessor.from_pretrained(path)
            self.model = (
                AutoModelForObjectDetection.from_pretrained(path).to(self.dev).eval()
            )
        id2 = self.model.config.id2label
        self.ball_ids = (
            None if weights else {int(k) for k, v in id2.items() if v == "sports ball"}
        )
        self.floor = floor
        self.provenance = library_weights_record(
            weights,
            sha,
            "dfine",
            source=src,
            revision=pin["revision"] if pin else None,
            floor=floor,
            device=self.dev,
        )

    def detect(self, imgs):
        imgs = list(imgs)
        inp = self.proc(images=imgs, return_tensors="pt").to(self.dev)
        with self.torch.no_grad():
            o = self.model(**inp)
        rs = self.proc.post_process_object_detection(
            o, threshold=self.floor, target_sizes=[im.shape[:2] for im in imgs]
        )
        out = []
        for r in rs:
            rows = []
            for (a, b, c, e), s, lab in zip(
                r["boxes"].tolist(),
                r["scores"].tolist(),
                r["labels"].tolist(),
                strict=False,
            ):
                if self.ball_ids is None or int(lab) in self.ball_ids:
                    rows.append(
                        ((a + c) / 2, (b + e) / 2, float(s), float(max(c - a, e - b)))
                    )
            out.append(rows)
        return out


YOLOX_INPUT = (
    640  # product 560 px tiles are resized to this (a far ball stays about 5 px)
)


def build_yolox(blob: bytes | None = None, *, trained: bool, name: str = ""):
    """YOLOX-Tiny (the official ``yolox`` package, Apache-2.0) with ONE class, ball.

    ``blob``: the checkpoint's bytes (the caller hashes the same bytes). ``trained``: a
    checkpoint from ``detr_arms train-yolox``, which must match every tensor; otherwise the
    official COCO ``yolox_tiny.pth``, of which every tensor whose shape matches is loaded (the
    80-class head's class branch is not). Returns ``(model, info)``."""
    import io  # noqa: PLC0415

    import torch  # noqa: PLC0415
    from yolox.exp import get_exp  # noqa: PLC0415

    exp = get_exp(None, "yolox-tiny")
    exp.num_classes = 1
    model = exp.get_model()
    info: dict = {"exp": "yolox-tiny", "num_classes": 1}
    if blob is not None:
        ck = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
        sd = ck.get("model", ck)
        own = model.state_dict()
        keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        skipped = sorted(set(own) - set(keep))
        if trained and (skipped or len(keep) != len(sd)):
            raise SystemExit(f"{name}: tensors do not match YOLOX-Tiny/1 exactly")
        model.load_state_dict(keep, strict=False)
        info |= {"init": name, "loaded": len(keep), "not_loaded": skipped}
        if trained:
            info["meta"] = ck.get("meta")
    return model, info


def proposals_held_out_record(path, game_id: str, blob: bytes) -> str | None:
    """The held-out record a ``--cands-jsonl`` dump carries: the CURRENT list's digest only
    when the proposals' producer record (``<jsonl>.meta.json``, written by
    clean_label_proposals) is complete, not legacy-resumed, and names weights a published run
    certifies (``require_published_run``: its held-out record is the current one, or the
    weights are the one exempt pre-publication digest). Anything else: None, which the
    selector-label builder and trainer refuse; scoring is unaffected. ``blob``: the jsonl
    bytes the caller parses (one read); ``game_id``: the game they are loaded under. A
    producer record naming another game is refused outright (round 13): another game's rows,
    with overlapping segment names and frame numbers, would load under this game's id."""
    from training.cli import detr_arms  # noqa: PLC0415
    from training.data_prep import reference_label_dataset as dd  # noqa: PLC0415

    mp = Path(str(path) + ".meta.json")
    if not mp.is_file():
        return None
    meta = json.loads(mp.read_text(encoding="utf-8"))
    if meta.get("game_id") != game_id:
        raise SystemExit(
            f"{path}: proposals of game {meta.get('game_id')!r}, loaded for {game_id!r}; "
            "refusing"
        )
    prod = meta.get("producer") or {}
    if (
        not meta.get("complete")
        or meta.get("legacy_resumed")
        or not prod.get("weights")
        or not prod.get("weights_sha256")
    ):
        return None
    import hashlib  # noqa: PLC0415

    # the record is this file's: the proposals' bytes are the ones it completed
    if meta.get("jsonl_sha256") != hashlib.sha256(blob).hexdigest():
        return None
    try:
        detr_arms.require_published_run(prod["weights"], sha=prod["weights_sha256"])
    except SystemExit:
        return None
    return dd.held_out_digest()


def yolox_checkpoint(
    weights: str, allow_partial: bool = False
) -> tuple[bytes, str, bool]:
    """A finished ``train-yolox`` checkpoint's bytes, sha256 and ``partial`` flag, read once.
    Refuses a file that its run's completion record (``train_log.json`` beside it,
    ``complete``) does not name, and a smoke-subset or time-capped run (``partial``) unless
    ``allow_partial``."""
    w = Path(weights)
    blob = w.read_bytes()  # read once: these bytes are checked, hashed and loaded
    sha = hashlib.sha256(blob).hexdigest()
    require_published_run(w, sha=sha)
    log_path = w.parent / "train_log.json"
    if not log_path.exists():
        raise SystemExit(
            f"{w}: no train_log.json beside it; not a finished train-yolox run"
        )
    log = json.loads(log_path.read_text(encoding="utf-8"))
    if not log.get("complete") or log.get("best_sha256") != sha:
        raise SystemExit(f"{w}: not the checkpoint its finished run recorded")
    partial = log.get("partial")
    if partial is None:
        raise SystemExit(f"{w}: its run record does not say whether it is partial")
    if partial and not allow_partial:
        raise SystemExit(
            f"{w}: a smoke-subset or time-capped run (partial); not a production proposer "
            "(--allow-partial-checkpoint to use it anyway)"
        )
    return blob, sha, bool(partial)


class YOLOXLabeler:
    """A YOLOX-Tiny ball model trained by ``detr_arms train-yolox`` (one class, ball). Takes
    square tiles of one size (the product's 560 px), resized to ``YOLOX_INPUT``."""

    def __init__(
        self,
        floor: float,
        weights: str | None,
        device: str | None = None,
        allow_partial: bool = False,
    ):
        import torch  # noqa: PLC0415

        if not weights:
            raise SystemExit(
                "the yolox labeler needs --weights (a train-yolox checkpoint)"
            )
        if device is None and not torch.cuda.is_available():
            # never fall back to the CPU silently: a dump's timing and run plan assume the GPU
            raise SystemExit("the yolox labeler found no CUDA device")
        self.torch = torch
        self.dev = device or "cuda"
        blob, sha, partial = yolox_checkpoint(weights, allow_partial)
        self.model, info = build_yolox(blob, trained=True, name=weights)
        self.model.to(self.dev).eval()
        self.floor = floor
        tm = (info.get("meta") or {}).get("tile_manifest") or {}
        self.tile_px = int(tm.get("tile", 0))
        self.input_px = int((info.get("meta") or {}).get("input", 0))
        if self.input_px != YOLOX_INPUT or not self.tile_px:
            raise SystemExit(
                f"{weights}: trained at input {self.input_px} on {self.tile_px} px tiles; "
                f"this labeler serves input {YOLOX_INPUT}"
            )
        self.provenance = {
            "weights": str(weights),
            "weights_sha256": sha,
            "partial_checkpoint": partial,
            "partial_allowed": allow_partial,
            "train_meta": info.get("meta"),
            "input": YOLOX_INPUT,
            "device": model_device(
                self.model
            ),  # where the parameters are, not the request
            "device_requested": device,
        }

    def detect(self, imgs):
        import cv2  # noqa: PLC0415

        out = []
        if not imgs:
            return out
        shapes = {im.shape for im in imgs}
        if len(shapes) != 1 or imgs[0].shape[0] != imgs[0].shape[1]:
            raise SystemExit(
                f"yolox labeler needs square tiles of one size, got {shapes}"
            )
        s = YOLOX_INPUT / imgs[0].shape[0]
        # YOLOX (legacy=False) takes BGR 0-255 floats, no mean/std; INTER_LINEAR as in training
        x = np.stack(
            [
                cv2.resize(
                    cv2.cvtColor(im, cv2.COLOR_RGB2BGR),
                    (YOLOX_INPUT, YOLOX_INPUT),
                    interpolation=cv2.INTER_LINEAR,
                )
                for im in imgs
            ]
        ).transpose(0, 3, 1, 2)
        with self.torch.no_grad():
            o = self.model(self.torch.from_numpy(x).float().to(self.dev)).cpu().numpy()
        for p in o:  # [anchors, cx cy w h obj cls]
            sc = p[:, 4] * p[:, 5]
            keep = np.flatnonzero(sc >= self.floor)
            keep = keep[np.argsort(-sc[keep])][:300]
            out.append(
                [
                    (
                        float(p[k, 0] / s),
                        float(p[k, 1] / s),
                        float(sc[k]),
                        float(max(p[k, 2], p[k, 3]) / s),
                    )
                    for k in keep
                ]
            )
        return out


class _HFTextLabeler:
    query = "a soccer ball"

    def __init__(self, model_id: str, floor: float):
        import torch  # noqa: PLC0415

        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.floor = floor
        self._load(model_id)

    def _boxes_to_rows(self, boxes, scores):
        rows = []
        for (a, b, c, e), s in zip(boxes.tolist(), scores.tolist(), strict=False):
            # a ball is small: drop boxes wider than 200 tile px (players / whole-field boxes)
            if c - a > 200 or e - b > 200:
                continue
            rows.append(((a + c) / 2, (b + e) / 2, float(s), float(max(c - a, e - b))))
        return rows


class OWLv2Labeler(_HFTextLabeler):
    def _load(self, model_id):
        from transformers import (  # noqa: PLC0415
            Owlv2ForObjectDetection,
            Owlv2Processor,
        )

        self.proc = Owlv2Processor.from_pretrained(model_id)
        self.model = (
            Owlv2ForObjectDetection.from_pretrained(model_id).to(self.dev).eval()
        )

    def detect(self, imgs):
        # OWLv2 pads to square; tiles are square so target size = tile size
        imgs = list(imgs)
        inp = self.proc(
            text=[[self.query]] * len(imgs), images=imgs, return_tensors="pt"
        ).to(self.dev)
        with (
            self.torch.no_grad(),
            self.torch.autocast("cuda", dtype=self.torch.float16),
        ):
            o = self.model(**inp)
        rs = self.proc.post_process_grounded_object_detection(
            o,
            threshold=self.floor,
            target_sizes=[im.shape[:2] for im in imgs],
        )
        return [
            self._boxes_to_rows(r["boxes"].float().cpu(), r["scores"].float().cpu())
            for r in rs
        ]


class GDINOLabeler(_HFTextLabeler):
    query = "a soccer ball."

    def _load(self, model_id):
        from transformers import (  # noqa: PLC0415
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
        )

        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
            .to(self.dev)
            .eval()
        )

    def detect(self, imgs):
        # one image at a time in fp32: on a 6 GB card batched fp16 ran ~4x SLOWER (VRAM-bound)
        out = []
        for im in imgs:
            inp = self.proc(images=im, text=self.query, return_tensors="pt").to(
                self.dev
            )
            with self.torch.no_grad():
                o = self.model(**inp)
            r = self.proc.post_process_grounded_object_detection(
                o,
                inp.input_ids,
                threshold=self.floor,
                text_threshold=self.floor,
                target_sizes=[im.shape[:2]],
            )[0]
            out.append(self._boxes_to_rows(r["boxes"].cpu(), r["scores"].cpu()))
        return out


# factories take (floor, weights, variant); weights = a fine-tuned checkpoint (detector arms)
LABELERS = {
    "rfdetr": lambda floor, w=None, v="Base", device=None: RFDETRLabeler(
        floor, w, v, device
    ),
    "dfine": lambda floor, w=None, v=None, device=None: DFINELabeler(floor, w, device),
    "yolox": lambda floor, w=None, v=None, allow_partial=False, device=None: (
        YOLOXLabeler(floor, w, device=device, allow_partial=allow_partial)
    ),
    "owlv2": lambda floor, w=None, v=None: OWLv2Labeler(
        "google/owlv2-base-patch16-ensemble", floor
    ),
    "gdino": lambda floor, w=None, v=None: GDINOLabeler(
        "IDEA-Research/grounding-dino-tiny", floor
    ),
}


def merge(cands, radius: float, top_k: int):
    """Greedy distance-NMS across overlapping tiles, highest confidence first."""
    keep: list[tuple[float, float, float]] = []
    for c in sorted(cands, key=lambda c: -c[2]):
        if all((c[0] - k[0]) ** 2 + (c[1] - k[1]) ** 2 > radius * radius for k in keep):
            keep.append(c)
        if len(keep) >= top_k:
            break
    return keep


def verify(rgb, rows, verifiers, a) -> list[dict[str, float]]:
    """Cascade agreement: crop ``--verify-crop`` px around each candidate, upscale to
    ``--verify-size``, and ask every verifier labeler whether a ball sits at the crop centre
    (within ``--verify-radius`` source px). Returns per candidate ``{verifier: best conf}``
    (0 when it does not fire). Costs a handful of crops per frame instead of a full-field scan."""
    import cv2  # noqa: PLC0415

    h, w = rgb.shape[:2]
    half = a.verify_crop // 2
    sc = a.verify_size / a.verify_crop
    crops, origins = [], []
    for x, y, *_ in rows:
        x0 = int(min(max(0, x - half), w - a.verify_crop))
        y0 = int(min(max(0, y - half), h - a.verify_crop))
        c = rgb[y0 : y0 + a.verify_crop, x0 : x0 + a.verify_crop]
        crops.append(
            np.ascontiguousarray(
                cv2.resize(
                    c, (a.verify_size, a.verify_size), interpolation=cv2.INTER_CUBIC
                )
            )
        )
        origins.append((x0, y0))
    out = [dict.fromkeys(verifiers, 0.0) for _ in rows]
    for name, lab in verifiers.items():
        for i in range(0, len(crops), a.batch):
            for j, dets in enumerate(lab.detect(crops[i : i + a.batch])):
                k = i + j
                x, y = rows[k][:2]
                x0, y0 = origins[k]
                for cx, cy, s, *_ in dets:
                    if (
                        math.hypot(x0 + cx / sc - x, y0 + cy / sc - y)
                        <= a.verify_radius
                    ):
                        out[k][name] = max(out[k][name], float(s))
    return out


# ---------------------------------------------------------------------------
# propose
# ---------------------------------------------------------------------------


def cmd_propose(a) -> None:
    import cv2  # noqa: PLC0415

    from training.data_prep.segment_decode import (
        iter_frames_from_segments,  # noqa: PLC0415
    )

    game_dir = Path(a.game_dir)
    gj = load_game(game_dir)
    segs = gj["segments"]
    offs = dd.seg_offsets(segs)
    inv = sorted((int(s["global_offset"]), s["seg"]) for s in segs)
    if a.frames == "gt":
        balls, novis = human_gt(game_dir, offs)
        frames = sorted(set(balls) | set(novis))
        rng = np.random.default_rng(0)
        if a.max_frames and len(frames) > a.max_frames:
            frames = sorted(rng.choice(frames, a.max_frames, replace=False).tolist())
    elif a.frames == "gtburst":
        # bursts CENTRED on human-GT ball frames (the label-precision probe: the linker never
        # sees the GT, which is then checked on every GT frame the burst covers)
        balls, _novis = human_gt(game_dir, offs)
        ranges = dd.active_play_ranges(segs, gj.get("game_state"))
        cs = sorted(g for g in balls if any(lo <= g <= hi for lo, hi in ranges))
        rng = np.random.default_rng(0)
        picked: list[int] = []
        for c in rng.permutation(cs).tolist():
            if all(abs(c - p) > a.burst * a.burst_step for p in picked):
                picked.append(c)
            if len(picked) >= a.max_frames:
                break
        half = (a.burst // 2) * a.burst_step
        frames = sorted(
            {
                c - half + j * a.burst_step
                for c in picked
                for j in range(a.burst)
                if c - half + j * a.burst_step >= 0
            }
        )
        print(f"gtburst: {len(picked)} bursts, {len(frames)} frames", flush=True)
    elif a.frames == "grid":
        # exactly eval_detector's grid: GT (all ball rows, as it loads them) inside the span ->
        # range(lo - 2, hi + 1, stride), so --cands-jsonl scores the same frames
        gt_all, _ = dd.load_human_labels(game_dir / "ball_labels.jsonl", offs)
        span = [g for g in gt_all if a.span_lo <= g <= a.span_hi]
        if not span:
            raise SystemExit("no GT in the requested span")
        lo, hi = min(span), max(span)
        frames = (
            sorted(span)  # = eval_detector --gt-frames-only
            if a.gt_frames_only
            else list(range(lo - 2 if lo >= 2 else 0, hi + 1, a.stride))
        )
    else:
        ranges = in_play_ranges(gj, a.ko_guard_s)
        if a.burst > 1:
            # short dense bursts (burst frames, burst_step apart) spread evenly over active play,
            # so the tracker can confirm a proposal over time; --target-frames sets the spacing
            span = sum(hi - lo + 1 for lo, hi in ranges)
            n_bursts = max(1, (a.target_frames or span // a.stride) // a.burst)
            period = max(a.burst * a.burst_step, span // n_bursts)
            frames = [
                s + j * a.burst_step
                for lo, hi in ranges
                for s in range(lo, hi + 1 - a.burst * a.burst_step, period)
                for j in range(a.burst)
            ]
            print(f"bursts: {len(frames)} frames, period {period}", flush=True)
        else:
            frames = active_grid(gj, a.stride, a.ko_guard_s, a.grid_anchor)
        if a.max_frames:
            frames = frames[: a.max_frames]
    out = Path(a.out)
    meta_path = Path(str(out) + ".meta.json")
    if a.device and a.labeler not in ("rfdetr", "dfine", "yolox"):
        raise SystemExit(f"--device is for rfdetr / dfine / yolox, not {a.labeler}")
    lab = LABELERS[a.labeler](
        a.floor,
        a.weights,
        a.variant,
        **({"allow_partial": True} if a.allow_partial_checkpoint else {}),
        **({"device": a.device} if a.device else {}),
    )
    if a.device:
        require_device(lab, a.device)
    if a.no_tf32:
        # full fp32 on every GPU: rfdetr sets float32 matmul precision "high" on import, and
        # cuDNN allows TF32 by default, so an Ampere-or-later card would compute in TF32 while
        # a Pascal card computes in fp32 (EXP-BALL-79 operational amendment, 2026-12-06)
        import torch  # noqa: PLC0415

        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if a.expect_weights_sha:
        got = (getattr(lab, "provenance", None) or {}).get("weights_sha256")
        if got != a.expect_weights_sha.lower():
            raise SystemExit(
                f"{a.weights}: sha256 {str(got)[:16]} is not the expected weights"
            )
    if getattr(lab, "tile_px", None) and (a.tile != lab.tile_px or a.scale != 1.0):
        # train/serve parity: cut the tiles the model was trained on, at scale 1
        raise SystemExit(
            f"--tile {a.tile} --scale {a.scale}: this model was trained on {lab.tile_px} px "
            "tiles at scale 1"
        )
    # what produced this file; a resume must match it exactly, and consumers check it
    meta = {
        "schema": "proposals/1",
        "game_id": gj["game_id"],
        "labeler": a.labeler,
        "variant": a.variant,
        # the model and the tiles it was run on
        "producer": (
            None
            if getattr(lab, "provenance", None) is None
            else lab.provenance
            | {"tile": a.tile, "overlap": a.overlap, "scale": a.scale}
        ),
        "args": {k: v for k, v in vars(a).items() if k not in ("out",)},
        "n_frames": len(frames),
        # the exact frames requested and the game they belong to
        "frames_sha256": hashlib.sha256(
            json.dumps(sorted(frames)).encode()
        ).hexdigest(),
        "game_json_sha256": hashlib.sha256(
            (game_dir / "game.json").read_bytes()
        ).hexdigest(),
        # each segment recording by content (store_versions.video_identity), so a dump made
        # from other copies of the recordings is told apart from one made from these
        "segments": segment_identities(game_dir, gj["segments"]),
        "legacy_resumed": False,
        "complete": False,
    }
    done: set[int] = set()
    if out.exists():  # resumable, only by the same producer with the same arguments
        old = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.exists()
            else None
        )
        if old is None:
            if a.labeler == "yolox":
                raise SystemExit(f"{out} has no {meta_path.name}; it cannot be resumed")
            # an older dump with no producer record (e.g. a gate item started before records
            # existed): resumable only when asked, and never certified as produced by this run
            if not a.allow_legacy_resume:
                raise SystemExit(
                    f"{out} exists with no {meta_path.name}; refusing to resume it "
                    "(--allow-legacy-resume resumes it uncertified)"
                )
            meta |= {"legacy_resumed": True, "producer": None}
        else:
            try:
                check_resumable(out, old, meta)
            except SystemExit as e:
                gone = sorted(set(meta) - set(old))
                raise SystemExit(
                    f"{e}"
                    + (f" (its record predates {gone}: restart it)" if gone else "")
                ) from None
            meta["legacy_resumed"] = old.get("legacy_resumed", False)
            if old.get("complete") or old.get("jsonl_sha256"):
                # a finished dump (its bytes just checked against this digest): the record
                # keeps the digest until _finish_proposals replaces it atomically, so a crash
                # in between cannot leave a record that would certify an edited file
                meta |= {k: old[k] for k in ("complete", "jsonl_sha256") if k in old}
        done = _resume_whole_frames(out)
    tmp = meta_path.with_suffix(".tmp")  # never a half-written record
    tmp.write_text(json.dumps(meta, indent=1))
    os.replace(tmp, meta_path)
    todo = [g for g in frames if g not in done]
    print(
        f"{gj['game_id']}: {len(frames)} frames ({len(done)} done) labeler={a.labeler}",
        flush=True,
    )
    if not todo:
        _finish_proposals(out, meta_path, meta, frames, offs, seg_lengths(segs))
        return
    placed = ("rfdetr", "dfine")  # the labelers --device applies to
    verifiers = {
        name: LABELERS[name](
            a.floor, **({"device": a.device} if a.device and name in placed else {})
        )
        for name in a.verify_with
    }
    if a.device and any(name not in placed for name in a.verify_with):
        raise SystemExit("--device with --verify-with: only rfdetr / dfine verifiers")
    for name, v in verifiers.items():
        if a.device:
            require_device(v, a.device)
    w, h = int(segs[0]["w"]), int(segs[0]["h"])
    rect = field_band_rect(gj["field_polygon"], w, h)
    tl = tiles(rect, a.tile, a.overlap)
    t0 = time.time()
    n = 0
    with out.open("a") as fh:
        for g, bgr in iter_frames_from_segments(
            game_dir,
            segs,
            todo,
            gj.get("video_rotation", 0),
            hwaccel=not a.no_hwaccel,
            strict=True,
        ):
            if bgr.shape[:2] != (h, w):
                raise SystemExit(
                    f"frame {g}: decoded {bgr.shape[1]}x{bgr.shape[0]}, the tiles are for {w}x{h}"
                )
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            crops = []
            for x, y in tl:
                c = rgb[y : y + a.tile, x : x + a.tile]
                if a.scale != 1.0:
                    c = cv2.resize(
                        c, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_CUBIC
                    )
                crops.append(np.ascontiguousarray(c))
            rows = []
            for i in range(0, len(crops), a.batch):
                for (x, y), dets in zip(
                    tl[i : i + a.batch],
                    lab.detect(crops[i : i + a.batch]),
                    strict=True,  # one result per tile, or the frame is not covered
                ):
                    rows += [
                        (
                            float(x + cx / a.scale),
                            float(y + cy / a.scale),
                            float(s),
                            float(d / a.scale),
                        )
                        for cx, cy, s, d in dets
                    ]
            rows = merge(rows, 12.0, a.top_k)
            vscores = (
                verify(rgb, rows[: a.verify_top], verifiers, a) if verifiers else []
            )
            i = max(k for k in range(len(inv)) if inv[k][0] <= g)
            seg, f = inv[i][1], g - inv[i][0]
            for j, (x, y, s, d) in enumerate(rows):
                row = {
                    "seg": seg,
                    "f": f,
                    "x": round(x, 1),
                    "y": round(y, 1),
                    "conf": round(s, 4),
                    "d": round(d, 1),
                }
                if verifiers:
                    v = vscores[j] if j < len(vscores) else {}
                    row["v"] = {k: round(c, 4) for k, c in v.items()}
                    row["k"] = 1 + sum(c >= a.verify_floor for c in v.values())
                fh.write(json.dumps(row) + "\n")
            fh.write(json.dumps({"_frame": g, "n": len(rows)}) + "\n")
            fh.flush()
            n += 1
            if n % 25 == 0:
                dt = time.time() - t0
                print(f"  {n}/{len(todo)} frames, {dt / n:.2f} s/frame", flush=True)
    print(
        f"done {n} frames in {time.time() - t0:.0f}s ({len(tl)} tiles/frame)",
        flush=True,
    )
    _finish_proposals(out, meta_path, meta, frames, offs, seg_lengths(segs))


def _resume_key(m: dict) -> dict:
    """The fields a resumed dump's producer record must match."""
    return {k: v for k, v in m.items() if k not in ("complete", "jsonl_sha256")}


def segment_identities(game_dir, segments) -> dict:
    """``{seg: sha256}`` of each segment recording in ``game_dir`` by content
    (store_versions.video_identity: a full sha256 once, kept in the game dir's ledger; sampled
    on reuse), None for a segment whose recording is not there."""
    from training.data_prep import store_versions as sv  # noqa: PLC0415

    gd = Path(game_dir)
    return {
        s["seg"]: sv.video_identity(gd / f"{s['seg']}.mp4")["sha256"]
        if (gd / f"{s['seg']}.mp4").is_file()
        else None
        for s in segments
    }


def check_resumable(out: Path, old: dict, meta: dict) -> None:
    """Refuse to resume ``out`` (producer record ``old``) under ``meta`` unless the producer
    and arguments match and, when ``old`` records a completed file's sha256, the bytes are
    still exactly that file: a finished dump whose bytes changed is never re-certified."""
    if not resume_matches(old, meta):
        raise SystemExit(f"{out} was written by another producer or other arguments")
    if old.get("complete") or old.get("jsonl_sha256"):
        if hashlib.sha256(out.read_bytes()).hexdigest() != old.get("jsonl_sha256"):
            raise SystemExit(
                f"{out} changed since its completion record; it cannot be resumed"
            )


def resume_matches(old: dict, meta: dict) -> bool:
    """Whether a dump whose producer record is ``old`` may be resumed by a run whose record
    is ``meta``. ``legacy_resumed`` absent means False on both sides: a fresh run's record does
    not carry it, so comparing it on one side only refused every normal resume."""
    flag = bool(old.get("legacy_resumed", False))
    return _resume_key({"legacy_resumed": False} | old) == _resume_key(
        {"legacy_resumed": False} | meta | {"legacy_resumed": flag}
    )


def _resume_whole_frames(out: Path) -> set[int]:
    """Truncate ``out`` after its last ``_frame`` marker (a frame cut off mid-write, including
    a final line cut off mid-JSON) and return the frames already done. A corrupt line before
    the last marker is not a crash artefact: refuse."""
    lines = out.read_text(encoding="utf-8").splitlines()
    parsed: list[dict | None] = []
    for ln in lines:
        try:
            parsed.append(json.loads(ln) if ln.strip() else {})
        except json.JSONDecodeError:
            parsed.append(None)
    last = max((i for i, r in enumerate(parsed) if r and "_frame" in r), default=-1)
    bad = [i for i, r in enumerate(parsed[: last + 1]) if r is None]
    if bad:
        raise SystemExit(f"{out}: unreadable line(s) {bad[:5]} among finished frames")
    if last < len(lines) - 1:
        print(
            f"{out}: dropping {len(lines) - 1 - last} partial-frame line(s)", flush=True
        )
        out.write_text("".join(f"{ln}\n" for ln in lines[: last + 1]), encoding="utf-8")
    return {int(r["_frame"]) for r in parsed[: last + 1] if r and "_frame" in r}


def seg_lengths(segs: list[dict]) -> dict[str, int]:
    """``{seg: frame count}`` from game.json's segments."""
    return {s["seg"]: int(s["frames"]) for s in segs}


def check_proposal_rows(
    blob: bytes, frames, offsets: dict[str, int], lengths: dict[str, int] | None = None
) -> None:
    """Hard-fail unless the dump holds exactly the requested ``frames``: each frame's rows
    (``seg``/``f`` resolving to that frame) followed by ONE ``_frame`` marker whose ``n`` equals
    the rows before it, every requested frame marked once, no other frame, no trailing rows."""
    pending: list[int] = []
    seen: set[int] = set()
    for k, ln in enumerate(blob.decode("utf-8").splitlines(), 1):
        if not ln.strip():
            continue
        r = json.loads(ln)
        if "_frame" in r:
            g = int(r["_frame"])
            if g in seen:
                raise SystemExit(f"line {k}: frame {g} marked twice")
            if int(r.get("n", -1)) != len(pending):
                raise SystemExit(
                    f"line {k}: frame {g} marker says {r.get('n')} rows, {len(pending)} precede it"
                )
            if any(p != g for p in pending):
                raise SystemExit(
                    f"line {k}: rows of another frame precede frame {g}'s marker"
                )
            seen.add(g)
            pending = []
            continue
        if lengths is not None and not 0 <= int(r.get("f", -1)) < lengths.get(
            r.get("seg"), 0
        ):
            # a local index past its segment would alias a frame of the next one
            raise SystemExit(
                f"line {k}: frame {r.get('f')} is outside segment {r.get('seg')}"
            )
        if r.get("seg") not in offsets:
            raise SystemExit(f"line {k}: segment {r.get('seg')!r} is not in this game")
        pending.append(offsets[r["seg"]] + int(r["f"]))
    if pending:
        raise SystemExit(f"{len(pending)} trailing rows with no marker")
    want = set(frames)
    if seen != want:
        raise SystemExit(
            f"markers {len(seen)} != requested {len(want)} "
            f"(missing {len(want - seen)}, extra {len(seen - want)})"
        )


def _finish_proposals(
    out: Path,
    meta_path: Path,
    meta: dict,
    frames,
    offsets: dict[str, int],
    lengths: dict[str, int] | None = None,
) -> None:
    """Completion record, written last and atomically; consumers require ``complete``. Checks
    the dump row by row (``check_proposal_rows``) on the same bytes it hashes."""
    blob = out.read_bytes()
    try:
        check_proposal_rows(blob, frames, offsets, lengths)
    except SystemExit as e:
        raise SystemExit(f"{out}: {e}") from None
    meta |= {"complete": True, "jsonl_sha256": hashlib.sha256(blob).hexdigest()}
    tmp = meta_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=1))
    os.replace(tmp, meta_path)


def active_grid(
    gj: dict, stride: int, ko_guard_s: float, anchor: str = "kickoff"
) -> list[int]:
    """``propose --frames active --stride N`` frames (no bursts, no cap): every Nth frame of
    the in-play halves, past each kickoff guard. The replay checks dumps against this.

    ``anchor`` sets the stride's phase in each half: ``kickoff`` starts at the guarded kickoff;
    ``segment`` keeps the phase of the half's clip, which starts at the first frame of the
    segment holding the (unguarded) kickoff -- the frames ``ball_detect`` samples on a gate
    clip (clip frame index % N == 0, ``render_gate half-clips``), from the kickoff on.

    ``clip`` is every frame ``ball_detect`` samples on each half's gate clip: the whole clip
    (the segments overlapping the half's in-play range, from the first one's first frame to the
    last one's last), pre-kickoff and post-whistle frames included, so a replay feeds
    ball_select and plan_camera what the live chain feeds them (round-8 review 2). It takes no
    kickoff guard. A frame in both halves' clips appears once."""
    if anchor not in ("kickoff", "segment", "clip"):
        raise SystemExit(f"--grid-anchor {anchor!r}: kickoff, segment or clip")
    if anchor == "clip":
        if ko_guard_s:
            raise SystemExit(
                "--grid-anchor clip takes no kickoff guard (--ko-guard-s 0)"
            )
        segs = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
        got: set[int] = set()
        for lo, hi in in_play_ranges(gj, 0.0):
            over = [
                s
                for s in segs
                if int(s["global_offset"]) <= hi
                and int(s["global_offset"]) + int(s["frames"]) - 1 >= lo
            ]
            if not over:
                raise SystemExit(f"a half {lo}..{hi} lies in no segment")
            off = int(over[0]["global_offset"])
            got.update(range(off, off + sum(int(s["frames"]) for s in over), stride))
        return sorted(got)
    out: list[int] = []
    starts = [lo for lo, _ in in_play_ranges(gj, 0.0)]
    for (lo, hi), lo0 in zip(in_play_ranges(gj, ko_guard_s), starts, strict=True):
        if anchor == "segment":
            off = max(
                int(s["global_offset"])
                for s in gj["segments"]
                if int(s["global_offset"]) <= lo0
            )
            lo += (off - lo) % stride
        half = range(lo, hi + 1, stride)
        if not half:
            # a human-marked half with no frame (it ends inside the kickoff guard): a dump of
            # the other half alone is not a whole-game dump
            raise SystemExit(f"a half {lo0}..{hi} has no frame past the kickoff guard")
        out += half
    return out


def load_props(path: Path, offsets: dict[str, int], field: str = "conf"):
    """``({g: [(x, y, score)]}, {g processed})`` — frames with no rows still count as processed.
    ``field`` picks the score column (``conf``, or ``k`` = labeler agreement in an ensemble
    file, tie-broken by conf); rows are returned best-first."""
    props: dict[int, list] = {}
    seen: set[int] = set()
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if "_frame" in r:
            seen.add(int(r["_frame"]))
            continue
        if r["seg"] in offsets:
            props.setdefault(offsets[r["seg"]] + int(r["f"]), []).append(
                (
                    float(r["x"]),
                    float(r["y"]),
                    float(r[field])
                    + (1e-3 * float(r["conf"]) if field != "conf" else 0),
                )
            )
    for rows in props.values():
        rows.sort(key=lambda c: -c[2])
    return props, seen


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------


def score(props, seen, balls, novis, edges, radii, floors) -> dict:
    res: dict = {}
    for fl in floors:
        for r in radii:
            key = f"conf>={fl}@R{r:g}px"
            row = {b: {"n": 0, "hit": 0, "top1": 0} for b in BANDS}
            tp = fp = 0
            for g, gt in balls.items():
                if g not in seen:
                    continue
                band = depth_band(gt, edges)
                cs = [c for c in props.get(g, []) if c[2] >= fl]
                row[band]["n"] += 1
                near = [c for c in cs if math.hypot(c[0] - gt[0], c[1] - gt[1]) <= r]
                row[band]["hit"] += bool(near)
                if cs and math.hypot(cs[0][0] - gt[0], cs[0][1] - gt[1]) <= r:
                    row[band]["top1"] += 1
                tp += bool(near)
                fp += len(cs) - len(near)
            nv_fp = sum(
                len([c for c in props.get(g, []) if c[2] >= fl])
                for g in novis
                if g in seen
            )
            n_all = sum(row[b]["n"] for b in BANDS)
            out = {
                b: {
                    "n": row[b]["n"],
                    "recall": round(row[b]["hit"] / row[b]["n"], 3)
                    if row[b]["n"]
                    else None,
                    "top1": round(row[b]["top1"] / row[b]["n"], 3)
                    if row[b]["n"]
                    else None,
                }
                for b in BANDS
            }
            out["all"] = {
                "n": n_all,
                "recall": round(sum(row[b]["hit"] for b in BANDS) / n_all, 3)
                if n_all
                else None,
                "top1": round(sum(row[b]["top1"] for b in BANDS) / n_all, 3)
                if n_all
                else None,
                "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                "fp_per_frame": round(fp / n_all, 2) if n_all else None,
                "fp_per_novis_frame": round(nv_fp / max(1, len(novis & seen)), 2),
            }
            res[key] = out
    return res


def cmd_score(a) -> None:
    game_dir = Path(a.game_dir)
    gj = load_game(game_dir)
    offs = dd.seg_offsets(gj["segments"])
    balls, novis = human_gt(game_dir, offs)
    props, seen = load_props(Path(a.props), offs, a.field)
    edges = dd.field_edges(gj["field_polygon"])
    res = {
        "game_id": gj["game_id"],
        "props": str(a.props),
        "field": a.field,
        "frames_scored": len(seen & (set(balls) | novis)),
        "scores": score(props, seen, balls, novis, edges, a.radii, a.floors),
    }
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)


# ---------------------------------------------------------------------------
# clicks
# ---------------------------------------------------------------------------


def runs_from_track(
    track: dict[int, tuple[float, float]], max_gap: int, max_jump: float
):
    """Split a detection-backed track into runs: a new run starts after a frame gap > ``max_gap``
    or a jump > ``max_jump`` px between consecutive kept frames."""
    runs: list[list[int]] = []
    prev = None
    for g in sorted(track):
        if (
            prev is None
            or g - prev > max_gap
            or math.hypot(track[g][0] - track[prev][0], track[g][1] - track[prev][1])
            > max_jump
        ):
            runs.append([])
        runs[-1].append(g)
        prev = g
    return runs


def simulate_clicks(track, balls, ranges, *, stride, radius, max_gap, max_jump) -> dict:
    """One person confirms or rejects each run (1 click); each GT ball no confirmed run covers
    within ``radius`` px at the nearest tracked frame (<= ``stride`` away) costs one seed click.

    A run with GT inside it is judged by the oracle (confirmed if >= 70 % of its GT frames sit
    within ``radius``); a run with no GT is extrapolated at the measured confirm rate. Returns
    clicks and confirmed label counts, for the active-play span only."""
    runs = runs_from_track(track, max_gap, max_jump)
    tk = np.asarray(sorted(track), int)
    judged = confirmed = 0
    conf_runs: list[list[int]] = []
    unjudged: list[list[int]] = []
    for run in runs:
        lo, hi = run[0] - stride, run[-1] + stride
        gts = [g for g in balls if lo <= g <= hi]
        if not gts:
            unjudged.append(run)
            continue
        judged += 1
        ok = 0
        for g in gts:
            j = int(np.argmin(np.abs(tk - g)))
            n = int(tk[j])
            if (
                abs(n - g) <= stride
                and math.hypot(track[n][0] - balls[g][0], track[n][1] - balls[g][1])
                <= radius
            ):
                ok += 1
        if ok >= 0.7 * len(gts):
            confirmed += 1
            conf_runs.append(run)
    rate = confirmed / judged if judged else 0.0
    covered = set()
    for run in conf_runs:
        covered.update(g for g in balls if run[0] - stride <= g <= run[-1] + stride)
    seeds = len(balls) - len(covered)
    labels_judged = sum(len(r) for r in conf_runs)
    labels_extrap = rate * sum(len(r) for r in unjudged)
    active = sum(hi - lo + 1 for lo, hi in ranges)
    return {
        "runs": len(runs),
        "runs_judged": judged,
        "confirm_rate": round(rate, 3),
        "gt_balls": len(balls),
        "gt_covered_by_confirmed_runs": len(covered),
        "seed_clicks_on_gt": seeds,
        "confirm_clicks": len(runs),
        "confirmed_labels_judged": labels_judged,
        "confirmed_labels_extrapolated": int(labels_judged + labels_extrap),
        "active_frames": active,
        "label_frames_possible": active // stride,
    }


def cmd_clicks(a) -> None:
    game_dir = Path(a.game_dir)
    gj = load_game(game_dir)
    segs = gj["segments"]
    offs = dd.seg_offsets(segs)
    balls, novis = human_gt(game_dir, offs)
    ranges = dd.active_play_ranges(segs, gj.get("game_state"))
    inside = lambda g: any(lo <= g <= hi for lo, hi in ranges)  # noqa: E731
    balls = {g: xy for g, xy in balls.items() if inside(g)}
    props, seen = load_props(Path(a.props), offs)
    dets = {g: props.get(g, []) for g in seen}
    track = dd.reference_model_track(
        dets, gj["field_polygon"], conf_floor=a.floor, backing_px=a.backing_px
    )
    res = {
        "game_id": gj["game_id"],
        "props": a.props,
        "proposal_frames": len(seen),
        "track_frames": len(track),
        "sim": simulate_clicks(
            track,
            balls,
            ranges,
            stride=a.stride,
            radius=a.radius,
            max_gap=a.max_gap,
            max_jump=a.max_jump,
        ),
    }
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)


# ---------------------------------------------------------------------------
# ensemble
# ---------------------------------------------------------------------------


def ensemble_frame(per_labeler: list[list[tuple]], radius: float, top_k: int):
    """Cluster candidates across labelers (greedy, best first). A cluster scores ``k`` = number of
    distinct labelers that fired there and ``conf`` = their mean confidence over ALL labelers (a
    silent labeler counts 0), so agreement is the confidence signal. Returns ``(x, y, k, conf)``."""
    flat = [(x, y, c, i) for i, rows in enumerate(per_labeler) for x, y, c in rows]
    flat.sort(key=lambda r: -r[2])
    clusters: list[dict] = []
    for x, y, c, i in flat:
        for cl in clusters:
            if (x - cl["x"]) ** 2 + (y - cl["y"]) ** 2 <= radius * radius:
                cl["best"][i] = max(cl["best"].get(i, 0.0), c)
                break
        else:
            clusters.append({"x": x, "y": y, "best": {i: c}})
    n = len(per_labeler)
    rows = [
        (cl["x"], cl["y"], len(cl["best"]), sum(cl["best"].values()) / n)
        for cl in clusters
    ]
    rows.sort(key=lambda r: (-r[2], -r[3]))
    return rows[:top_k]


def cmd_ensemble(a) -> None:
    gj = load_game(Path(a.game_dir))
    offs = dd.seg_offsets(gj["segments"])
    inv = sorted((o, s) for s, o in offs.items())
    per, seens = [], []
    for p in a.props:
        props, seen = load_props(Path(p), offs)
        per.append(props)
        seens.append(seen)
    common = set.intersection(*seens)
    with Path(a.out).open("w") as fh:
        for g in sorted(common):
            i = max(k for k in range(len(inv)) if inv[k][0] <= g)
            seg, f = inv[i][1], g - inv[i][0]
            for x, y, k, c in ensemble_frame(
                [props.get(g, []) for props in per], a.radius, a.top_k
            ):
                fh.write(
                    json.dumps(
                        {
                            "seg": seg,
                            "f": f,
                            "x": round(x, 1),
                            "y": round(y, 1),
                            "conf": round(c, 4),
                            "k": k,
                        }
                    )
                    + "\n"
                )
            fh.write(json.dumps({"_frame": g}) + "\n")
    print(
        f"ensemble of {len(per)} labelers over {len(common)} common frames -> {a.out}"
    )


# ---------------------------------------------------------------------------
# propagate (SAM 2)
# ---------------------------------------------------------------------------


def cmd_propagate(a) -> None:
    """How far does one seed click carry? Seed SAM 2 with a human GT ball (= one click), propagate
    forward through the full-rate frames of a crop window, and score the mask centre at every later
    GT frame in the window, by horizon and depth band. Seeds: random GT frames in active play."""
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import cv2  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from sam2.build_sam import build_sam2_video_predictor_hf  # noqa: PLC0415

    from training.data_prep.segment_decode import (
        iter_frames_from_segments,  # noqa: PLC0415
    )

    game_dir = Path(a.game_dir)
    gj = load_game(game_dir)
    segs = gj["segments"]
    offs = dd.seg_offsets(segs)
    balls, _ = human_gt(game_dir, offs)
    ranges = dd.active_play_ranges(segs, gj.get("game_state"))
    edges = dd.field_edges(gj["field_polygon"])
    # seeds need later GT inside the window, or they measure nothing
    gks = sorted(
        g
        for g in balls
        if any(lo <= g <= hi - a.window for lo, hi in ranges)
        and any(g < h <= g + a.window for h in balls)
    )
    rng = np.random.default_rng(0)
    seeds = sorted(rng.choice(gks, min(a.seeds, len(gks)), replace=False).tolist())
    pred = build_sam2_video_predictor_hf(a.model, device="cuda")
    half = a.crop // 2
    w, h = int(segs[0]["w"]), int(segs[0]["h"])
    results: list[dict] = []
    tmp = Path(tempfile.mkdtemp(dir=a.tmp))
    try:
        for g0 in seeds:
            sx, sy = balls[g0]
            x0 = int(min(max(0, sx - half), w - a.crop))
            y0 = int(min(max(0, sy - half), h - a.crop))
            want = list(range(g0, g0 + a.window + 1))
            for p in tmp.glob("*.jpg"):
                p.unlink()
            got = 0
            for g, bgr in iter_frames_from_segments(
                game_dir,
                segs,
                want,
                gj.get("video_rotation", 0),
                hwaccel=True,
                strict=True,
            ):
                crop = bgr[y0 : y0 + a.crop, x0 : x0 + a.crop]
                cv2.imwrite(
                    str(tmp / f"{g - g0:05d}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]
                )
                got += 1
            if got < len(want):
                continue
            cent: dict[int, tuple | None] = {}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                st = pred.init_state(video_path=str(tmp))
                pred.add_new_points_or_box(
                    st, frame_idx=0, obj_id=1, points=[[sx - x0, sy - y0]], labels=[1]
                )
                for fi, _ids, logits in pred.propagate_in_video(st):
                    m = (logits[0, 0] > 0).float().cpu().numpy()
                    ys, xs = np.nonzero(m)
                    cent[fi] = (x0 + xs.mean(), y0 + ys.mean()) if len(xs) else None
                pred.reset_state(st)
            n0 = len(results)
            for g in want[1:]:
                if g not in balls:
                    continue
                c = cent.get(g - g0)
                err = (
                    None
                    if c is None
                    else math.hypot(c[0] - balls[g][0], c[1] - balls[g][1])
                )
                results.append(
                    {
                        "seed": g0,
                        "dt": g - g0,
                        "band": depth_band(balls[g], edges),
                        "err": None if err is None else round(err, 1),
                    }
                )
            print(f"  seed {g0}: {len(results) - n0} GT checks", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    summ: dict = {}
    for lo, hi in ((1, 8), (9, 16), (17, 32), (33, 64), (65, 10**6)):
        for band in (*BANDS, "all"):
            rs = [
                r for r in results if lo <= r["dt"] <= hi and band in ("all", r["band"])
            ]
            if rs:
                hit = sum(r["err"] is not None and r["err"] <= a.radius for r in rs)
                summ[f"dt{lo}-{hi}/{band}"] = {
                    "n": len(rs),
                    "hit": round(hit / len(rs), 3),
                    "lost": round(sum(r["err"] is None for r in rs) / len(rs), 3),
                }
    res = {
        "game_id": gj["game_id"],
        "seeds": len(seeds),
        "radius": a.radius,
        "window": a.window,
        "crop": a.crop,
        "summary": summ,
        "rows": results,
    }
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res))


# ---------------------------------------------------------------------------
# aim (evaluation only: camera-aim agreement with the reference render)
# ---------------------------------------------------------------------------


def load_aim(path: Path) -> dict[int, tuple[float, float]]:
    """``{combined-video frame: (x, y)}`` from a reference ``autocam_aim.jsonl`` (rows ``{f, xy}``;
    header rows without ``f`` are skipped)."""
    aim: dict[int, tuple[float, float]] = {}
    for ln in path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        if not ln.startswith("{"):  # the sidecar interleaves raw console lines
            continue
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if "f" in r and r.get("xy"):
            aim[int(r["f"])] = (float(r["xy"][0]), float(r["xy"][1]))
    return aim


def aim_offset(aim, balls, lags=range(-40, 41)) -> tuple[int, float]:
    """Lag (frames) maximizing corr(aim.x[g + lag], GT.x[g]) — the time-alignment check."""
    best = (0, -2.0)
    for lag in lags:
        pairs = [(aim[g + lag][0], xy[0]) for g, xy in balls.items() if g + lag in aim]
        if len(pairs) < 20:
            continue
        a_, b_ = np.asarray(pairs).T
        r = float(np.corrcoef(a_, b_)[0, 1])
        if r > best[1]:
            best = (lag, r)
    return best


def in_view(cx, cy, x, y, half_w=1200.0, half_h=500.0) -> bool:
    return ((x - cx) / half_w) ** 2 + ((y - cy) / half_h) ** 2 <= 1.0


def cmd_aim(a) -> None:
    """For each candidate dump (``eval_detector --dump-cands``): the generic tracker (no learned
    selector) -> planner -> per-frame camera centre, compared on the SAME frames with the reference
    render's camera aim: centre agreement (|dx| <= 600 px, median |dx|) and, for both cameras,
    the fraction of human GT balls inside the nominal 1200x500 view. Active play only."""
    import pickle  # noqa: PLC0415

    from training.world_model.geometry import build_field_geometry  # noqa: PLC0415
    from training.world_model.reranker import track_ball  # noqa: PLC0415
    from training.world_model.tbd import Candidate  # noqa: PLC0415
    from video_grouper.inference.camera_planner import (  # noqa: PLC0415
        plan_camera,
        upsample_track,
    )

    game_dir = Path(a.game_dir)
    gj = load_game(game_dir)
    segs = gj["segments"]
    offs = dd.seg_offsets(segs)
    balls, _ = human_gt(game_dir, offs)
    ranges = dd.active_play_ranges(segs, gj.get("game_state"))
    if not ranges:
        raise SystemExit(
            "no game_state halves: refusing (warm-up/half-time must be excluded)"
        )

    def active(g):
        return any(lo <= g <= hi for lo, hi in ranges)

    aim = load_aim(game_dir / "autocam_aim.jsonl")
    lag, corr = aim_offset(aim, {g: xy for g, xy in balls.items() if active(g)})
    print(
        f"aim time alignment: best lag {lag:+d} frames, corr(aim.x, GT.x) = {corr:.3f}"
    )
    poly = np.asarray(gj["field_polygon"], float)
    geom = build_field_geometry(poly)
    src_w, src_h = int(segs[0]["w"]), int(segs[0]["h"])
    out: dict = {
        "game_id": gj["game_id"],
        "aim_lag": lag,
        "aim_corr": round(corr, 3),
        "aim_shift_used": a.aim_shift,
    }
    for name, dump_path in zip(a.names, a.dumps, strict=False):
        d = pickle.loads(Path(dump_path).read_bytes())
        ef = [int(g) for g in d["ef"]]
        frames = [
            [Candidate(x=c[0], y=c[1], score=c[2]) for c in d["cands"][g]] for g in ef
        ]
        track = track_ball(frames, geom, frame_gaps=d["gaps"])
        g0, g1 = ef[0], ef[-1] + 1
        traj = upsample_track(track, ef, g0, g1)
        depth = [
            None if p is None else dd.curve_depth(p[0], p[1], *dd.field_edges(poly))
            for p in traj
        ]
        plan = plan_camera(traj, src_w=src_w, src_h=src_h, depth01=depth)
        dx, gt_ours, gt_ref = [], [], []
        for g in range(g0, g1):
            if not active(g) or g + a.aim_shift not in aim:
                continue
            cx, cy, _ = plan[g - g0]
            ax, ay = aim[g + a.aim_shift]
            dx.append(abs(cx - ax))
            if g in balls:
                bx, by = balls[g]
                gt_ours.append(in_view(cx, cy, bx, by))
                gt_ref.append(in_view(ax, ay, bx, by))
        dx = np.asarray(dx)
        out[name] = {
            "frames": len(dx),
            "agree@600px": round(float((dx <= 600).mean()), 3) if len(dx) else None,
            "median_abs_dx": round(float(np.median(dx)), 1) if len(dx) else None,
            "gt_balls": len(gt_ours),
            "gt_in_view_ours": round(float(np.mean(gt_ours)), 3) if gt_ours else None,
            "gt_in_view_reference": round(float(np.mean(gt_ref)), 3)
            if gt_ref
            else None,
        }
        print(name, json.dumps(out[name]), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------------------
# link: cascade burst proposals -> per-frame clean ball labels (one burst at a time)
# ---------------------------------------------------------------------------


def _verified_rows(path: Path | bytes, offsets: dict[str, int], min_k: int):
    """``({g: [(x, y, score, k)]}, sorted processed frames)`` from a cascade file. Only rows the
    verifiers scored are used (score = mean over proposer + both verifiers, a silent one = 0, so
    every row is on the same scale); rows below ``min_k`` agreement are dropped."""
    rows: dict[int, list] = {}
    seen: list[int] = []
    text = path.decode("utf-8") if isinstance(path, bytes) else path.read_text()
    for ln in text.splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if "_frame" in r:
            seen.append(int(r["_frame"]))
            continue
        v = r.get("v")
        if not v or r["seg"] not in offsets or int(r.get("k", 1)) < min_k:
            continue
        s = (float(r["conf"]) + sum(float(c) for c in v.values())) / (1 + len(v))
        rows.setdefault(offsets[r["seg"]] + int(r["f"]), []).append(
            (float(r["x"]), float(r["y"]), s, int(r["k"]))
        )
    return rows, sorted(set(seen))


def in_play_ranges(gj: dict, ko_guard_s: float) -> list[tuple[int, int]]:
    """Global-frame in-play windows: the human-set ``first_half``/``second_half`` from
    ``game.json`` ``game_state``, each starting ``ko_guard_s`` after its kickoff boundary (the
    ball waits on the centre spot before the kick: a dead ball, not play). Refuses a game whose
    halves are missing or not human-set -- warm-up/halftime/post-game must be excluded, and only
    a person's phase marks are trusted for that."""
    halves = [
        p
        for p in gj.get("game_state") or []
        if p.get("phase") in ("first_half", "second_half")
    ]
    if sorted(p.get("phase") for p in halves) != ["first_half", "second_half"] or any(
        p.get("source") != "human" for p in halves
    ):  # exactly one of each: two first_half records would collapse to one half
        raise SystemExit(
            f"{gj['game_id']}: halves not human-set "
            f"({[(p.get('phase'), p.get('source')) for p in halves]}); refusing"
        )
    fps = float(gj.get("fps") or 20.0)
    guard = int(round(ko_guard_s * fps))
    ranges = dd.active_play_ranges(gj["segments"], halves)
    if len(ranges) != 2:
        # a half whose start or end names a segment not in this game is dropped by the
        # resolver; losing a half silently is not allowed
        raise SystemExit(
            f"{gj['game_id']}: {len(ranges)} of the 2 human-set halves resolve to frames "
            "(a phase names a segment not in this game?); refusing"
        )
    return [(lo + guard, hi) for lo, hi in ranges]


def filter_in_play(
    rows: dict, frames: list[int], ranges
) -> tuple[dict, list[int], int]:
    """Keep only frames (and their rows) inside ``ranges``; returns the dropped-frame count."""
    keep = [g for g in frames if any(lo <= g <= hi for lo, hi in ranges)]
    ks = set(keep)
    return {g: v for g, v in rows.items() if g in ks}, keep, len(frames) - len(keep)


def _bursts(frames: list[int], max_gap: int) -> list[list[int]]:
    out: list[list[int]] = []
    for g in frames:
        if out and g - out[-1][-1] <= max_gap:
            out[-1].append(g)
        else:
            out.append([g])
    return out


def link_bursts(
    rows: dict[int, list],
    frames: list[int],
    geom,
    *,
    max_gap: int = 8,
    min_backed: int = 5,
    static_px: float = 6.0,
    infield_margin: float = 50.0,
    min_moving_frac: float = 0.0,
    move_px: float = 2.0,
) -> tuple[dict[int, tuple[float, float, float]], dict]:
    """Per burst: in-field gate -> the tracker's context selection (``rerank``: static-persistence
    + meters-smooth Viterbi, real frame gaps, NO smoothing across bursts) -> accept the chain only
    if ``min_backed`` frames carry a selected detection and it MOVES (max spread > ``static_px``;
    a still chain is a painted spot / cone / parked ball, not play). Labels are the selected
    detections themselves (never a smoothed position). Returns ``({g: (x, y, score)}, stats)``."""
    from training.world_model.tbd import Candidate  # noqa: PLC0415
    from video_grouper.inference.ball_tracker import rerank  # noqa: PLC0415

    out: dict[int, tuple[float, float, float]] = {}
    st = {"bursts": 0, "accepted": 0, "short": 0, "static": 0, "offfield_rows": 0}
    for b in _bursts(frames, max_gap):
        st["bursts"] += 1
        cand_frames = []
        for g in b:
            keep = []
            for x, y, s, _k in rows.get(g, []):
                if bool(
                    geom.is_in_support(
                        np.asarray([(x, y)], float), margin_px=infield_margin
                    )[0]
                ):
                    keep.append(Candidate(x=x, y=y, score=max(s, 1e-3)))
                else:
                    st["offfield_rows"] += 1
            cand_frames.append(keep)
        gaps = [4] + [b[i] - b[i - 1] for i in range(1, len(b))]
        sel = rerank(cand_frames, geom, frame_gaps=gaps) if any(cand_frames) else {}
        picks = {}
        for i, g in enumerate(b):
            if i not in sel:
                continue
            sx, sy = sel[i]
            near = [
                c
                for c in cand_frames[i]
                if (c.x - sx) ** 2 + (c.y - sy) ** 2
                <= 4.0  # selected = a real detection
            ]
            if near:
                c = max(near, key=lambda c: c.score)
                picks[g] = (c.x, c.y, c.score)
        if len(picks) < min_backed:
            st["short"] += 1
            continue
        xy = np.asarray([picks[g][:2] for g in sorted(picks)], float)
        if float(np.max(np.ptp(xy, axis=0))) <= static_px:
            st["static"] += 1
            continue
        # a chain that sits still and then jumps (two parked objects) passes the spread test:
        # require most frame-to-frame steps to move
        steps = np.hypot(*np.diff(xy, axis=0).T)
        if min_moving_frac > 0 and float(np.mean(steps > move_px)) < min_moving_frac:
            st["static"] += 1
            continue
        st["accepted"] += 1
        out.update(picks)
    return out, st


def apply_verdicts(
    labels: dict,
    set_dirs: list[Path],
    gj: dict,
    human_frames: set[int],
    excl: dd.TargetExclusions | None = None,
):
    """Fold a person's review (one or more ``review-set`` dirs) into linked labels. Every
    label must have been reviewed: each queued frame needs a verdict, and a label survives only
    where the person accepted the hint or clicked the ball (``ball``: their x/y, conf 1.0, src
    ``human``). "No game ball", out of play, obscured and decoy-only verdicts remove it. Frames
    covered by the game's own human GT get no label here (the dataset builder reads that GT).
    Hard-fails if any label was never reviewed, a queued frame has no verdict, or a reviewed
    frame is not produced by this run: no machine label reaches training unseen.

    A review set holds only a person's verdicts. A row that is not (``source`` other than
    ``human``, or none) stops the run rather than being dropped: in a set made for review it
    means the set itself is wrong (DECISIONS 2026-12-05 (g), overnight decisions).
    """
    excl = excl if excl is not None else dd.default_exclusions()
    queued: set[int] = set()
    verdict: dict[int, dict] = {}
    set_of: dict[int, str] = {}
    withdrawn: set[int] = (
        set()
    )  # verdicts the exclusion list removes: no label, not unreviewed
    set_sha: dict[str, str] = {}
    for sd in set_dirs:
        mb = (
            sd / "manifest.json"
        ).read_bytes()  # each file read once: hashed and parsed
        m = json.loads(mb)
        if m["game_id"] != gj["game_id"]:
            raise SystemExit(f"{sd.name}: verdicts are for {m['game_id']}")
        q = {int(f["frame_idx"]) for f in m["frames"]}
        lp = sd / "labels.json"
        lb = lp.read_bytes() if lp.exists() else b"[]"
        set_sha[m.get("set", sd.name)] = review_set_sha(mb, lb)
        rows = json.loads(lb)
        if other := [r for r in rows if r.get("source") != "human"]:
            raise SystemExit(
                f"{sd.name}: {len(other)} verdict row(s) are not a person's (source "
                f"{other[0].get('source')!r}, frame_idx {other[0].get('frame_idx')}); "
                "refusing to write them as src human"
            )
        # the set's game, resolved from its clip, must be the manifest's and this run's
        ident = excl.set_identity(sd, m)
        if ident[1] != gj["game_id"]:
            raise SystemExit(
                f"{sd.name}: its clip is of {ident[1]}, not {gj['game_id']}"
            )
        fr = [dd.frame_of(r, sd.name) for r in rows]
        if len(fr) != len(set(fr)):
            raise SystemExit(f"{sd.name}: a frame has two verdicts")
        if stray := sorted(set(fr) - q):
            raise SystemExit(
                f"{sd.name}: {len(stray)} verdicts for frames it never queued"
            )
        # a listed verdict (by point or by time) copied into this set is not a verdict here
        kept = excl.filter_set_clicks(*ident, rows, dd.set_frame_map(m))
        withdrawn |= {int(r["frame_idx"]) for r in rows if r not in kept}
        v = {int(r["frame_idx"]): r for r in rows}
        if missing := sorted(q - set(v)):
            raise SystemExit(f"{sd.name}: {len(missing)} queued frames have no verdict")
        if dup := sorted(q & queued):
            raise SystemExit(f"{sd.name}: {len(dup)} frames reviewed in two sets")
        queued |= q
        verdict |= {g: v[g] for g in q}
        set_of |= dict.fromkeys(q, m.get("set", sd.name))
    if extra := sorted(queued - set(labels)):
        raise SystemExit(
            f"{len(extra)} reviewed frames not produced by this link run "
            f"(parameters differ from the review sets?) e.g. {extra[:3]}"
        )
    unreviewed = sorted(g for g in labels if g not in queued and g not in human_frames)
    if unreviewed:
        raise SystemExit(
            f"{gj['game_id']}: {len(unreviewed)} labels were never reviewed "
            f"e.g. {unreviewed[:3]}; refusing to train on unreviewed machine labels"
        )
    out, src, st = {}, {}, Counter()
    for g in labels:
        if g not in queued:  # human GT frame
            st["human_gt_frame"] += 1
            continue
        r = verdict[g]
        if g in withdrawn:
            st["verdict_excluded"] += 1
            continue
        if r["action"] == "ball" and r.get("x") is not None:
            if not dd._is_iso_time(r.get("submitted_at")):
                raise SystemExit(
                    f"{set_of[g]} frame {g}: the ball verdict has no submitted_at; "
                    "refusing a label with no recorded verdict"
                )
            out[g] = (float(r["x"]), float(r["y"]), 1.0)
            src[g] = {"set": set_of[g], "ts": r["submitted_at"]}
            st["verdict_ball"] += 1
        else:
            st[f"verdict_drop_{r['action']}"] += 1
    return out, src, dict(st) | {"review_set_sha256": set_sha}


def review_set_sha(manifest_bytes: bytes, labels_bytes: bytes) -> str:
    """One sha256 for a review set: its manifest and its verdicts."""
    h = hashlib.sha256(manifest_bytes)
    h.update(b"\0")
    h.update(labels_bytes)
    return h.hexdigest()


def cmd_link(a) -> None:
    """Cascade burst proposals -> clean per-frame labels (``{seg,f,x,y,conf}``, the
    ``build_reference_label_dataset --detections-dir --direct-labels`` schema)."""
    from training.world_model.geometry import build_field_geometry  # noqa: PLC0415

    game_dir = Path(a.game_dir)
    gj = load_game(game_dir)
    segs = gj["segments"]
    offs = dd.seg_offsets(segs)
    inv = sorted((int(s["global_offset"]), s["seg"]) for s in segs)
    geom = build_field_geometry(np.asarray(gj["field_polygon"], float))
    if not geom.valid:
        raise SystemExit(f"{gj['game_id']}: invalid field geometry")
    if a.verdicts and not (a.expect_props_sha and a.expect_set_sha):
        raise SystemExit(
            "--verdicts needs --expect-props-sha and --expect-set-sha (the audit's)"
        )
    if (a.expect_props_sha or a.expect_set_sha) and not a.verdicts:
        raise SystemExit("--expect-props-sha / --expect-set-sha without --verdicts")
    for kv in a.expect_set_sha or []:
        if not re.fullmatch(r"[^=]+=[0-9a-f]{64}", kv):
            raise SystemExit(f"--expect-set-sha {kv!r}: expected SET=<64 hex>")
    pb = Path(a.props).read_bytes()  # read once: hashed and parsed
    props_sha = hashlib.sha256(pb).hexdigest()
    if a.expect_props_sha and props_sha != a.expect_props_sha:
        raise SystemExit(
            f"{a.props}: sha256 {props_sha[:16]} is not the audited proposals"
        )
    rows, frames = _verified_rows(pb, offs, a.min_k)
    kw = {
        "min_backed": a.min_backed,
        "static_px": a.static_px,
        "min_moving_frac": a.min_moving_frac,
    }
    all_labels, _ = link_bursts(rows, frames, geom, **kw)
    rows, frames, dropped = filter_in_play(
        rows, frames, in_play_ranges(gj, a.ko_guard_s)
    )
    labels, st = link_bursts(rows, frames, geom, **kw)
    st = st | {
        "ko_guard_frames": dropped,
        "ko_guard_labels": len(all_labels) - len(labels),
    }
    # rows without a person's verdict are written as src "auto" with no verdict: every target
    # builder refuses them (dd.load_confirmed_labels); they are for review-set, not training
    src: dict = dict.fromkeys(labels)
    if a.verdicts:
        excl = dd.TargetExclusions()
        balls, novis = human_gt(game_dir, offs, excl)
        # a listed frame (or a frame of a copy of a listed verdict) carries no label: drop it
        # before the review check, since a set made before the list skipped it as human
        listed = excl.listed_frames(offs)
        st = st | {"listed_frame_labels": sum(g in listed for g in labels)}
        labels = {g: v for g, v in labels.items() if g not in listed}
        labels, src, vst = apply_verdicts(
            labels, [Path(d) for d in a.verdicts], gj, set(balls) | novis, excl
        )
        want = dict(kv.split("=", 1) for kv in a.expect_set_sha)
        if vst["review_set_sha256"] != want:
            raise SystemExit(
                f"review sets {vst['review_set_sha256']} are not the audited ones {want}"
            )
        st = st | vst | {"exclusions": excl.summary()}
    dst = Path(a.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    rec_path = Path(str(dst) + ".link.json")
    rec_path.unlink(missing_ok=True)  # no stale record may describe the new file
    tmp_out = dst.with_name(dst.name + ".tmp")
    with tmp_out.open("w") as fh:
        # producer record: what a --direct-labels build requires (dd.load_confirmed_labels)
        fh.write(json.dumps(dd.linked_meta(gj["game_id"], bool(a.verdicts))) + "\n")
        for g, (x, y, s) in sorted(labels.items()):
            i = max(k for k in range(len(inv)) if inv[k][0] <= g)
            fh.write(
                json.dumps(
                    {
                        "seg": inv[i][1],
                        "f": g - inv[i][0],
                        "x": round(x, 1),
                        "y": round(y, 1),
                        "conf": round(s, 4),
                        "src": "human" if src[g] else "auto",
                        **({"verdict": src[g]} if src[g] else {}),
                    }
                )
                + "\n"
            )
    os.replace(tmp_out, dst)
    summary = {
        "game_id": gj["game_id"],
        "labels": len(labels),
        "frames": len(frames),
    } | st
    # completion record, written last: the file, the proposals and the verdicts it came from
    rec = summary | {
        "complete": True,
        "out_sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
        "props_sha256": props_sha,
        "args": {k: v for k, v in vars(a).items() if not callable(v)},
    }
    tmp = rec_path.with_name(rec_path.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, rec_path)
    print(json.dumps(summary))


def cmd_link_score(a) -> None:
    """Post-linker label precision on bursts centred on WITHHELD human GT (``--frames gtburst``
    proposals): the linker never sees GT; every label on a frame with a human verdict is checked
    (ball within ``radius`` px = correct; a label on a not-visible frame or far from the ball =
    wrong). Sweeps min_k x min_backed x static_px."""
    from training.world_model.geometry import build_field_geometry  # noqa: PLC0415

    res = []
    for gdir, props in zip(a.game_dirs, a.props, strict=True):
        game_dir = Path(gdir)
        gj = load_game(game_dir)
        offs = dd.seg_offsets(gj["segments"])
        geom = build_field_geometry(np.asarray(gj["field_polygon"], float))
        balls, novis = human_gt(game_dir, offs)
        edges = dd.field_edges(gj["field_polygon"])
        ranges = in_play_ranges(gj, a.ko_guard_s)
        for mk in a.min_k:
            rows, frames = _verified_rows(Path(props), offs, mk)
            rows, frames, _ = filter_in_play(rows, frames, ranges)
            gt_frames = [g for g in frames if g in balls or g in novis]
            for mb in a.min_backed:
                for sp, mm in itertools.product(a.static_px, a.min_moving_frac):
                    labels, st = link_bursts(
                        rows,
                        frames,
                        geom,
                        min_backed=mb,
                        static_px=sp,
                        min_moving_frac=mm,
                    )
                    ok = bad = 0
                    band_ok: dict[str, list] = {}
                    for g in gt_frames:
                        if g not in labels:
                            continue
                        if g in balls:
                            e = math.hypot(
                                labels[g][0] - balls[g][0], labels[g][1] - balls[g][1]
                            )
                            hit = e <= a.radius
                            band_ok.setdefault(depth_band(balls[g], edges), []).append(
                                hit
                            )
                        else:
                            hit = False
                        ok += hit
                        bad += not hit
                    nball = sum(g in balls for g in gt_frames)
                    res.append(
                        {
                            "game_id": gj["game_id"],
                            "min_k": mk,
                            "min_backed": mb,
                            "static_px": sp,
                            "min_moving_frac": mm,
                            "gt_frames": len(gt_frames),
                            "labeled_gt_frames": ok + bad,
                            "precision": round(ok / (ok + bad), 3)
                            if ok + bad
                            else None,
                            "recall_ball": round(ok / nball, 3) if nball else None,
                            "precision_by_band": {
                                k: [round(float(np.mean(v)), 3), len(v)]
                                for k, v in band_ok.items()
                            },
                            "labels_per_burst": round(len(labels) / st["bursts"], 2)
                            if st["bursts"]
                            else 0,
                        }
                        | st
                    )
                    print(json.dumps(res[-1]), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


def _write_strips(
    game_dir: Path, gj: dict, out: Path, recs: list[dict], *, hwaccel: bool = True
) -> None:
    """Decode each record's frame (segments + ``video_rotation``, as the hints were made) and
    write its crop ``[crop_y0:+crop_h, crop_x0:+crop_w]`` to ``strips/<file>``. Each JPEG is
    written beside its target and swapped in, so a page being served never reads half a file."""
    import cv2  # noqa: PLC0415

    from training.data_prep.segment_decode import (
        iter_frames_from_segments,  # noqa: PLC0415
    )

    want = {r["frame_idx"]: r for r in recs}
    (out / "strips").mkdir(parents=True, exist_ok=True)
    n = 0
    for g, bgr in iter_frames_from_segments(
        game_dir,
        gj["segments"],
        sorted(want),
        gj.get("video_rotation", 0),
        hwaccel=hwaccel,
        strict=True,
    ):
        r = want[g]
        x0, y0 = r["crop_x0"], r["crop_y0"]
        crop = bgr[y0 : y0 + r["crop_h"], x0 : x0 + r["crop_w"]]
        if crop.shape[:2] != (r["crop_h"], r["crop_w"]):
            raise SystemExit(f"frame {g}: decoded {bgr.shape[:2]}, crop out of bounds")
        dst = out / "strips" / r["file"]
        tmp = dst.with_name(dst.stem + ".tmp.jpg")
        cv2.imwrite(str(tmp), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        tmp.replace(dst)
        n += 1
    if n != len(want):
        raise SystemExit(f"{out.name}: decoded {n}/{len(want)} frames")


def cmd_restrip(a) -> None:
    """Re-cut an existing review set's strips as WHOLE frames (crop origin 0,0), in place.
    Labels are stored in full-frame source pixels, so ``labels.json`` is left untouched; only
    the strips and each frame's crop fields change."""
    out = Path(a.set_dir)
    mp = out / "manifest.json"
    m = json.loads(mp.read_text())
    game_dir = Path(a.game_dir)
    gj = load_game(game_dir)
    if gj["game_id"] != m["game_id"]:
        raise SystemExit(f"{out.name}: game dir is {gj['game_id']}, not {m['game_id']}")
    w, h = int(gj["segments"][0]["w"]), int(gj["segments"][0]["h"])
    lab = out / "labels.json"
    before = lab.read_bytes() if lab.exists() else None
    for r in m["frames"]:
        r.update(crop_x0=0, crop_y0=0, crop_w=w, crop_h=h)
    _write_strips(game_dir, gj, out, m["frames"])
    m.update(crop_w=w, crop_h=h, full_frame=True, view_w=a.view_w)
    tmp = mp.with_name("manifest.tmp.json")
    tmp.write_text(json.dumps(m, indent=1))
    tmp.replace(mp)
    if (lab.read_bytes() if lab.exists() else None) != before:
        raise SystemExit(f"{out.name}: labels.json changed during restrip")
    print(json.dumps({"set": out.name, "frames": len(m["frames"]), "w": w, "h": h}))


def carry_verdicts(old_dir: Path, manifest: dict) -> list[dict]:
    """A person's verdicts from an earlier set that still apply to ``manifest``'s frames. A
    verdict carries only on an exact identity match: same game, same hint source, same ``seg``/
    ``f``, and the hint point within the exclusion list's ``match_px``. Any other frame goes back
    to unreviewed (a verdict on a different hint is not a verdict on this one)."""
    old_m = json.loads((old_dir / "manifest.json").read_text(encoding="utf-8"))
    rows = json.loads((old_dir / "labels.json").read_text(encoding="utf-8"))
    ex = dd.default_exclusions()
    rows = ex.filter_set_clicks(
        *ex.set_identity(old_dir, old_m), rows, dd.set_frame_map(old_m)
    )
    if old_m.get("game_id") != manifest["game_id"] or old_m.get(
        "hint_source"
    ) != manifest.get("hint_source"):
        print(f"carry-from {old_dir.name}: other game or hint source; nothing carried")
        return []
    tol = dd.default_exclusions().match_px
    old_f = {int(r["frame_idx"]): r for r in old_m.get("frames", [])}
    new_f = {int(r["frame_idx"]): r for r in manifest["frames"]}
    keep, back = [], 0
    for r in rows:
        g = int(r["frame_idx"])
        o, n = old_f.get(g), new_f.get(g)
        if n is None:
            continue
        if (
            o is not None
            and (o.get("seg"), o.get("f")) == (n["seg"], n["f"])
            and math.hypot(o["hint_x"] - n["hint_x"], o["hint_y"] - n["hint_y"]) <= tol
        ):
            keep.append(r)
        else:
            back += 1
    if back:
        print(
            f"carry-from {old_dir.name}: {back} verdicts on changed hints not carried"
        )
    return keep


def cmd_review_set(a) -> None:
    """Linked labels -> a set for the far-ball labeler (``annotation_server`` far-label API:
    ``<out-root>/<set>/manifest.json`` + ``strips/f<g>.jpg``). Every far-band label is queued
    for a person to confirm, correct or mark "no game ball"; ``--audit-n`` near/mid labels per
    game ride along as a cold audit of the auto-accepted bands. Frames that already carry a
    human verdict are skipped. Each strip is the whole frame by default (a wrong hint must never
    hide the real ball outside the strip); the labeler opens ``--view-w`` source px wide on the
    hint. Also reports how many far labels the field-polygon gate removed (same linker run with
    the gate off)."""
    from training.world_model.geometry import build_field_geometry  # noqa: PLC0415

    game_dir = Path(a.game_dir)
    gj = load_game(game_dir)
    segs = gj["segments"]
    offs = dd.seg_offsets(segs)
    inv = sorted((int(s["global_offset"]), s["seg"]) for s in segs)
    poly = gj["field_polygon"]
    geom = build_field_geometry(np.asarray(poly, float))
    if not geom.valid:
        raise SystemExit(f"{gj['game_id']}: invalid field geometry")
    edges = dd.field_edges(poly)
    rows, frames = _verified_rows(Path(a.props), offs, a.min_k)
    kw = {
        "min_backed": a.min_backed,
        "static_px": a.static_px,
        "min_moving_frac": a.min_moving_frac,
    }

    # what each filter removes (per band): kickoff guard, then the moving (dead-ball) test
    def _bands(lab):
        return Counter(depth_band(v[:2], edges) for v in lab.values())

    loose = {**kw, "min_moving_frac": 0.0}
    pre_guard, _ = link_bursts(rows, frames, geom, **kw)
    rows, frames, guard_frames = filter_in_play(
        rows, frames, in_play_ranges(gj, a.ko_guard_s)
    )
    no_moving, _ = link_bursts(rows, frames, geom, **loose)
    labels, st = link_bursts(rows, frames, geom, **kw)
    open_labels, _ = link_bursts(rows, frames, geom, infield_margin=1e9, **kw)
    removed = {
        "ko_guard_frames": guard_frames,
        "ko_guard_removed": dict(_bands(pre_guard) - _bands(labels)),
        "dead_ball_removed": dict(_bands(no_moving) - _bands(labels)),
    }

    def band(xy):
        return depth_band(xy, edges)

    far_on = sum(band(v[:2]) == "far" for v in labels.values())
    far_off = sum(band(v[:2]) == "far" for v in open_labels.values())
    far_off_outside = sum(
        band(v[:2]) == "far"
        and not bool(geom.is_in_support(np.asarray([v[:2]], float), margin_px=0.0)[0])
        for v in open_labels.values()
    )
    balls, novis = human_gt(game_dir, offs)
    have_human = set(balls) | novis
    by_band: dict[str, list[int]] = {b: [] for b in BANDS}
    for g, v in labels.items():
        if g not in have_human:
            by_band[band(v[:2])].append(g)
    rng = np.random.default_rng(a.seed)
    nm = sorted(by_band["mid"] + by_band["near"])
    audit = sorted(
        int(g) for g in rng.choice(nm, size=min(a.audit_n, len(nm)), replace=False)
    )
    items = sorted(by_band["far"]) + audit
    reviewed: set[int] = set()
    if a.queue == "nearmid":
        # every near/mid label a person has not judged yet (the far + audit set already has)
        for rd in a.reviewed or []:
            rm = json.loads((Path(rd) / "manifest.json").read_text())
            if rm["game_id"] != gj["game_id"]:
                raise SystemExit(f"{rd}: reviewed set is for {rm['game_id']}")
            reviewed |= {int(f["frame_idx"]) for f in rm["frames"]}
        audit = []
        items = [g for g in nm if g not in reviewed]
    w, h = int(segs[0]["w"]), int(segs[0]["h"])
    cw, ch = min(a.crop_w or w, w), min(a.crop_h or h, h)
    set_id = f"{gj['game_id']}__{a.set_tag}"
    out = Path(a.out_root) / set_id
    if (out / "labels.json").exists():
        raise SystemExit(f"{out} already has human labels; refusing to overwrite")
    if (
        out / "strips"
    ).exists():  # unlabeled earlier build of this set: replace it whole
        for p in (out / "strips").glob("f*.jpg"):
            p.unlink()
    (out / "strips").mkdir(parents=True, exist_ok=True)
    bursts = {g: b for b in _bursts(frames, 8) for g in b}
    recs = []
    for g in items:
        x, y, s = labels[g]
        x0 = int(min(max(0, round(x - cw / 2)), w - cw))
        y0 = int(min(max(0, round(y - ch / 2)), h - ch))
        ctxp = [
            {"x": labels[o][0], "y": labels[o][1], "df": o - g}
            for o in bursts.get(g, [])
            if o != g and o in labels
        ]
        i = max(k for k in range(len(inv)) if inv[k][0] <= g)
        recs.append(
            {
                "frame_idx": g,
                "file": f"f{g:06d}.jpg",
                "seg": inv[i][1],
                "f": g - inv[i][0],
                "hint_x": round(x, 1),
                "hint_y": round(y, 1),
                "seeded": True,
                "hint_conf": round(s, 4),
                "band": band((x, y)),
                "reason": "far"
                if g in by_band["far"]
                else "nearmid"
                if a.queue == "nearmid"
                else "audit",
                "crop_x0": x0,
                "crop_y0": y0,
                "crop_w": cw,
                "crop_h": ch,
                "context": ctxp,
            }
        )
    _write_strips(game_dir, gj, out, recs)
    manifest = {
        "set": set_id,
        "game_id": gj["game_id"],
        "clip": str(game_dir.resolve()),
        "frame_basis": "game.json segments global_offset + f",
        "fps": gj.get("fps"),
        "src_w": w,
        "src_h": h,
        "crop_w": cw,
        "crop_h": ch,
        "full_frame": (cw, ch) == (w, h),
        "view_w": a.view_w,
        "review_all": True,
        "criteria": f"linked open-model labels, min_k {a.min_k} min_backed {a.min_backed} "
        f"static_px {a.static_px} min_moving_frac {a.min_moving_frac}; in play only "
        f"(human halves, {a.ko_guard_s:g}s kickoff guard); "
        + (
            f"near/mid band all not yet reviewed ({len(reviewed)} reviewed frames excluded)"
            if a.queue == "nearmid"
            else f"far band all, near/mid audit {len(audit)}"
        ),
        "hint_source": "open-model cascade + burst linker (machine hint; person confirms)",
        "polygon": poly,
        "polygon_source": gj.get("field_polygon_source"),
        "priority": a.priority,
        "n_frames": len(recs),
        "frames": recs,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    # a person's earlier verdicts on frames that are still queued carry over (never re-asked)
    carried = 0
    if a.carry_from and (Path(a.carry_from) / "labels.json").exists():
        keep = carry_verdicts(Path(a.carry_from), manifest)
        if keep:
            (out / "labels.json").write_text(json.dumps(keep, indent=2))
        carried = len(keep)
    print(
        json.dumps(
            {
                "set": set_id,
                "items": len(recs),
                "far": len(by_band["far"]),
                "audit": len(audit),
                "auto_mid_near": len(nm),
                "skipped_human": sum(g in have_human for g in labels),
                "far_gate_on": far_on,
                "far_gate_off": far_off,
                "far_gate_off_outside_polygon": far_off_outside,
                "offfield_rows": st["offfield_rows"],
                "carried_over": carried,
                **removed,
            }
        )
    )


def cmd_export(a) -> None:
    """Cascade proposals -> a trainer detections file (``{seg,f,x,y,conf}``, the schema
    ``build_reference_label_dataset --detections-dir`` reads): conf = mean confidence over all labelers
    (proposer + verifiers, a silent one counts 0); rows below ``--min-k`` agreement dropped."""
    n_in = n_out = 0
    dst = Path(a.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w") as fh:
        for ln in Path(a.props).read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if "_frame" in r:
                continue
            n_in += 1
            v = r.get("v", {})
            if r.get("k", 1) < a.min_k:
                continue
            conf = (float(r["conf"]) + sum(v.values())) / (1 + len(v))
            row = {"seg": r["seg"], "f": r["f"], "x": r["x"], "y": r["y"]}
            row["conf"] = round(conf, 4)
            fh.write(json.dumps(row) + "\n")
            n_out += 1
    print(f"export {a.props}: {n_out}/{n_in} rows (min_k {a.min_k}) -> {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("propose")
    p.add_argument("--labeler", choices=sorted(LABELERS), required=True)
    p.add_argument("--game-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--frames",
        choices=("gt", "active", "grid", "gtburst"),
        default="gt",
        help="gt = human-GT frames; active = every --stride-th active-play frame; "
        "grid = eval_detector's eval grid for --span-lo/--span-hi at --stride",
    )
    p.add_argument("--burst", type=int, default=1, help="active: frames per burst")
    p.add_argument(
        "--grid-anchor",
        choices=("kickoff", "segment", "clip"),
        default="kickoff",
        help="active: the stride's phase per half; segment = the frames ball_detect samples on "
        "the half's gate clip",
    )
    p.add_argument("--burst-step", type=int, default=4)
    p.add_argument(
        "--ko-guard-s",
        type=float,
        default=15.0,
        help="active: skip this long after each half's kickoff boundary (ball waiting = dead)",
    )
    p.add_argument(
        "--target-frames", type=int, default=0, help="active+burst: total frames wanted"
    )
    p.add_argument(
        "--gt-frames-only", action="store_true", help="grid: GT frames of the span only"
    )
    p.add_argument("--span-lo", type=int, default=0)
    p.add_argument("--span-hi", type=int, default=10**9)
    p.add_argument(
        "--weights",
        default=None,
        help="fine-tuned checkpoint (rfdetr / dfine / yolox arms)",
    )
    p.add_argument(
        "--allow-partial-checkpoint",
        action="store_true",
        help="yolox: accept a smoke-subset or time-capped train-yolox run (recorded in the "
        "dump's producer record; never for a decision run)",
    )
    p.add_argument(
        "--variant", default="Base", help="rfdetr size: Nano/Small/Medium/Base"
    )
    p.add_argument(
        "--stride", type=int, default=20, help="--frames active: every Nth frame"
    )
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--tile", type=int, default=640)
    p.add_argument("--overlap", type=int, default=64)
    p.add_argument(
        "--scale", type=float, default=1.0, help="upscale tiles before detecting"
    )
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--floor", type=float, default=0.05)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--no-hwaccel", action="store_true")
    p.add_argument(
        "--no-tf32",
        action="store_true",
        help="compute in full fp32 on GPUs that would use TF32 (no effect on pre-Ampere cards)",
    )
    p.add_argument(
        "--device",
        default=None,
        help="rfdetr / dfine / yolox: put the model here and refuse unless it is (e.g. cuda); "
        "default: the library's choice, recorded",
    )
    p.add_argument(
        "--expect-weights-sha",
        default=None,
        help="refuse unless --weights hashes to this",
    )
    p.add_argument(
        "--allow-legacy-resume",
        action="store_true",
        help="resume a dump with no producer record (marked legacy_resumed, never certified)",
    )
    p.add_argument(
        "--verify-with",
        nargs="*",
        default=[],
        choices=sorted(LABELERS),
        help="cascade: these labelers re-check the top candidates on upscaled crops; "
        "rows gain v={labeler: conf} and k = 1 + verifiers that agree",
    )
    p.add_argument("--verify-top", type=int, default=6)
    p.add_argument("--verify-crop", type=int, default=160)
    p.add_argument("--verify-size", type=int, default=640)
    p.add_argument("--verify-radius", type=float, default=15.0)
    p.add_argument("--verify-floor", type=float, default=0.1)
    s = sub.add_parser("score")
    s.add_argument("--props", required=True)
    s.add_argument("--game-dir", required=True)
    s.add_argument("--radii", type=float, nargs="+", default=[15, 30])
    s.add_argument(
        "--floors", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3, 0.5]
    )
    s.add_argument("--field", choices=("conf", "k"), default="conf")
    s.add_argument("--out", default=None)
    e = sub.add_parser("ensemble")
    e.add_argument("--props", nargs="+", required=True)
    e.add_argument("--game-dir", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--radius", type=float, default=15.0)
    e.add_argument("--top-k", type=int, default=30)
    g = sub.add_parser("propagate")
    g.add_argument("--game-dir", required=True)
    g.add_argument("--out", default=None)
    g.add_argument("--model", default="facebook/sam2.1-hiera-small")
    g.add_argument("--seeds", type=int, default=40)
    g.add_argument("--window", type=int, default=64, help="frames propagated per seed")
    g.add_argument("--crop", type=int, default=768)
    g.add_argument("--radius", type=float, default=30.0)
    g.add_argument("--tmp", default="G:/pipeline_work/test/cleanlab")
    x = sub.add_parser("export")
    x.add_argument("--props", required=True)
    x.add_argument("--out", required=True, help="<detections-dir>/<game_id>.jsonl")
    x.add_argument("--min-k", type=int, default=1)
    lk = sub.add_parser("link")
    lk.add_argument("--props", required=True)
    lk.add_argument("--game-dir", required=True)
    lk.add_argument("--out", required=True, help="<detections-dir>/<game_id>.jsonl")
    lk.add_argument("--min-k", type=int, required=True)
    lk.add_argument("--min-backed", type=int, required=True)
    lk.add_argument("--static-px", type=float, required=True)
    lk.add_argument("--min-moving-frac", type=float, default=0.0)
    lk.add_argument("--ko-guard-s", type=float, default=15.0)
    lk.add_argument(
        "--verdicts",
        nargs="+",
        default=None,
        help="reviewed review-set dirs: fold in their verdicts (every label must be reviewed)",
    )
    lk.add_argument(
        "--expect-props-sha", default=None, help="the audited proposals' sha256"
    )
    lk.add_argument(
        "--expect-set-sha",
        nargs="+",
        default=None,
        help="SET=sha256 per review set (review_set_sha: manifest + verdicts)",
    )
    ls = sub.add_parser("link-score")
    ls.add_argument("--props", nargs="+", required=True, help="gtburst cascade files")
    ls.add_argument("--game-dirs", nargs="+", required=True)
    ls.add_argument("--min-k", nargs="+", type=int, default=[1, 2, 3])
    ls.add_argument("--min-backed", nargs="+", type=int, default=[4, 5, 6])
    ls.add_argument("--static-px", nargs="+", type=float, default=[6.0, 15.0])
    ls.add_argument("--min-moving-frac", nargs="+", type=float, default=[0.0])
    ls.add_argument("--ko-guard-s", type=float, default=15.0)
    ls.add_argument("--radius", type=float, default=30.0)
    ls.add_argument("--out", default=None)
    rs = sub.add_parser("review-set")
    rs.add_argument("--props", required=True)
    rs.add_argument("--game-dir", required=True)
    rs.add_argument("--out-root", default="D:/training_data/far_label")
    rs.add_argument("--set-tag", default="cleanlink_far")
    rs.add_argument("--min-k", type=int, required=True)
    rs.add_argument("--min-backed", type=int, required=True)
    rs.add_argument("--static-px", type=float, required=True)
    rs.add_argument("--min-moving-frac", type=float, default=0.0)
    rs.add_argument("--ko-guard-s", type=float, default=15.0)
    rs.add_argument(
        "--carry-from", default=None, help="earlier set dir: reuse its verdicts"
    )
    rs.add_argument("--audit-n", type=int, default=2)
    rs.add_argument("--seed", type=int, default=0)
    rs.add_argument("--crop-w", type=int, default=0, help="0 = whole frame")
    rs.add_argument("--crop-h", type=int, default=0, help="0 = whole frame")
    rs.add_argument(
        "--view-w", type=int, default=2048, help="source px the labeler opens showing"
    )
    rs.add_argument(
        "--queue",
        choices=["far", "nearmid"],
        default="far",
        help="far = every far label + --audit-n near/mid; nearmid = every near/mid label "
        "not in a --reviewed set",
    )
    rs.add_argument(
        "--reviewed", nargs="*", default=None, help="already-reviewed set dirs"
    )
    rr = sub.add_parser("restrip")
    rr.add_argument("--set-dir", required=True)
    rr.add_argument("--game-dir", required=True)
    rr.add_argument("--view-w", type=int, default=2048)
    rs.add_argument("--priority", type=int, default=50)
    m = sub.add_parser("aim")
    m.add_argument("--game-dir", required=True)
    m.add_argument("--dumps", nargs="+", required=True)
    m.add_argument("--names", nargs="+", required=True)
    m.add_argument(
        "--aim-shift",
        type=int,
        default=0,
        help="compare our frame g with aim frame g+shift. Default 0: both cameras are "
        "graded at the frame viewers see; the best GT-correlation lag is reported only",
    )
    m.add_argument("--out", default=None)
    c = sub.add_parser("clicks")
    c.add_argument("--props", required=True)
    c.add_argument("--game-dir", required=True)
    c.add_argument("--stride", type=int, default=20)
    c.add_argument("--floor", type=float, default=0.1)
    c.add_argument("--backing-px", type=float, default=45.0)
    c.add_argument("--radius", type=float, default=30.0)
    c.add_argument("--max-gap", type=int, default=60)
    c.add_argument("--max-jump", type=float, default=400.0)
    c.add_argument("--out", default=None)
    a = ap.parse_args()
    {
        "propose": cmd_propose,
        "score": cmd_score,
        "ensemble": cmd_ensemble,
        "propagate": cmd_propagate,
        "aim": cmd_aim,
        "export": cmd_export,
        "link": cmd_link,
        "link-score": cmd_link_score,
        "review-set": cmd_review_set,
        "restrip": cmd_restrip,
        "clicks": cmd_clicks,
    }[a.cmd](a)


if __name__ == "__main__":
    main()
