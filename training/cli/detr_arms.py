"""Box-detector arms for the ball-detector architecture comparison, trained on the SAME labels.

The heatmap detector trains on 3-frame dewarped crops built by ``build_label_crops``; the
box-detector arms get the identical per-frame ball labels (``build_reference_label_games`` with the same
candidate source, human-GT filter, hold-out and val game) cut into single-frame RGB tiles with a
ball box sized from field geometry. Subcommands:

``tiles``        labels -> COCO tile dataset (``train/ valid/ test/`` + ``_annotations.coco.json``)
``train-rfdetr`` fine-tune RF-DETR (Apache-2.0 sizes only) on the tiles
``train-dfine``  fine-tune D-FINE (transformers port, Apache-2.0) on the tiles
``bench``        detection ms/frame on GPU and CPU for one arm, plus model file size

Inference for evaluation goes through ``clean_label_proposals propose --frames grid`` (tiled over
the field band) and then ``eval_detector --cands-jsonl``, so every arm meets the same gates,
tracker and scoring. Run on the GPU box::

    python -m training.cli.detr_arms tiles --detections-dir G:/.../dets_linked \
        --games <train ids> --val <val id> --holdout <eval id> --out G:/.../tiles

``--detections-dir`` holds linked labels (``clean_label_proposals link --verdicts``): the build is
human-only and CLEAN. ``--allow-reference-track`` builds from the reference tool's track instead,
marked NON_CLEAN, and the trainers here refuse it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

# the ball gate's three games (EXP-BALL-75/-79): never in any training or validation
# split; one list, defined beside the other held-out game
from training.data_prep.holdout_games import require_not_listed
from training.data_prep.label_sets import (
    GATE_GAMES,
    HELD_OUT_GAMES,
    held_out_digest,
)

TILE = 560  # RF-DETR resolution must divide by 56; D-FINE resizes to 640 internally
MANIFEST = "build_manifest.json"
# what ``train_on_unchanged_tiles`` leaves behind a run it did not publish: its staging
# directory, a rejected run and the private tile copy. No checkpoint is ever read from one.
UNPUBLISHED_RUN = re.compile(r"\.(staging|tiles|REJECTED)(-\d+)?$")
# a run must hold at least one weights file (torch, or a ``save_pretrained`` directory's)
WEIGHT_SUFFIXES = (".pth", ".pt", ".safetensors", ".bin")
# Weights loaded without a publication record, bound by digest (EXPERIMENTS.md, EXP-PROV-1's
# hash table): the library's pretrained bases (never trained on our data) and B, trained before
# publication records existed. No other unpublished file loads.
PRE_PUBLICATION_WEIGHTS = {
    "d8f70210e425a4a4234d547737f57500bcc4ac24a333b99e33d9d5a371e0b80f": "rf-detr-base.pth "
    "(pretrained base)",
    "d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33": "rf-detr-small.pth "
    "(pretrained base, B's init)",
    "dd4b2c01f09d0cb96e673b935769ecec846a9ee04a2ca5f83754f74697cba839": "B_conv "
    "checkpoint_best_ema.pth (B, before publication records)",
}


# The lineage a tile set is built under: round 12 opens every recording through the guarded
# resolver (segment_decode.game_recording / open_recording). Older sets are refused.
TILE_LINEAGE = "tiles:r12"
# The one init train-yolox starts from: the official COCO yolox_tiny.pth (YOLOX release
# 0.1.1rc0). --expect-init-sha may only restate it; a project checkpoint is never an init here.
COCO_INIT_SHA256 = "9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0"


def file_sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def require_loadable_weights(path, loader=None) -> int:
    """Refuse a weights file that does not load as tensors: ``.safetensors`` through
    safetensors, anything else through ``torch.load`` (a run's own checkpoint, just written by
    its trainer). Returns how many tensors it holds (at least one). ``loader``: for tests."""
    path = Path(path)
    if loader is None:
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file as loader  # noqa: PLC0415
        else:
            import torch  # noqa: PLC0415

            def loader(p):
                return torch.load(p, map_location="cpu", weights_only=False)

    obj = loader(str(path))
    state = obj.get("model", obj) if isinstance(obj, dict) else None
    n = (
        sum(1 for v in state.values() if hasattr(v, "shape"))
        if isinstance(state, dict)
        else 0
    )
    if n == 0:
        raise ValueError(f"{path.name}: holds no tensors")
    return n


def require_product_loads(a, run: Path, cks) -> None:
    """Every checkpoint of a run loads into the model its consumers build, with the strict
    loaders they use (not just "holds tensors": a state dict of unrelated tensors fails):
    YOLOX-Tiny/1 (``build_yolox(trained=True)``: every tensor, exact shapes), RF-DETR
    ``a.variant`` (the labeler's load: no partial load, every tensor equal to the file's),
    D-FINE (``from_pretrained`` with no missing, unexpected or mismatched key)."""
    from training.cli import clean_label_proposals as clp  # noqa: PLC0415

    weights = [run / k for k in cks if Path(k).suffix in WEIGHT_SUFFIXES]
    checked: set[Path] = set()
    if a.cmd == "train-yolox":
        for f in weights:
            if f.suffix in (".pth", ".pt"):
                clp.build_yolox(f.read_bytes(), trained=True, name=str(f))
                checked.add(f)
    elif a.cmd == "train-rfdetr":
        import rfdetr  # noqa: PLC0415

        cls = getattr(rfdetr, f"RFDETR{a.variant}")
        # built as the run was trained and as its consumers build it (its resolution)
        kw = {"resolution": a.resolution} if getattr(a, "resolution", None) else {}
        for f in weights:
            if f.suffix in (".pth", ".pt"):
                lab = clp.RFDETRLabeler.__new__(clp.RFDETRLabeler)
                lab._load(cls, kw, str(f), str(f), 0.0, None)
                checked.add(f)
    elif a.cmd == "train-dfine":
        from transformers import (  # noqa: PLC0415
            AutoImageProcessor,
            AutoModelForObjectDetection,
        )

        # every save_pretrained directory of the run (train-dfine writes best/): the model
        # with no missing, unexpected or mismatched key, and its image processor, as the
        # labeler loads both (clean_label_proposals.DFINELabeler)
        dirs = sorted({(run / k).parent for k in cks if Path(k).name == "config.json"})
        if not dirs:
            raise ValueError(f"{run.name}: no save_pretrained directory (config.json)")
        for d in dirs:
            _m, info = AutoModelForObjectDetection.from_pretrained(
                str(d), output_loading_info=True
            )
            bad = {k: v for k, v in info.items() if v}
            if bad:
                raise ValueError(f"{d}: D-FINE loads only partly: {bad}")
            AutoImageProcessor.from_pretrained(str(d))
            # from_pretrained loads ONE weights file per directory: only that file is
            # credited, and a second weights file beside it (never loaded) is refused
            ws = sorted(f for f in weights if f.parent == d)
            if [f.name for f in ws] not in (
                ["model.safetensors"],
                ["pytorch_model.bin"],
            ):
                raise ValueError(
                    f"{d}: holds weights {[f.name for f in ws]}; from_pretrained loads one "
                    "file (model.safetensors, else pytorch_model.bin), so the directory must "
                    "hold exactly that one"
                )
            checked.add(ws[0])
    else:
        raise ValueError(f"{a.cmd}: no product loader to validate its checkpoints")
    # every weights file the publication certifies was loaded by its consumer's loader
    unchecked = sorted(str(f.relative_to(run)) for f in weights if f not in checked)
    if unchecked:
        raise ValueError(
            f"{run.name}: weights no consumer of {a.cmd} loads: {unchecked}; refusing to "
            "publish what was not loaded"
        )


def checkpoint_digests(run: Path) -> dict[str, str]:
    """``{relative path: sha256}`` of every file in a run directory but its publication
    record: weights, and what a loader reads beside them (a ``save_pretrained`` config)."""
    return {
        f.relative_to(run).as_posix(): file_sha256(f)
        for f in sorted(run.rglob("*"))
        if f.is_file() and f.name != "published.json"
    }


def weights_digest(weights) -> str:
    """A weights file's sha256, or a directory's: sha256 of its ``{relative path: sha256}``
    map (sorted JSON). What :func:`require_published_run` returns and
    :func:`require_unchanged` compares."""
    p = Path(weights)
    if p.is_file():
        return file_sha256(p)
    files = checkpoint_digests(p)
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def require_unchanged(weights, digest: str) -> None:
    """After a library loaded ``weights`` from its path (it reads the bytes itself): refuse if
    they are no longer the bytes the guard checked."""
    if weights_digest(weights) != digest:
        raise SystemExit(f"{weights}: changed while the model loaded; refusing")


def require_published_run(
    weights, sha: str | None = None, shas: dict[Path, str] | None = None
) -> str:
    """Refuse weights unless a published run names their exact bytes, or they are one of
    ``PRE_PUBLICATION_WEIGHTS``; returns their :func:`weights_digest`. ``sha`` (a file) or
    ``shas`` (``{resolved path: sha256}``, a file or every file of a directory): the digests of
    the bytes the caller already read, so they are not read twice. Anywhere on the
    path, a ``.staging-*``, ``.tiles-*`` or ``.REJECTED*`` directory, or one holding
    ``REJECTED.txt``, refuses. At the nearest ``published.json``: its ``out`` must name that
    directory (an unfinished publication is still named .staging-*), and its ``checkpoints``
    must hold the digest of every file loaded (the file, or every file in the directory)."""
    p = Path(weights).resolve()
    chain = (p, *p.parents)
    for d in chain:
        if UNPUBLISHED_RUN.search(d.name) or (d / "REJECTED.txt").is_file():
            raise SystemExit(
                f"{weights}: inside {d}, a training run that was never published (staging, "
                "rejected, or a private tile copy); refusing"
            )
    run = next((d for d in chain if (d / "published.json").is_file()), None)
    if run is None:
        if p.is_file():
            got = (shas or {}).get(p) or sha or file_sha256(p)
            if got in PRE_PUBLICATION_WEIGHTS:
                return got
        raise SystemExit(
            f"{weights}: no published.json above it and not a known pre-publication "
            "checkpoint; only a published run's checkpoints load"
        )
    rec = json.loads((run / "published.json").read_text(encoding="utf-8"))
    out = rec.get("out")
    # by name, not full path: a run is read through other mappings (F:\ vs T:\) or moved whole
    if not out or Path(out).name != run.name:
        raise SystemExit(
            f"{weights}: {run / 'published.json'} publishes {out!r}, not {run} (an "
            "unfinished publication); refusing"
        )
    cks = rec.get("checkpoints")
    if not isinstance(cks, dict) or not cks:
        raise SystemExit(f"{weights}: {run / 'published.json'} records no checkpoints")
    if shas is not None:
        got = dict(shas)
    elif p.is_file():
        got = {p: sha or file_sha256(p)}
    else:
        got = {f: file_sha256(f) for f in sorted(p.rglob("*")) if f.is_file()}
    if not any(f.suffix in WEIGHT_SUFFIXES for f in got):
        raise SystemExit(f"{weights}: no weights file there")
    if any(f.suffix in WEIGHT_SUFFIXES and f.stat().st_size == 0 for f in got):
        raise SystemExit(f"{weights}: an empty weights file; refusing")
    # the run was trained under the CURRENT exclusion list, or it is not loaded
    from training.data_prep import label_sets as dd  # noqa: PLC0415

    dd.require_exclusion_record(
        rec.get("excluded_targets"), f"published run {run} (weights {weights})"
    )
    # and under the CURRENT held-out list: a run published before Irondequoit 06.15 was
    # held out may have trained on it, so it is no seed and no labeler
    dd.require_held_out_record(
        rec.get("held_out_games_sha256"), f"published run {run} (weights {weights})"
    )
    for f, digest in got.items():
        rel = f.relative_to(run).as_posix()
        if cks.get(rel) != digest:
            raise SystemExit(
                f"{weights}: {rel} is not the checkpoint {run.name} published (digest "
                "differs or unrecorded); refusing"
            )
    if p.is_file():
        return got[p]
    return hashlib.sha256(
        json.dumps(
            {f.relative_to(p).as_posix(): d for f, d in got.items()}, sort_keys=True
        ).encode()
    ).hexdigest()


@contextmanager
def checked_weights(weights, *, keep_bytes: bool = False) -> Iterator[tuple]:
    """Published weights for a library that opens a path itself: ``(private absolute path,
    digest)``. The bytes are read once, checked by :func:`require_published_run`, and written
    to a directory only this process uses (beside the run, never inside it), removed on exit.
    Every read the library makes, at construction or later in ``train()``, is of those checked
    bytes. A bare file name is refused: RF-DETR resolves one under its cache (``RF_HOME``), not
    the file the check would read. ``keep_bytes`` (a single file only) yields ``(path, digest,
    bytes)``: the checked bytes themselves, to compare the library's loaded model with them
    (clean_label_proposals.check_loaded_state), never a second read of a path."""
    raw = os.fspath(weights)
    if not os.path.dirname(raw):
        raise SystemExit(
            f"{weights}: a bare file name; RF-DETR would load it from its cache (RF_HOME), "
            "not the file checked here. Pass its path."
        )
    src = Path(raw).resolve()
    if src.is_file():
        blobs = {src: src.read_bytes()}
    elif keep_bytes:
        raise SystemExit(f"{weights}: keep_bytes needs a single checkpoint file")
    elif src.is_dir():
        blobs = {f: f.read_bytes() for f in sorted(src.rglob("*")) if f.is_file()}
    else:
        raise SystemExit(f"{weights}: no such file or directory")
    digest = require_published_run(
        src, shas={f: hashlib.sha256(b).hexdigest() for f, b in blobs.items()}
    )
    anchor = next(
        (d for d in (src, *src.parents) if (d / "published.json").is_file()),
        src if src.is_dir() else src.parent,
    )
    # The copy must be writable by this user alone. mkdtemp makes its directory with mode 0o700,
    # which on Windows sets a private ACL (no inherited entries) only from Python 3.13; before
    # that it inherits the run folder's ACL, where another account could swap the copy between
    # the write and the load (round-6 review (6); measured on the server 2026-12-06: Python
    # 3.13.12 gives SYSTEM, Administrators and OWNER RIGHTS only).
    if sys.platform == "win32" and sys.version_info < (3, 13):
        raise SystemExit(
            "checked weights need Python 3.13+ on Windows (a private temp directory); "
            f"this is {sys.version.split()[0]}"
        )
    tmp = Path(tempfile.mkdtemp(prefix=f"{anchor.name}.checked-", dir=anchor.parent))
    try:
        dst = tmp / src.name
        for f, b in blobs.items():
            out = dst if f == src else dst / f.relative_to(src)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b)
        kept = blobs[src] if keep_bytes else None
        del blobs
        yield (str(dst), digest, kept) if keep_bytes else (str(dst), digest)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# transformers models that load by hub id: the library's pretrained bases (never trained on our
# data), pinned to one Hub commit (content-addressed) and their weights' sha256. Any other
# source is a published run's ``save_pretrained`` directory.
DFINE_HUB_BASE = "ustc-community/dfine-small-coco"
PRETRAINED_HUB_MODELS = {
    DFINE_HUB_BASE: {
        "revision": "f79e65b5fbb33ceb9d3ebba042955d7410c608f8",  # 2025-05-05
        # every file the loader reads: the weights, and the configs that set id2label
        # (how the labeler finds "sports ball") and the preprocessing
        "sha256": {
            "model.safetensors": "a144baff3a27bfd538fe37b11fa8d4fca5744b8c054b5301e7c699a1379cd18f",
            "config.json": "9f206c4c935c67c957af2f15c3333b4ff224e72b1881bc7bbde9f873edf4448e",
            "preprocessor_config.json": "7e9e2245806aa3ef068a5321f5eebee3116fa4cec560173231954ffaca930eca",
        },
    },
}

# RF-DETR's default initial weights (a variant built without pretrain_weights): file name in its
# cache and the only sha256 accepted there (never a published run's checkpoint by that name)
RFDETR_DEFAULT_WEIGHTS = {
    "Base": (
        "rf-detr-base.pth",
        "d8f70210e425a4a4234d547737f57500bcc4ac24a333b99e33d9d5a371e0b80f",
    ),
    "Small": (
        "rf-detr-small.pth",
        "d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33",
    ),
}


def rfdetr_default_weights(variant: str) -> str:
    """The absolute path of RF-DETR ``variant``'s default weights in rfdetr's own cache
    (``get_model_cache_dir``: RF_HOME, ROBOFLOW_HOME or ~/.roboflow/models), to load through
    :func:`checked_weights` instead of letting the library open (or fetch) it unchecked."""
    from rfdetr.assets.model_weights import get_model_cache_dir  # noqa: PLC0415

    name = (RFDETR_DEFAULT_WEIGHTS.get(variant) or (None,))[0]
    if name is None:
        raise SystemExit(
            f"RF-DETR {variant}: no pinned default weights (only "
            f"{', '.join(RFDETR_DEFAULT_WEIGHTS)}); pass the weights' path"
        )
    p = Path(get_model_cache_dir()).expanduser() / name
    if not p.is_file():
        raise SystemExit(
            f"{p}: RF-DETR {variant}'s default weights are not in its cache; put the pinned "
            "file there (its sha256 is in PRE_PUBLICATION_WEIGHTS)"
        )
    return str(p)


@contextmanager
def checked_default_weights(variant: str) -> Iterator[tuple[str, str]]:
    """RF-DETR ``variant``'s default weights from its cache, read once, accepted only when
    they are the pinned bytes (RFDETR_DEFAULT_WEIGHTS: not the publication rule, which would
    take any published checkpoint copied under the default's name), as a private copy:
    ``(private path, sha256)``."""
    name, want = RFDETR_DEFAULT_WEIGHTS.get(variant) or (None, None)
    src = Path(rfdetr_default_weights(variant))
    blob = src.read_bytes()
    got = hashlib.sha256(blob).hexdigest()
    if got != want:
        raise SystemExit(
            f"{src}: not RF-DETR {variant}'s pinned default weights (sha256 {got}); refusing"
        )
    tmp = Path(tempfile.mkdtemp(prefix="rfdetr-default.checked-"))
    try:
        dst = tmp / name
        dst.write_bytes(blob)
        del blob
        yield str(dst), got
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _hub_snapshot(src: str) -> Path:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    return Path(snapshot_download(src, revision=PRETRAINED_HUB_MODELS[src]["revision"]))


@contextmanager
def checked_model_source(src: str) -> Iterator[str]:
    """What a transformers ``from_pretrained`` may read, always as a private copy of checked
    bytes: a hub base in ``PRETRAINED_HUB_MODELS`` at its pinned commit with its weights'
    sha256 checked (a local directory of the same name is refused: it would shadow the hub),
    or a published run's directory (:func:`checked_weights`; the processor config included,
    so nothing read between the check and the load can differ)."""
    if src in PRETRAINED_HUB_MODELS:
        if Path(src).exists():
            raise SystemExit(
                f"{src}: a local path with the name of a pinned hub model would be loaded in "
                "its place; refusing"
            )
        snap = _hub_snapshot(src)
        # only the pinned files are copied: nothing unpinned in the cache (another processor
        # config, say) can be read by the loader in their place
        blobs = {}
        for name, want in PRETRAINED_HUB_MODELS[src]["sha256"].items():
            f = snap / name
            got = f.read_bytes() if f.is_file() else None
            if got is None or hashlib.sha256(got).hexdigest() != want:
                raise SystemExit(
                    f"{src}@{snap.name}: {name} is not the pinned bytes; refusing"
                )
            blobs[f] = got
        tmp = Path(tempfile.mkdtemp(prefix="hub.checked-"))
        try:
            for f, b in blobs.items():
                out = tmp / f.relative_to(snap)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b)
            del blobs
            yield str(tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return
    if not Path(src).exists():
        raise SystemExit(
            f"{src}: not a known pretrained model id ({', '.join(PRETRAINED_HUB_MODELS)}) and "
            "no such directory"
        )
    with checked_weights(src) as (path, _digest):
        yield path


def _check_gate_holdout(games, val, holdout) -> None:
    """Every gate game is held out exactly once, and no held-out game (the gate games and
    Irondequoit 06.15: HELD_OUT_GAMES) is a train or validation game."""
    for g in GATE_GAMES:
        if list(holdout).count(g) != 1:
            raise SystemExit(f"--holdout must name {g} exactly once")
    bad = sorted(set(HELD_OUT_GAMES) & (set(games) | set(val)))
    if bad:
        raise SystemExit(f"held-out game(s) {bad} in --games/--val")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _exclusion_record(excl) -> dict:
    """The exclusion list a build applied (DECISIONS 2026-12-05 (g)): file sha256, entry count
    and the rows it dropped per game (``TargetExclusions.summary``)."""
    return {"path": excl.path.name, **excl.summary()}


def _images_digest(
    tiles: Path, split: str, images: list[dict], keep: dict | None = None
) -> str:
    """One sha256 over the split's image files, in record order (name, then bytes). ``keep``
    (a dict) receives each file's bytes, so the trainer decodes exactly the bytes hashed."""
    h = hashlib.sha256()
    for im in images:
        b = (tiles / split / im["file_name"]).read_bytes()
        h.update(im["file_name"].encode())
        h.update(b)
        if keep is not None:
            keep[im["file_name"]] = b
    return h.hexdigest()


def require_link_records(m: dict, tiles) -> None:
    """Every game whose linked label file went into a CLEAN tile set has the record of a
    finished ``link --verdicts`` run naming exactly those bytes; only a validation game's
    empty file is recorded as ``{"empty": true}``."""
    recs = m.get("link_records")
    if not isinstance(recs, dict):
        raise SystemExit(
            f"tiles {tiles}: no link_records (built before they were required)"
        )
    val = set(m["args"].get("val", []))
    for gid, src in (m.get("label_sources_sha256") or {}).items():
        if "detections" not in src:
            continue
        r = recs.get(gid) or {}
        if r.get("empty") is True and gid in val:
            continue
        if r.get("out_sha256") != src["detections"] or not r.get("review_set_sha256"):
            raise SystemExit(
                f"tiles {tiles}: {gid}'s linked labels have no matching link record"
            )


def verify_tile_manifest(
    tiles: Path, expect: dict | None = None, images: dict | None = None
) -> tuple[dict, dict[str, dict]]:
    """Hard-fail unless ``tiles`` was built by ``detr_arms tiles`` against the CURRENT exclusion
    list, its annotation files are the ones that build wrote, and no image comes from a gate
    game (by the ``game_id`` inside each image record). Each annotation file is read once: the
    bytes hashed are the bytes parsed. Returns ``(manifest, {split: coco dict})``.

    ``expect`` (the plan's pins): ``{"train_sha": .., "valid_sha": .., "train_games": [..],
    "val_games": [..]}`` -- each split's annotation sha256 and the exact set of games in it, by
    the ``game_id`` inside the image records. ``images`` (a dict) receives ``{split: {file name:
    bytes}}``, the bytes the digest was computed from, for training to decode."""
    mf = tiles / MANIFEST
    if not mf.exists():
        raise SystemExit(
            f"{tiles}: no {MANIFEST}; train only on a tile set built by `detr_arms tiles`, "
            "which applies the exclusion list (DECISIONS 2026-12-05)"
        )
    from training.data_prep import label_sets as dd  # noqa: PLC0415

    m = json.loads(mf.read_text(encoding="utf-8"))
    dd.require_exclusion_record(m.get("excluded_targets"), f"tiles {tiles}")
    dd.require_clean(m.get("provenance"), f"tiles {tiles}")
    # a set built before round 12 may hold out-of-folder footage, and a set built under an
    # older held-out list may hold a game now held out: a new publication would certify it
    if m.get("tile_lineage") != TILE_LINEAGE:
        raise SystemExit(
            f"tiles {tiles}: built under lineage {m.get('tile_lineage')!r}, not "
            f"{TILE_LINEAGE!r} (round 12's guarded recording resolver); rebuild it"
        )
    dd.require_held_out_record(m.get("held_out_games_sha256"), f"tiles {tiles}")
    require_link_records(m, tiles)
    _check_gate_holdout(
        m["args"].get("games", []), m["args"].get("val", []), m["args"]["holdout"]
    )
    if set(m["annotations_sha256"]) != {"train", "valid"}:
        raise SystemExit(f"{tiles}: manifest must record exactly train and valid")
    data: dict[str, dict] = {}
    for split, want in m["annotations_sha256"].items():
        blob = (tiles / split / "_annotations.coco.json").read_bytes()
        if hashlib.sha256(blob).hexdigest() != want:
            raise SystemExit(f"{tiles}/{split}: annotations changed since the build")
        d = json.loads(blob)
        ids = [im.get("game_id") for im in d["images"]]
        if None in ids:
            raise SystemExit(f"{tiles}/{split}: an image record has no game_id")
        keep: dict | None = {} if images is not None else None
        if _images_digest(tiles, split, d["images"], keep) != m["images_sha256"][split]:
            raise SystemExit(f"{tiles}/{split}: tile images changed since the build")
        if images is not None:
            images[split] = keep
        if expect is not None:
            want_sha = expect["train_sha" if split == "train" else "valid_sha"]
            if hashlib.sha256(blob).hexdigest() != want_sha:
                raise SystemExit(
                    f"{tiles}/{split}: annotations are not the pinned ones"
                )
            want_games = set(expect["train_games" if split == "train" else "val_games"])
            if set(ids) != want_games:
                raise SystemExit(
                    f"{tiles}/{split}: games {sorted(set(ids) ^ want_games)} differ from "
                    "the declared set"
                )
        bad = set(ids) & set(HELD_OUT_GAMES)  # the gate games and Irondequoit 06.15
        if bad:
            raise SystemExit(
                f"{tiles}/{split}: held-out game(s) {sorted(bad)} in the tiles"
            )
        require_not_listed(ids, f"{tiles}/{split}")
        if not any(True for _ in d["annotations"]):
            raise SystemExit(f"{tiles}/{split}: no ball annotations")
        data[split] = d
    test = tiles / "test" / "_annotations.coco.json"
    if (tiles / "test").exists() and not test.is_file():
        # a test/ the trainer may read is verified, never skipped for a missing file
        raise SystemExit(
            f"{tiles}/test: no _annotations.coco.json; refusing an unverified split"
        )
    if test.exists():
        tb = test.read_bytes()
        if hashlib.sha256(tb).hexdigest() != m["annotations_sha256"]["valid"]:
            raise SystemExit(
                f"{tiles}/test: not the validation split it was copied from"
            )
        # its images too: the trainer may read them
        if (
            _images_digest(tiles, "test", json.loads(tb)["images"])
            != m["images_sha256"]["valid"]
        ):
            raise SystemExit(f"{tiles}/test: its images are not the validation split's")
    if m.get("tile") != TILE:
        raise SystemExit(f"{tiles}: built with {m.get('tile')} px tiles, not {TILE}")
    return m, data


def check_frame_counts(cfgs: list[dict]) -> dict[str, dict[str, int | None]]:
    """Every segment of every game: its clip's frame count (demux only) must be game.json's.
    All games are counted before refusing, so one run names every mismatch."""
    from training.data_prep.segment_decode import segment_frame_counts  # noqa: PLC0415

    counts, bad = {}, []
    for c in cfgs:
        got = segment_frame_counts(Path(c["video"]).parent, c["segments"])
        counts[c["game_id"]] = got
        bad += [
            f"{c['game_id']}/{s['seg']}: clip {got[s['seg']]}, game.json {s['frames']}"
            for s in c["segments"]
            if got[s["seg"]] != int(s["frames"])
        ]
    if bad:
        raise SystemExit(
            f"{len(bad)} segments differ from game.json: " + "; ".join(bad)
        )
    return counts


def cmd_frame_counts(a) -> None:
    """``check_frame_counts`` for games given by their video dirs (the decision and
    confirmation games, which a tiles build holds out): demux only, all games before
    refusing, the record written to ``--out``."""
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists")
    cfgs = []
    for d in a.game_dirs:
        gj = json.loads((Path(d) / "game.json").read_text(encoding="utf-8"))
        cfgs.append(
            {
                "game_id": gj["game_id"],
                "video": str(Path(d) / "game.json"),  # the segments sit beside it
                "segments": gj["segments"],
            }
        )
    counts = check_frame_counts(cfgs)
    Path(a.out).write_text(json.dumps({"games": counts, "ok": True}, indent=1))
    print(f"{len(counts)} games: every segment's frame count is game.json's -> {a.out}")


LINK_RECIPE_KEYS = ("min_k", "min_backed", "static_px", "min_moving_frac", "ko_guard_s")


def read_link_pins(path: str) -> dict[str, dict]:
    """``{game_id: {props_sha256, sets}}`` from the pins TSV (``#`` lines are comments)."""
    rows = [
        ln.split("	")
        for ln in Path(path).read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    head, body = rows[0], rows[1:]
    if head != ["game_id", "props_sha256", "play_set_sha256", "nearmid_set_sha256"]:
        raise SystemExit(f"{path}: unexpected columns {head}")
    out = {}
    for g, props, play, nearmid in body:
        out[g] = {
            "props_sha256": props,
            "sets": {f"{g}__cleanlink_play": play, f"{g}__cleanlink_nearmid": nearmid},
        }
    return out


def parse_link_recipe(spec: str) -> dict[str, float]:
    kv = dict(part.split("=", 1) for part in spec.split(","))
    if sorted(kv) != sorted(LINK_RECIPE_KEYS):
        raise SystemExit(f"--expect-link-recipe needs exactly {LINK_RECIPE_KEYS}")
    return {k: float(v) for k, v in kv.items()}


def check_link_record(rec: dict, game_id: str, pins: dict, recipe: dict) -> None:
    """A link record must come from the pinned proposals and review sets, linked with the
    declared recipe: a record of another `link` run over the same game is refused."""
    pin = pins.get(game_id)
    if pin is None:
        raise SystemExit(f"{game_id}: linked but not in the pins")
    if rec.get("props_sha256") != pin["props_sha256"]:
        raise SystemExit(f"{game_id}: linked from other proposals")
    if rec.get("review_set_sha256") != pin["sets"]:
        raise SystemExit(f"{game_id}: linked with other review sets")
    args = rec.get("args") or {}
    got = {k: args.get(k) for k in LINK_RECIPE_KEYS}
    if any(got[k] is None or float(got[k]) != v for k, v in recipe.items()):
        raise SystemExit(f"{game_id}: linked with {got}, not the recipe {recipe}")


def cmd_tiles(a) -> None:
    import cv2  # noqa: PLC0415

    from training.cli.build_label_crops import find_configs  # noqa: PLC0415
    from training.data_prep import label_sets as dd  # noqa: PLC0415
    from training.data_prep.segment_decode import (  # noqa: PLC0415
        iter_frames_from_segments,
        require_in_game_dir,
    )
    from training.world_model.geometry import build_field_geometry  # noqa: PLC0415

    _check_gate_holdout(a.games, a.val, a.holdout)
    require_not_listed([*a.games, *a.val], "--games/--val")
    if len(set(a.games)) != len(a.games) or len(set(a.val)) != len(a.val):
        raise SystemExit("--games / --val list a game twice")
    keep = set(a.games) | set(a.val)
    cfgs = [
        c
        for c in find_configs(a.roots, Path(a.detections_dir), a.human_src)
        if c["game_id"] in keep and c["game_id"] not in set(a.holdout)
    ]
    missing = keep - {c["game_id"] for c in cfgs}
    if missing:
        raise SystemExit(f"games not found: {sorted(missing)}")
    for c in cfgs:
        c["split"] = "val" if c["game_id"] in a.val else "train"
    from training.cli.build_label_crops import (  # noqa: PLC0415
        require_own_videos,
    )

    require_own_videos(cfgs)
    # before any decoding: every segment's frame count must be game.json's (strict decoding
    # refuses a mismatch; finding one here costs a demux, not a partial build)
    frame_counts = check_frame_counts(cfgs)
    if a.frame_counts_only:
        rec = Path(str(a.out) + ".frame_counts.json")
        rec.write_text(json.dumps({"games": frame_counts, "ok": True}, indent=1))
        print(
            f"{len(frame_counts)} games: every segment's frame count is game.json's -> {rec}"
        )
        return
    excl = dd.TargetExclusions()  # the list's bytes, read once: hashed and parsed
    from training.data_prep import store_versions as sv  # noqa: PLC0415

    # the label sources, read once: hashed here, parsed by the builder from these bytes
    blobs = sv.ReadOnce()
    sources = {
        c["game_id"]: {
            k: hashlib.sha256(blobs.read(c[k])).hexdigest()
            for k in ("detections", "human_labels")
            if c.get(k) and Path(c[k]).is_file()
        }
        for c in cfgs
    }
    blobs.seal()
    # each linked label file must be a finished `link --verdicts` run: its completion record
    # names these bytes and the audited review sets it took verdicts from
    pins = read_link_pins(a.expect_link_pins) if a.expect_link_pins else None
    recipe = parse_link_recipe(a.expect_link_recipe) if a.expect_link_recipe else None
    if (pins is None) != (recipe is None):
        raise SystemExit("--expect-link-pins and --expect-link-recipe go together")
    link_records = {}
    for c in cfgs:
        det = c.get("detections")
        if a.allow_reference_track or not det or not Path(det).is_file():
            continue  # a reference-track build is NON_CLEAN and has no link records
        if Path(det).stat().st_size == 0 and c["game_id"] in set(a.val):
            # a validation game's empty linked file: it is scored on its human GT only, as in
            # B's build; a TRAINING game's file always needs its link record
            link_records[c["game_id"]] = {"empty": True}
            c["linked_empty_ok"] = True  # the loader refuses an empty file without this
            continue
        rp = Path(str(det) + ".link.json")
        rec = json.loads(rp.read_text(encoding="utf-8")) if rp.is_file() else {}
        if (
            not rec.get("complete")
            or rec.get("out_sha256") != sources[c["game_id"]]["detections"]
            or rec.get("game_id") != c["game_id"]
            or not rec.get("review_set_sha256")
        ):
            raise SystemExit(
                f"{det}: not a finished `link --verdicts` output of {c['game_id']} "
                "(no matching .link.json); re-link it"
            )
        if pins is not None:
            check_link_record(rec, c["game_id"], pins, recipe)
        link_records[c["game_id"]] = {
            k: rec[k] for k in ("out_sha256", "props_sha256", "review_set_sha256")
        }
    if pins is not None:
        linked = {g for g, r in link_records.items() if "out_sha256" in r}
        if linked != set(pins):
            raise SystemExit(
                f"linked games {sorted(linked ^ set(pins))} differ from the pinned ones"
            )
    games = dd.build_reference_label_games(
        cfgs,
        base_stride=a.base_stride,
        report=True,
        exclusions=excl,
        allow_reference_track=a.allow_reference_track,
        blobs=blobs,
    )
    # the label sources were hashed before the builder read them; they must be unchanged after
    after = {
        c["game_id"]: {
            k: _sha256(Path(c[k]))
            for k in ("detections", "human_labels")
            if c.get(k) and Path(c[k]).is_file()
        }
        for c in cfgs
    }
    if after != sources:
        raise SystemExit("a label source changed during the build; rebuild")
    built = {gm["game_id"] for gm in games}
    if built != keep:
        raise SystemExit(f"games that produced no labels: {sorted(keep - built)}")
    if dd.TargetExclusions().sha256 != excl.sha256:
        raise SystemExit("excluded_targets.json changed during the build; rebuild")
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; use a new --out")
    rng = np.random.default_rng(0)
    coco = {
        s: {"images": [], "annotations": [], "categories": []}
        for s in ("train", "valid")
    }
    for s in coco:
        coco[s]["categories"] = [{"id": 0, "name": "ball", "supercategory": "none"}]
        (out / s).mkdir(parents=True, exist_ok=True)
    n_img = n_ann = 0
    cfg_by_id = {c["game_id"]: c for c in cfgs}
    for gm in games:
        cfg = cfg_by_id[gm["game_id"]]
        split = "valid" if gm["split"] == "val" else "train"
        geom = build_field_geometry(np.asarray(gm["polygon"], float))
        labels = gm["labels"]
        frames = sorted(labels)
        if a.max_per_game and len(frames) > a.max_per_game:
            frames = sorted(rng.choice(frames, a.max_per_game, replace=False).tolist())
        poly = np.asarray(gm["polygon"], float)
        y_lo, y_hi = int(poly[:, 1].min()) - 160, int(poly[:, 1].max()) + 60
        print(f"{gm['game_id']} [{split}]: {len(frames)} labelled frames", flush=True)
        require_in_game_dir(gm["video"], cfg["game_dir"], f"{gm['game_id']} video")
        for g, bgr in iter_frames_from_segments(
            Path(cfg["game_dir"]),
            cfg["segments"],
            frames,
            int(cfg.get("video_rotation") or 0),  # from the game.json read once
            strict=True,
        ):
            h, w = bgr.shape[:2]
            bx, by = labels[g]
            diam = float(
                geom.expected_ball_diameter_px(np.asarray([(bx, by)], float))[0]
            )
            side = max(a.min_box, 1.2 * diam)
            tiles = []
            # positive: ball at a random position inside the tile (not always centred)
            ox = int(np.clip(bx - rng.uniform(0.15, 0.85) * TILE, 0, w - TILE))
            oy = int(np.clip(by - rng.uniform(0.15, 0.85) * TILE, 0, h - TILE))
            tiles.append((ox, oy, True))
            # negative: same frame (one game ball), field band, clear of the ball
            for _ in range(a.neg_per_frame):
                for _try in range(20):
                    nx = int(rng.uniform(0, w - TILE))
                    ny = int(rng.uniform(max(0, y_lo), max(1, min(h, y_hi) - TILE)))
                    if not (
                        nx - 40 <= bx <= nx + TILE + 40
                        and ny - 40 <= by <= ny + TILE + 40
                    ):
                        tiles.append((nx, ny, False))
                        break
            for ox, oy, pos in tiles:
                fname = f"{gm['game_id']}_{g}_{ox}_{oy}.jpg"
                cv2.imwrite(
                    str(out / split / fname),
                    bgr[oy : oy + TILE, ox : ox + TILE],
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
                coco[split]["images"].append(
                    {
                        "id": n_img,
                        "file_name": fname,
                        "width": TILE,
                        "height": TILE,
                        # identity inside the record, never parsed from the file name
                        "game_id": gm["game_id"],
                        "frame": int(g),
                    }
                )
                if pos:
                    x0, y0 = bx - ox - side / 2, by - oy - side / 2
                    coco[split]["annotations"].append(
                        {
                            "id": n_ann,
                            "image_id": n_img,
                            "category_id": 0,
                            "bbox": [
                                round(x0, 1),
                                round(y0, 1),
                                round(side, 1),
                                round(side, 1),
                            ],
                            "area": round(side * side, 1),
                            "iscrowd": 0,
                        }
                    )
                    n_ann += 1
                n_img += 1
    for s, d in coco.items():
        (out / s / "_annotations.coco.json").write_text(json.dumps(d))
    # build_reference_label_games dropped the listed rows (logged); record the list and what it
    # dropped per game
    (out / MANIFEST).write_text(
        json.dumps(
            {
                "schema": "detr_arms_tiles/1",
                "args": {k: v for k, v in vars(a).items() if k != "func"},
                "tile": TILE,
                "excluded_targets": _exclusion_record(excl),
                "provenance": dd.NON_CLEAN if a.allow_reference_track else dd.CLEAN,
                # built with round 12's guarded recording resolver, under this held-out list
                "tile_lineage": TILE_LINEAGE,
                "held_out_games_sha256": held_out_digest(),
                "link_records": link_records,
                "segment_frame_counts": frame_counts,
                "label_sources_sha256": sources,
                "images_sha256": {
                    s: _images_digest(out, s, d["images"]) for s, d in coco.items()
                },
                "annotations_sha256": {
                    s: _sha256(out / s / "_annotations.coco.json") for s in coco
                },
                "counts": {
                    s: [len(d["images"]), len(d["annotations"])]
                    for s, d in coco.items()
                },
                "games": {
                    s: sorted({im["game_id"] for im in d["images"]})
                    for s, d in coco.items()
                },
            },
            indent=1,
        )
    )
    # the rfdetr trainer expects a test split; it is the val split (held-out game stays held out)
    test = out / "test"
    test.mkdir(exist_ok=True)
    for im in coco["valid"]["images"]:
        dst = test / im["file_name"]
        if not dst.exists():
            dst.write_bytes((out / "valid" / im["file_name"]).read_bytes())
    (test / "_annotations.coco.json").write_text(json.dumps(coco["valid"]))
    print(
        f"tiles: train {len(coco['train']['images'])} imgs / {len(coco['train']['annotations'])} balls, "
        f"valid {len(coco['valid']['images'])} / {len(coco['valid']['annotations'])} -> {out}"
    )


def _video(game_dir: Path) -> str:
    """The game's video file (rotation lookup only), as build_label_crops resolves it."""
    from training.cli.build_label_crops import game_config  # noqa: PLC0415

    gc = game_config(game_dir)
    if not gc:
        raise SystemExit(f"no usable game.json/video in {game_dir}")
    return gc["video"]


def cmd_train_rfdetr(a) -> None:
    import rfdetr  # noqa: PLC0415

    verify_tile_manifest(Path(a.tiles))  # exclusion ruling, gate games, unchanged tiles
    # the variant's NATIVE resolution unless overridden (Small = 512, patch 16 x 2 windows: the
    # exporter needs a multiple of 32, so 560 trains but cannot ship); inference constructs the
    # same class without a resolution, so training and inference agree
    kw: dict = {"resolution": a.resolution} if a.resolution else {}
    with ExitStack() as stack:
        # a pretrained base or a published run, from its private checked copy: train() reads
        # the initial weights again, and must read the checked bytes. Omitted: the variant's
        # default from rfdetr's cache, through the same check (never opened unchecked)
        path, _digest = stack.enter_context(
            checked_weights(a.init_weights)
            if a.init_weights
            else checked_default_weights(a.variant)
        )
        kw["pretrain_weights"] = path
        _train_rfdetr(rfdetr, a, kw)


def _train_rfdetr(rfdetr, a, kw: dict) -> None:
    model = getattr(rfdetr, f"RFDETR{a.variant}")(device=a.device, **kw)
    extra = {"lr_encoder": a.lr_encoder} if a.lr_encoder is not None else {}
    model.train(
        **extra,
        dataset_dir=a.tiles,
        epochs=a.epochs,
        batch_size=a.batch,
        grad_accum_steps=a.accum,
        lr=a.lr,
        output_dir=a.out,
        early_stopping=True,
        early_stopping_patience=a.patience,
        early_stopping_min_delta=a.min_delta,
        num_workers=2,
        device=a.device,
    )


def _dfine_val_recall(
    model, proc, dev, val_dir: Path, thr: float, radius: float
) -> float:
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    d = json.loads((val_dir / "_annotations.coco.json").read_text())
    by_img: dict[int, list] = {}
    for an in d["annotations"]:
        by_img.setdefault(an["image_id"], []).append(an["bbox"])
    hit = n = 0
    for im in d["images"]:
        if im["id"] not in by_img:
            continue
        img = Image.open(val_dir / im["file_name"]).convert("RGB")
        inp = proc(images=img, return_tensors="pt").to(dev)
        with torch.no_grad():
            o = model(**inp)
        r = proc.post_process_object_detection(
            o, threshold=thr, target_sizes=[(TILE, TILE)]
        )[0]
        boxes = r["boxes"].tolist()
        for bx, by, bw, bh in by_img[im["id"]]:
            cx, cy = bx + bw / 2, by + bh / 2
            n += 1
            hit += any(
                abs((b[0] + b[2]) / 2 - cx) <= radius
                and abs((b[1] + b[3]) / 2 - cy) <= radius
                for b in boxes
            )
    return hit / n if n else 0.0


def cmd_train_dfine(a) -> None:
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoImageProcessor,
        AutoModelForObjectDetection,
    )

    torch.manual_seed(0)
    dev = a.device
    _, data = verify_tile_manifest(Path(a.tiles))  # exclusion ruling, gate games
    # a pretrained hub base, or a published run (its private checked copy)
    with checked_model_source(a.base_model) as base:
        proc = AutoImageProcessor.from_pretrained(base)
        model = AutoModelForObjectDetection.from_pretrained(
            base,
            id2label={0: "ball"},
            label2id={"ball": 0},
            ignore_mismatched_sizes=True,
        ).to(dev)
    tiles = Path(a.tiles)
    d = data["train"]
    anns: dict[int, list] = {}
    for an in d["annotations"]:
        anns.setdefault(an["image_id"], []).append(an)
    imgs = d["images"]
    params = [
        {
            "params": [p for n, p in model.named_parameters() if "backbone" in n],
            "lr": a.lr * 0.1,
        },
        {
            "params": [p for n, p in model.named_parameters() if "backbone" not in n],
            "lr": a.lr,
        },
    ]
    opt = torch.optim.AdamW(params, weight_decay=1e-4)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    best = -1.0
    rng = np.random.default_rng(0)
    epoch = 0
    log = []
    while epoch < a.epochs and time.time() - t0 < a.max_minutes * 60:
        model.train()
        order = rng.permutation(len(imgs))
        tot = 0.0
        for i in range(0, len(order) - a.batch + 1, a.batch):
            batch = [imgs[j] for j in order[i : i + a.batch]]
            ims = [
                Image.open(tiles / "train" / b["file_name"]).convert("RGB")
                for b in batch
            ]
            targets = [
                {"image_id": b["id"], "annotations": anns.get(b["id"], [])}
                for b in batch
            ]
            enc = proc(images=ims, annotations=targets, return_tensors="pt")
            labels = [{k: v.to(dev) for k, v in t.items()} for t in enc["labels"]]
            loss = model(pixel_values=enc["pixel_values"].to(dev), labels=labels).loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            opt.step()
            tot += float(loss)
            if time.time() - t0 > a.max_minutes * 60:
                break
        model.eval()
        rec = _dfine_val_recall(model, proc, dev, tiles / "valid", 0.3, 8.0)
        epoch += 1
        log.append(
            {
                "epoch": epoch,
                "loss": round(tot, 2),
                "val_recall": round(rec, 3),
                "min": round((time.time() - t0) / 60, 1),
            }
        )
        print(json.dumps(log[-1]), flush=True)
        if rec > best:
            best = rec
            model.save_pretrained(out / "best")
            proc.save_pretrained(out / "best")
    (out / "train_log.json").write_text(
        json.dumps({"best_val_recall": best, "epochs": log}, indent=1)
    )


def _yolox_batch(images: dict, items, anns, inp: int, rng, augment: bool):
    """Tiles -> (BGR 0-255 float [B,3,inp,inp], targets [B,max,5] cls cx cy w h in input px).
    ``images``: ``{file name: bytes}`` as verified (``verify_tile_manifest``)."""
    import cv2  # noqa: PLC0415

    def augment_hsv(img, hgain=5, sgain=30, vgain=30):
        """YOLOX's HSV jitter (hue +-5, saturation and value +-30), in place."""
        d = rng.uniform(-1, 1, 3) * [hgain, sgain, vgain]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + d[0]) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] + d[1], 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] + d[2], 0, 255)
        cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR, dst=img)

    xs, ts = [], []
    for im in items:
        bgr = cv2.imdecode(
            np.frombuffer(images[im["file_name"]], np.uint8), cv2.IMREAD_COLOR
        )
        if (
            bgr is None
            or bgr.shape[:2] != (TILE, TILE)
            or (im["height"], im["width"]) != (TILE, TILE)
        ):
            raise SystemExit(f"{im['file_name']}: not a decodable {TILE} px tile")
        h, w = bgr.shape[:2]
        sx, sy = inp / w, inp / h
        bgr = cv2.resize(bgr, (inp, inp), interpolation=cv2.INTER_LINEAR)
        boxes = [
            [0.0, (bx + bw / 2) * sx, (by + bh / 2) * sy, bw * sx, bh * sy]
            for bx, by, bw, bh in (an["bbox"] for an in anns.get(im["id"], []))
        ]
        if augment:
            augment_hsv(bgr)  # in place: hue / saturation / value jitter
            if rng.random() < 0.5:  # horizontal flip
                bgr = bgr[:, ::-1]
                boxes = [[c, inp - cx, cy, bw, bh] for c, cx, cy, bw, bh in boxes]
        xs.append(np.ascontiguousarray(bgr.transpose(2, 0, 1), np.float32))
        ts.append(boxes)
    n = max(1, max(len(b) for b in ts))
    tgt = np.zeros((len(ts), n, 5), np.float32)
    for i, b in enumerate(ts):
        if b:
            tgt[i, : len(b)] = b
    return np.stack(xs), tgt


NEG_FIRE_BUDGET = 0.10  # checkpoint criterion: at most 10% of negative val tiles fire


def val_recall_at_budget(pos_hits, neg_max, budget: float = NEG_FIRE_BUDGET):
    """The pre-declared checkpoint criterion (EXP-BALL-81). ``neg_max``: each negative
    validation tile's top score. ``pos_hits``: for each validation ball, the top score of any
    detection within the radius of it. The threshold ``t`` is the lowest at which at most
    ``budget`` of the negative tiles have a detection >= t; returns ``(recall at t, t)``. An
    epoch that fires everywhere gets a high ``t`` and so a low recall."""
    neg = np.sort(np.asarray(neg_max, float))
    if not len(neg):
        raise SystemExit("validation has no negative tile: the criterion needs them")
    k = int(np.floor(budget * len(neg)))  # this many negatives may fire
    t = float(np.nextafter(neg[len(neg) - k - 1], np.inf)) if k < len(neg) else 0.0
    ph = np.asarray(pos_hits, float)
    return float((ph >= t).mean()), t


def _yolox_val_recall(model, images: dict, d: dict, dev, inp: int, radius: float):
    """Validation pass: ``(recall at the negative-tile budget, its threshold, recall at score
    >= 0.3, share of tiles whose top detection lies outside the tile: a divergence check)``.
    "Within ``radius``" is Euclidean distance in tile px from the ball's centre."""
    import torch  # noqa: PLC0415

    anns: dict[int, list] = {}
    for an in d["annotations"]:
        anns.setdefault(an["image_id"], []).append(an)
    if not any(im["id"] in anns for im in d["images"]):
        raise SystemExit("validation has no tile with a ball")
    pos_hits: list[float] = []
    neg_max: list[float] = []
    outside = 0
    model.eval()
    ims = d["images"]
    for i in range(0, len(ims), 16):
        items = ims[i : i + 16]
        x, _ = _yolox_batch(images, items, anns, inp, None, False)
        with torch.no_grad():
            o = model(torch.from_numpy(x).to(dev)).cpu().numpy()
        if not np.isfinite(o).all():
            raise SystemExit("non-finite validation outputs")
        for im, p in zip(items, o, strict=True):
            s = inp / im["width"]
            sc = p[:, 4] * p[:, 5]
            top = p[int(np.argmax(sc))]
            outside += not (0 <= top[0] <= inp and 0 <= top[1] <= inp)
            if im["id"] not in anns:
                neg_max.append(float(sc.max()))
                continue
            for an in anns[im["id"]]:
                bx, by, bw, bh = an["bbox"]
                cx, cy = (bx + bw / 2) * s, (by + bh / 2) * s
                near = np.hypot(p[:, 0] - cx, p[:, 1] - cy) <= radius * s
                pos_hits.append(float(sc[near].max()) if near.any() else 0.0)
    rec, t = val_recall_at_budget(pos_hits, neg_max)
    rec03 = float((np.asarray(pos_hits) >= 0.3).mean())
    counts = {
        "pos_n": len(pos_hits),
        "pos_hit": int((np.asarray(pos_hits) >= t).sum()),
        "neg_n": len(neg_max),
        "neg_fire": int((np.asarray(neg_max) >= t).sum()),
    }
    return rec, t, rec03, outside / len(ims), counts


def _forbid_cpu_assignment(head) -> None:
    """YOLOX 0.3.0's loss catches a CUDA out-of-memory error in target assignment and retries
    on the CPU (``get_assignments(..., "cpu")``). A silent fallback is not allowed: refuse."""
    orig = head.get_assignments

    def guarded(*args, **kw):
        if kw.get("mode") == "cpu" or (args and args[-1] == "cpu"):
            raise SystemExit(
                "YOLOX fell back to the CPU for target assignment (CUDA out of memory); "
                "refusing. Lower --batch."
            )
        return orig(*args, **kw)

    head.get_assignments = guarded


def _yolox_pins(a) -> dict | None:
    """The plan's pins for a production run (all four required unless --max-images, a smoke
    test): full sha256 of each split's annotations and the exact game set of each split."""
    keys = (
        "expect_train_sha",
        "expect_valid_sha",
        "expect_train_games",
        "expect_val_games",
    )
    given = [getattr(a, k) is not None for k in keys]
    if any(given) and not all(given):
        raise SystemExit("give all four --expect-* pins or none")
    if not all(given):
        if a.max_images == 0:
            raise SystemExit(
                "a production run needs --expect-train-sha, --expect-valid-sha, "
                "--expect-train-games and --expect-val-games (the plan's pins)"
            )
        return None
    for k in keys[:2]:
        if not re.fullmatch(r"[0-9a-f]{64}", getattr(a, k)):
            raise SystemExit(f"--{k.replace('_', '-')}: a full sha256 (64 hex)")
    expect = {
        "train_sha": a.expect_train_sha,
        "valid_sha": a.expect_valid_sha,
        "train_games": a.expect_train_games,
        "val_games": a.expect_val_games,
    }
    return expect


PRECISIONS = ("fp32", "bf16")


def device_gpu_name(dev: str) -> str | None:
    """The name of the GPU ``dev`` (``cuda`` or ``cuda:N``) runs on; None off CUDA."""
    import torch  # noqa: PLC0415

    if not dev.startswith("cuda"):
        return None
    if not torch.cuda.is_available():
        raise SystemExit(f"--device {dev} but no CUDA device")
    return torch.cuda.get_device_name(torch.device(dev))


def require_expected_gpu(a) -> None:
    """``--expect-gpu``: refuse unless the run's own device (``--device``, index included) is
    that GPU. Checked before the tile set is read or copied, and again in the trainer
    (review round 5a, finding 5)."""
    want = getattr(a, "expect_gpu", None)
    if want is None:
        return
    got = device_gpu_name(a.device)
    if got != want:
        raise SystemExit(f"--expect-gpu {want!r}: this run's device is {got!r}")


def train_precision(mode: str, dev: str) -> dict:
    """Set torch's float modes for ``train-yolox`` and return the record kept in the
    checkpoint's meta. ``fp32``: TF32 off for matmul and cuDNN (cuDNN allows TF32 by default, so
    an Ampere-or-later card would otherwise compute convolutions in TF32). ``bf16``: TF32 on and
    the training forward and loss under bf16 autocast, CUDA only and only on a GPU that supports
    bf16; validation runs outside autocast, so the checkpoint choice is made in fp32 (TF32
    matmul aside), and the EMA weights saved are fp32."""
    import torch  # noqa: PLC0415

    if mode not in PRECISIONS:
        raise SystemExit(f"--precision {mode}: one of {PRECISIONS}")
    bf16 = mode == "bf16"
    if bf16 and not (
        dev.startswith("cuda")
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    ):
        raise SystemExit("--precision bf16 needs a CUDA GPU that supports bf16")
    torch.set_float32_matmul_precision("high" if bf16 else "highest")
    torch.backends.cuda.matmul.allow_tf32 = bf16
    torch.backends.cudnn.allow_tf32 = bf16
    return {
        "mode": mode,
        "autocast": "bfloat16" if bf16 else None,
        "tf32": bf16,
        "torch": torch.__version__,
        "gpu": device_gpu_name(dev),
    }


class _fp32_math:
    """Full fp32 for the block (TF32 off for matmul and cuDNN), restored after: validation in
    bf16 mode chooses the checkpoint and feeds the tolerance check, so it must not round
    differently from an fp32 run's (review round 4, finding 4)."""

    def __enter__(self):
        import torch  # noqa: PLC0415

        self.saved = (
            torch.get_float32_matmul_precision(),
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
        )
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def __exit__(self, *exc):
        import torch  # noqa: PLC0415

        torch.set_float32_matmul_precision(self.saved[0])
        torch.backends.cuda.matmul.allow_tf32 = self.saved[1]
        torch.backends.cudnn.allow_tf32 = self.saved[2]


def cmd_train_yolox(a) -> None:
    """Fine-tune YOLOX-Tiny (official ``yolox`` package, Apache-2.0; COCO init) on the tiles.

    The same tile dataset and validation recall as the other arms. Product 560 px tiles are
    resized to ``--input`` (640). Augmentation: HSV jitter and horizontal flip only. Mosaic and
    mixup are off, because they shrink or blend a ball that is 4-8 px. SGD as YOLOX's recipe
    (momentum 0.9, nesterov, wd 5e-4, lr 0.01 per 64 images), quadratic warm-up over 5 epochs (at
    least 1,000 steps), cosine decay, EMA weights; it hard-fails on a non-finite loss or when most
    validation tiles' top detection falls outside the tile (divergence). The best EMA checkpoint by validation recall is saved as ``best.pth``."""
    import io  # noqa: PLC0415
    import math  # noqa: PLC0415

    import torch  # noqa: PLC0415
    from yolox.utils import ModelEMA  # noqa: PLC0415

    from training.cli.clean_label_proposals import build_yolox  # noqa: PLC0415

    torch.manual_seed(0)
    dev = a.device
    tiles = Path(a.tiles)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        # a checkpoint or log left by another run must never pass as this run's
        raise SystemExit(f"{out} is not empty; use a new --out")
    out.mkdir(parents=True, exist_ok=True)
    expect = _yolox_pins(a)
    images: dict = {}  # the verified bytes; training decodes these, never the files again
    manifest, data = verify_tile_manifest(tiles, expect, images)
    init_blob = Path(a.coco_init).read_bytes()  # hashed and loaded from the same bytes
    meta = {
        "tiles": str(tiles),
        "tile_manifest": manifest,
        "train_ann_sha256": manifest["annotations_sha256"]["train"],
        "valid_ann_sha256": manifest["annotations_sha256"]["valid"],
        "coco_init_sha256": hashlib.sha256(init_blob).hexdigest(),
        "input": a.input,
        "args": vars(a),
    }
    if a.expect_init_sha != COCO_INIT_SHA256:
        raise SystemExit(
            f"--expect-init-sha {a.expect_init_sha}: train-yolox starts only from the "
            f"official COCO weights ({COCO_INIT_SHA256}); a legacy checkpoint's ancestry "
            "is not certified (round 12)"
        )
    if meta["coco_init_sha256"] != COCO_INIT_SHA256:
        raise SystemExit(
            f"{a.coco_init}: not the pinned COCO weights (sha256 mismatch)"
        )
    if dev.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda but no CUDA device")
    require_expected_gpu(a)
    meta["precision"] = train_precision(a.precision, dev)
    bf16 = a.precision == "bf16"
    model, info = build_yolox(init_blob, trained=False, name=a.coco_init)
    _forbid_cpu_assignment(model.head)
    meta["init"] = info
    model.to(dev)
    d = data["train"]
    anns: dict[int, list] = {}
    for an in d["annotations"]:
        anns.setdefault(an["image_id"], []).append(an)
    imgs = d["images"]
    if a.max_images:
        imgs = imgs[: a.max_images]
    if len(imgs) < a.batch:
        raise SystemExit(f"{len(imgs)} training tiles, fewer than one batch")
    groups: list[list] = [[], [], []]  # no decay (bn, bias) / decayed weights / other
    for mod in model.modules():
        if hasattr(mod, "bias") and isinstance(mod.bias, torch.nn.Parameter):
            groups[2].append(mod.bias)
        if isinstance(mod, torch.nn.BatchNorm2d):
            groups[0].append(mod.weight)
        elif hasattr(mod, "weight") and isinstance(mod.weight, torch.nn.Parameter):
            groups[1].append(mod.weight)
    lr0 = 0.01 * a.batch / 64 * a.lr_scale
    opt = torch.optim.SGD(groups[0], lr=lr0, momentum=0.9, nesterov=True)
    opt.add_param_group({"params": groups[1], "weight_decay": 5e-4})
    opt.add_param_group({"params": groups[2]})
    ema = ModelEMA(model, 0.9998)
    steps_per_epoch = max(1, len(imgs) // a.batch)
    total = steps_per_epoch * a.epochs
    rng = np.random.default_rng(0)
    t0 = time.time()
    best, log, step, capped = -1.0, [], 0, False
    best_sha = None
    for epoch in range(1, a.epochs + 1):
        model.train()
        order = rng.permutation(len(imgs))
        tot, done = 0.0, 0
        for i in range(steps_per_epoch):
            # the cap is checked BEFORE every step, so no step starts past it
            if time.time() - t0 > a.max_minutes * 60:
                capped = True
                break
            items = [imgs[j] for j in order[i * a.batch : (i + 1) * a.batch]]
            x, tgt = _yolox_batch(images["train"], items, anns, a.input, rng, True)
            # YOLOX's warm-up: quadratic over its first epochs (here at least 1,000 steps)
            warm = max(1000, a.warmup_epochs * steps_per_epoch)
            lr = (
                lr0 * ((step + 1) / warm) ** 2
                if step < warm
                else lr0
                * 0.5
                * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            )
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                loss = model(torch.from_numpy(x).to(dev), torch.from_numpy(tgt).to(dev))
            opt.zero_grad()
            loss["total_loss"].backward()
            opt.step()
            ema.update(model)
            lv = float(loss["total_loss"].detach())
            if not math.isfinite(lv):
                raise SystemExit(f"non-finite training loss at epoch {epoch}, step {i}")
            tot += lv
            step += 1
            done += 1
        if capped and done == 0:
            break  # no step ran in this epoch: nothing new to validate
        with _fp32_math():  # validation is full fp32 in every precision mode
            rec, thr, rec03, outside, counts = _yolox_val_recall(
                ema.ema, images["valid"], data["valid"], dev, a.input, 8.0
            )
        log.append(
            {
                "epoch": epoch,
                "loss": round(tot / max(1, done), 3),
                # the epoch's mean training loss, unrounded (the precision check reads it)
                "loss_exact": tot / max(1, done),
                "steps": done,
                "val_recall_at_budget": round(rec, 3),
                "budget_threshold": round(thr, 4),
                # exact values and counts: the checkpoint choice uses these
                "val_recall_exact": rec,
                "budget_threshold_exact": thr,
                **{f"val_{k}": v for k, v in counts.items()},
                "val_recall_at_0.3": round(rec03, 3),
                "top_outside_tile": round(outside, 3),
                "lr": round(lr, 6),
                "min": round((time.time() - t0) / 60, 1),
            }
        )
        print(json.dumps(log[-1]), flush=True)
        if outside > 0.5:
            (out / "train_log.json").write_text(json.dumps({"diverged": log}, indent=1))
            raise SystemExit(
                f"diverged: {outside:.0%} of validation tiles' top detections lie outside the "
                f"tile at epoch {epoch}"
            )
        if rec > best:
            best = rec
            buf = io.BytesIO()
            torch.save({"model": ema.ema.state_dict(), "meta": meta}, buf)
            blob = buf.getvalue()
            best_sha = hashlib.sha256(blob).hexdigest()
            (out / "best.pth.tmp").write_bytes(blob)
            os.replace(out / "best.pth.tmp", out / "best.pth")
        # and AFTER the epoch's validation: a run whose last step or validation ends past the
        # cap is a capped run, even on its final epoch
        if time.time() - t0 > a.max_minutes * 60:
            capped = True
        if capped:
            break
    # the completion record, written last: consumers (YOLOXLabeler) require it and the hash
    tmp = out / "train_log.json.tmp"
    tmp.write_text(
        json.dumps(
            {
                "complete": True,
                "stopped_by_time_cap": capped,
                # a smoke subset or an unfinished schedule is not a production proposer
                "partial": bool(capped or a.max_images),
                "max_images": a.max_images,
                "criterion": f"recall within 8 px at <= {NEG_FIRE_BUDGET:.0%} negative tiles firing",
                "best_val_recall": best,
                "best_sha256": best_sha,
                "epochs": log,
                "meta": meta,
            },
            indent=1,
        )
    )
    os.replace(tmp, out / "train_log.json")
    if capped:
        raise SystemExit(
            f"stopped by the {a.max_minutes:g}-minute cap: best.pth is a partial checkpoint "
            "(recorded as partial; the labeler refuses it)"
        )


PRECISION_TOL = {"epoch": 5, "recall_drop": 0.03, "loss_rel": 0.05}


def precision_check(fp32_log: dict, bf16_log: dict) -> dict:
    """EXP-BALL-81's pre-declared bf16 tolerance check, on the two short runs' train_log.json:
    both complete, not partial, with finite losses, made from the same tiles, init and arguments
    except ``--precision`` and ``--out``. bf16 passes if, at epoch 5, its exact validation recall
    is at most 0.03 below fp32's, and its exact mean training loss over epoch 5's steps is within
    5% of fp32's epoch-5 mean (|L_bf16 - L_fp32| <= 0.05 L_fp32). Anything that cannot be
    evaluated refuses (SystemExit); a failed tolerance returns ``use: fp32``."""
    import math  # noqa: PLC0415

    ep = PRECISION_TOL["epoch"]
    rows = {}
    for name, lg, mode in (("fp32", fp32_log, "fp32"), ("bf16", bf16_log, "bf16")):
        if not lg.get("complete") or lg.get("partial") or lg.get("stopped_by_time_cap"):
            raise SystemExit(f"{name} run: not a complete, non-partial run")
        if (lg["meta"].get("precision") or {}).get("mode") != mode:
            raise SystemExit(
                f"{name} run: trained with precision {lg['meta'].get('precision')}"
            )
        by = {e["epoch"]: e for e in lg["epochs"]}
        if ep not in by or "loss_exact" not in by[ep]:
            raise SystemExit(f"{name} run: no epoch {ep} with an exact loss")
        if not all(math.isfinite(e.get("loss_exact", e["loss"])) for e in lg["epochs"]):
            raise SystemExit(f"{name} run: a non-finite loss")
        rows[name] = by[ep]
    m32, m16 = fp32_log["meta"], bf16_log["meta"]
    # the source tile set, by its verified manifest (annotations AND image digests): each run
    # trains on its own private copy, so the copy's path (args.tiles, meta.tiles) differs by
    # design and is not compared (review round 5a, findings 3 and 4)
    for k in ("train_ann_sha256", "valid_ann_sha256", "coco_init_sha256", "input"):
        if m32.get(k) != m16.get(k):
            raise SystemExit(f"the two runs differ in {k}")
    t32, t16 = m32.get("tile_manifest"), m16.get("tile_manifest")
    if not t32 or not (t32.get("images_sha256") or {}).get("train"):
        raise SystemExit("the fp32 run records no tile manifest with image digests")
    if t32 != t16:
        diff = sorted(
            k
            for k in (t32.keys() | (t16 or {}).keys())
            if t32.get(k) != (t16 or {}).get(k)
        )
        raise SystemExit(
            f"the two runs trained on other tiles: manifest differs in {diff}"
        )
    skip = {"precision", "out", "tiles"}
    a32 = {k: v for k, v in m32["args"].items() if k not in skip}
    a16 = {k: v for k, v in m16["args"].items() if k not in skip}
    if a32 != a16:
        diff = sorted(k for k in a32.keys() | a16.keys() if a32.get(k) != a16.get(k))
        raise SystemExit(f"the two runs differ in arguments {diff}")
    r32, r16 = rows["fp32"]["val_recall_exact"], rows["bf16"]["val_recall_exact"]
    l32, l16 = rows["fp32"]["loss_exact"], rows["bf16"]["loss_exact"]
    # exact arithmetic on the stored values: float subtraction and products can round a
    # difference just over the limit onto it (review round 5a, finding 2)
    from fractions import Fraction  # noqa: PLC0415

    F = Fraction
    recall_ok = F(r16) >= F(r32) - F(str(PRECISION_TOL["recall_drop"]))
    loss_ok = abs(F(l16) - F(l32)) <= F(str(PRECISION_TOL["loss_rel"])) * F(l32)
    return {
        "rule": PRECISION_TOL,
        "fp32": {"val_recall_exact": r32, "loss_exact": l32},
        "bf16": {"val_recall_exact": r16, "loss_exact": l16},
        "recall_ok": recall_ok,
        "loss_ok": loss_ok,
        "use": "bf16" if recall_ok and loss_ok else "fp32",
    }


def cmd_precision_check(a) -> None:
    """Writes the check's record and exits 0 if step 3 uses bf16, 3 if it uses fp32. Any other
    exit (a refusal) means STOP: step 3 does not run in either mode."""
    res = precision_check(
        json.loads(Path(a.fp32_log).read_text(encoding="utf-8")),
        json.loads(Path(a.bf16_log).read_text(encoding="utf-8")),
    )
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists")
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    if res["use"] != "bf16":
        sys.exit(3)


def cmd_bench(a) -> None:
    """Detection-only latency for one 8K frame (decode excluded), GPU and CPU, plus model size."""
    import torch  # noqa: PLC0415

    from training.cli import clean_label_proposals as clp  # noqa: PLC0415
    from training.data_prep.segment_decode import (  # noqa: PLC0415
        iter_frames_from_segments,
    )
    from training.data_prep.warped_dataset import (  # noqa: PLC0415
        resolve_video_rotation,
    )

    gd = Path(a.game_dir)
    gj = clp.load_game(gd)
    segs = gj["segments"]
    g0 = int(segs[0]["global_offset"]) + 2000
    frames = [
        g
        for g, _ in zip(
            range(g0, g0 + a.frames * 40, 40), range(a.frames), strict=False
        )
    ]
    imgs = [
        bgr
        for _, bgr in iter_frames_from_segments(
            gd,
            segs,
            frames,
            resolve_video_rotation(_video(gd), gj.get("video_rotation")),
            strict=True,
        )
    ]
    res: dict = {"arm": a.arm, "frames": len(imgs)}
    size = 0
    for p in a.size_paths:
        pp = Path(p)
        size += (
            sum(f.stat().st_size for f in pp.rglob("*") if f.is_file())
            if pp.is_dir()
            else pp.stat().st_size
        )
    res["model_mb"] = round(size / 1e6, 1)
    for dev in ("cuda", "cpu"):
        if dev == "cuda" and not torch.cuda.is_available():
            continue
        fn = _bench_fn(a, dev, gj)
        fn(imgs[0])  # warm-up
        t = time.time()
        for im in imgs:
            fn(im)
        if dev == "cuda":
            torch.cuda.synchronize()
        res[f"ms_per_frame_{dev}"] = round(1000 * (time.time() - t) / len(imgs))
        print(json.dumps(res), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


def _bench_fn(a, dev, gj):
    import cv2  # noqa: PLC0415

    from training.cli import clean_label_proposals as clp  # noqa: PLC0415

    if a.arm == "heatmap":
        from training.cli.eval_detector import infer_band  # noqa: PLC0415
        from training.data_prep.heatmap_dataset import (  # noqa: PLC0415
            _dewarp_mask_gray,
            _far_margin_polygon,
            _native_iso_warp,
        )
        from training.models.heatmap_net import (
            load_detector_checkpoint,  # noqa: PLC0415
        )
        from training.world_model.eval import extract_peaks  # noqa: PLC0415

        model, meta = load_detector_checkpoint(a.weights, device=dev)
        poly = gj["field_polygon"]
        state: dict = {}

        def run(bgr):
            # same per-frame work as eval_detector: dewarp+mask, 3-frame stack (+geo plane), band
            # inference, peaks. Frames are benchmarked in isolation, so the stack repeats one frame.
            if "warp" not in state:
                h, w = bgr.shape[:2]
                fp = _far_margin_polygon(poly, 400.0)
                warp = _native_iso_warp(fp, w, h, None)
                mask = np.zeros(warp.shape, np.uint8)
                cv2.fillPoly(mask, [warp.points(fp).astype(np.int32)], 255)
                geo = None
                if meta.get("encoding") == "gray3geo":
                    from video_grouper.inference.ball_detector import (  # noqa: PLC0415
                        band_geo_plane,
                    )

                    geo = band_geo_plane(np.asarray(poly, float), warp)
                state.update(warp=warp, mask=mask, geo=geo)
            g = _dewarp_mask_gray(bgr, state["warp"], state["mask"], None)
            stack = np.stack((g, g, g), 0).astype(np.float32) / 255.0
            if state["geo"] is not None:
                stack = np.concatenate([stack, state["geo"][None]], axis=0)
            hm = infer_band(model, dev, stack, 2560, 256)
            return extract_peaks(hm, top_k=24, threshold=0.1, min_distance=3)

        return run

    if a.arm == "rfdetr":
        lab = clp.RFDETRLabeler(0.05, a.weights, a.variant, device=dev)
    else:
        lab = clp.DFINELabeler(0.05, a.weights, device=dev)
    rect = None

    def run(bgr):
        nonlocal rect
        h, w = bgr.shape[:2]
        if rect is None:
            rect = clp.field_band_rect(gj["field_polygon"], w, h)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tl = clp.tiles(rect, a.tile, 64)
        crops = [
            np.ascontiguousarray(rgb[y : y + a.tile, x : x + a.tile]) for x, y in tl
        ]
        for i in range(0, len(crops), 8):
            lab.detect(crops[i : i + 8])

    return run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tiles")
    t.add_argument("--roots", nargs="+", default=["F:/Heat_2012s", "F:/Flash_2013s"])
    t.add_argument("--detections-dir", required=True)
    t.add_argument("--human-src", default="human")
    t.add_argument("--games", nargs="+", required=True)
    t.add_argument("--val", nargs="+", required=True)
    t.add_argument("--holdout", nargs="+", required=True)
    t.add_argument("--base-stride", type=int, default=4)
    t.add_argument("--direct-labels", action="store_true", help="the default")
    t.add_argument("--allow-reference-track", action="store_true")
    t.add_argument("--max-per-game", type=int, default=2500)
    t.add_argument("--neg-per-frame", type=int, default=1)
    t.add_argument("--min-box", type=float, default=8.0)
    t.add_argument("--out", required=True)
    fc = sub.add_parser("frame-counts")
    fc.add_argument("--game-dirs", nargs="+", required=True)
    fc.add_argument("--out", required=True)
    t.add_argument(
        "--frame-counts-only",
        action="store_true",
        help="only check every segment's frame count against game.json (demux, no decode); "
        "writes <out>.frame_counts.json",
    )
    t.add_argument(
        "--expect-link-pins",
        default=None,
        help="TSV: game_id, props_sha256, play_set_sha256, nearmid_set_sha256 per linked game",
    )
    t.add_argument(
        "--expect-link-recipe",
        default=None,
        help="the link arguments each record must carry, e.g. min_k=1,min_backed=6,...",
    )
    r = sub.add_parser("train-rfdetr")
    r.add_argument("--device", default="cuda")
    r.add_argument("--resolution", type=int, default=0, help="0 = the variant's native")
    r.add_argument("--tiles", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--variant", default="Small")
    r.add_argument("--epochs", type=int, default=30)
    r.add_argument("--batch", type=int, default=4)
    r.add_argument("--accum", type=int, default=4)
    r.add_argument("--lr", type=float, default=1e-4)
    r.add_argument(
        "--patience",
        type=int,
        default=10,
        help="early stop after this many epochs without val mAP50-95 improving by --min-delta",
    )
    r.add_argument("--min-delta", type=float, default=0.001)
    r.add_argument(
        "--lr-encoder",
        type=float,
        default=None,
        help="backbone LR (rfdetr's default is 1.5x --lr)",
    )
    r.add_argument(
        "--init-weights",
        default=None,
        help="start from this checkpoint (e.g. a lower-LR second stage from a plateau)",
    )
    f = sub.add_parser("train-dfine")
    f.add_argument("--device", default="cuda")
    f.add_argument("--tiles", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--base-model", default="ustc-community/dfine-small-coco")
    f.add_argument("--epochs", type=int, default=30)
    f.add_argument("--max-minutes", type=float, default=90.0)
    f.add_argument("--batch", type=int, default=4)
    f.add_argument("--lr", type=float, default=1e-4)
    y = sub.add_parser("train-yolox")
    y.add_argument("--device", default="cuda")
    y.add_argument("--tiles", required=True)
    y.add_argument("--out", required=True)
    y.add_argument("--coco-init", required=True, help="official COCO yolox_tiny.pth")
    y.add_argument(
        "--expect-init-sha",
        default=COCO_INIT_SHA256,
        help="sha256 of the official COCO yolox_tiny.pth (YOLOX release 0.1.1rc0)",
    )
    y.add_argument("--input", type=int, default=640)
    y.add_argument("--epochs", type=int, default=40)
    y.add_argument("--max-minutes", type=float, default=240.0)
    y.add_argument("--batch", type=int, default=16)
    y.add_argument("--lr-scale", type=float, default=1.0)
    y.add_argument("--warmup-epochs", type=int, default=5)
    y.add_argument("--max-images", type=int, default=0, help="smoke tests only")
    y.add_argument(
        "--expect-gpu",
        default=None,
        help="refuse unless torch reports exactly this CUDA device name",
    )
    y.add_argument(
        "--precision",
        choices=PRECISIONS,
        default="fp32",
        help="fp32: TF32 off everywhere; bf16: bf16 autocast for the training step with TF32 on "
        "(validation and the saved EMA weights stay fp32). EXP-BALL-81 amendment 2026-12-06",
    )
    y.add_argument(
        "--expect-train-sha", default=None, help="the train annotations' full sha256"
    )
    y.add_argument(
        "--expect-valid-sha", default=None, help="the valid annotations' full sha256"
    )
    y.add_argument(
        "--expect-train-games", nargs="+", default=None, help="exact training game set"
    )
    y.add_argument(
        "--expect-val-games", nargs="+", default=None, help="exact validation game set"
    )
    pc = sub.add_parser("precision-check")
    pc.add_argument("--fp32-log", required=True, help="the fp32 run's train_log.json")
    pc.add_argument("--bf16-log", required=True, help="the bf16 run's train_log.json")
    pc.add_argument("--out", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--arm", choices=("heatmap", "rfdetr", "dfine"), required=True)
    b.add_argument("--weights", default=None)
    b.add_argument("--variant", default="Base")
    b.add_argument("--tile", type=int, default=640)
    b.add_argument("--game-dir", required=True)
    b.add_argument("--frames", type=int, default=3)
    b.add_argument("--size-paths", nargs="*", default=[])
    b.add_argument("--out", default=None)
    a = ap.parse_args()
    if getattr(a, "direct_labels", False) and getattr(
        a, "allow_reference_track", False
    ):
        raise SystemExit("--direct-labels and --allow-reference-track are exclusive")
    if a.cmd.startswith("train-"):
        train_on_unchanged_tiles(
            {
                "train-rfdetr": cmd_train_rfdetr,
                "train-dfine": cmd_train_dfine,
                "train-yolox": cmd_train_yolox,
            }[a.cmd],
            a,
        )
        return
    {
        "tiles": cmd_tiles,
        "bench": cmd_bench,
        "frame-counts": cmd_frame_counts,
        "precision-check": cmd_precision_check,
    }[a.cmd](a)


def train_on_unchanged_tiles(train, a) -> None:
    """Train on a private, verified copy of the tile set and publish only a verified run.

    1. Verify the tile set (``before``: the manifest and its pinned hashes).
    2. Copy it to ``<out>.tiles-<pid>`` (beside the run, never inside it: YOLOX needs an empty
       ``--out``) and verify the COPY against ``before``: the trainers (RF-DETR reads its
       dataset directory throughout) read only bytes that match the manifest, and nothing
       outside the run can change them. A failed setup removes the copy.
    3. Train with ``--out`` pointed at ``<out>.staging-<pid>``. Every checkpoint, log and
       completion record is written there, never at the requested path.
    4. Verify the copy again, then remove it. Any failure (a changed or missing file, any
       error, an interrupt) rejects the run: staging is renamed ``<out>.REJECTED-<pid>`` with
       REJECTED.txt, and the requested ``--out`` never exists. A hard kill leaves the two
       pid-named directories and no ``--out``.
    5. Otherwise ``published.json`` (the real tile and out paths) is written into staging,
       which is then renamed to ``--out`` in one step (a sibling, so the same volume). A crash
       between the two leaves staging and no ``--out``: nothing is published."""
    import shutil  # noqa: PLC0415

    final = Path(a.out)
    if final.exists():
        raise SystemExit(
            f"{final} exists; use a new --out (a run is published only once)"
        )
    require_expected_gpu(a)  # before any tile is read or copied
    staging = final.with_name(f"{final.name}.staging-{os.getpid()}")
    # the tile copy sits BESIDE staging, never in it: a trainer may require an empty --out
    copy = final.with_name(f"{final.name}.tiles-{os.getpid()}")
    for p in (staging, copy):
        if p.exists():
            shutil.rmtree(p)
    tiles = Path(a.tiles)
    before, _ = verify_tile_manifest(tiles)
    try:
        # test/ is the validation split again: copied from the copy's own verified valid/
        # (its own files, so nothing done through one name changes the other)
        shutil.copytree(
            tiles, copy, ignore=lambda d, names: ["test"] if Path(d) == tiles else []
        )
        if (tiles / "test").is_dir():
            shutil.copytree(copy / "valid", copy / "test")
        copied, _ = verify_tile_manifest(copy)
        if copied != before:
            raise SystemExit(f"{tiles}: changed while it was copied; refusing")
        staging.mkdir(parents=True)
    except BaseException:
        shutil.rmtree(
            copy, ignore_errors=True
        )  # nothing of a refused setup stays behind
        raise
    try:
        train(_with(a, tiles=str(copy), out=str(staging)))
        after, _ = verify_tile_manifest(copy)
        why = None if after == before else "its manifest changed"
    except BaseException as e:  # any failure, even a missing file, rejects the run
        why = f"{type(e).__name__}: {e}"
        err: BaseException | None = e
    else:
        err = None
    if not why:
        cks = checkpoint_digests(staging)
        if not any(
            Path(k).suffix in WEIGHT_SUFFIXES and (staging / k).stat().st_size > 0
            for k in cks
        ):
            why, err = "the trainer wrote no checkpoint", None
        else:
            # every weights file must load (checklist 10: validate with the loader before
            # publishing): non-empty bytes that hold no tensors reject the run
            try:
                for k in cks:
                    if Path(k).suffix in WEIGHT_SUFFIXES:
                        require_loadable_weights(staging / k)
                # and into the model its consumers build, with their strict loaders
                require_product_loads(a, staging, cks)
            except (Exception, SystemExit) as e:  # noqa: BLE001 (loaders refuse via SystemExit)
                why, err = f"a checkpoint does not load: {e}", e
    if why:
        shutil.rmtree(copy, ignore_errors=True)
        _reject_run(staging, final, why, err, tiles, copy)
    # the trainers recorded the private paths: name the real ones beside them. A failure
    # here (the record or the rename) rejects the run like any other: no published.json
    # stays in an unpublished directory, and the loaders refuse a staging path anyway
    published = staging / "published.json"
    try:
        published.write_text(
            json.dumps(
                {
                    "tiles": str(tiles),
                    "out": str(final),
                    "trained_on_verified_copy_of_tiles": True,
                    "manifest_annotations_sha256": before.get("annotations_sha256"),
                    "manifest_images_sha256": before.get("images_sha256"),
                    "checkpoints": cks,
                    # the list its tiles were built under (the reader re-checks it)
                    "excluded_targets": before.get("excluded_targets"),
                    # its tiles passed the current held-out check (_check_gate_holdout)
                    "held_out_games_sha256": held_out_digest(),
                    "private_paths": {"tiles": str(copy), "out": str(staging)},
                },
                indent=1,
            ),
            encoding="utf-8",
        )
        staging.replace(final)
    except BaseException as e:
        published.unlink(missing_ok=True)
        shutil.rmtree(copy, ignore_errors=True)
        _reject_run(
            staging,
            final,
            f"publication failed: {type(e).__name__}: {e}",
            e,
            tiles,
            copy,
        )
    try:
        shutil.rmtree(copy)
    except OSError as e:
        # the run IS published; the leftover copy is inert (no loader reads a .tiles-* path)
        print(
            f"published {final}; the private tile copy {copy} could not be removed ({e}): "
            "delete it by hand",
            flush=True,
        )


def _reject_run(
    staging: Path, final: Path, why: str, err, tiles: Path, copy: Path
) -> None:
    """Mark the run rejected and stop: REJECTED.txt in it, renamed ``<out>.REJECTED-<pid>``
    (it keeps its staging name if even that rename fails; loaders refuse both)."""
    rejected = final.with_name(f"{final.name}.REJECTED-{os.getpid()}")
    where = staging
    try:
        (staging / "REJECTED.txt").write_text(
            f"rejected ({why}); no checkpoint here may be used\n", encoding="utf-8"
        )
        staging.replace(rejected)
        where = rejected
    except OSError:
        pass
    left = (
        f"; the private tile copy {copy} could not be removed" if copy.exists() else ""
    )
    raise SystemExit(
        f"training on {tiles} rejected ({why}); nothing published at {final} "
        f"(the run is in {where}){left}"
    ) from err


def _with(a, **kw):
    """A copy of the argparse namespace with ``kw`` set (the caller's ``a`` is unchanged)."""
    return argparse.Namespace(**(vars(a) | kw))


if __name__ == "__main__":
    main()
