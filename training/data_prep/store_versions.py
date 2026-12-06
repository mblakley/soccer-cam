"""Immutable, versioned crop-store indexes — every dataset state is reproducible.

Why (EXP-BALL-55): ``crops_reolink`` was mutated IN PLACE by successive mining
rounds, so "the store" silently changed identity between runs — an entire
experiment batch trained on hn5's data while believing it was hn4's, and the
only recovery path was an ad-hoc backup file the miner happened to write.

Rules enforced here:

- ``index_vN.json`` files are IMMUTABLE snapshots. Freezing identical content
  twice returns the same version (content-addressed by sha, not by count).
- Since review round 8 (DECISIONS 2026-12-05 (g)) no store is appended to at all: every
  build is a NEW directory (``staging_for`` / ``stage_from`` -> ``publish_store``) with a
  completion record (``require_complete_store``), and its one version is ``index_v1.json``.
- ``index.json`` stays the CURRENT alias, so every existing reader keeps working.
  Older stores were mutated with :func:`freeze_index` on both sides of each edit; no
  writer mutates a store any more.
- Consumers (datasets → trainers → checkpoints) record ``(version, sha)`` so
  every artifact knows exactly which data produced it.
- Crop ``.npy`` files are never deleted; ``index_vN.json`` files are never
  edited.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


def canonical_sha(obj) -> str:
    """Content hash of an index (key-order independent, 16 hex chars)."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def _versions(store: Path) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for p in store.glob("index_v*.json"):
        m = re.fullmatch(r"index_v(\d+)\.json", p.name)
        if m:
            out[int(m.group(1))] = p
    return out


def freeze_index(store) -> tuple[int, str]:
    """Pin the store's current ``index.json`` as an immutable ``index_vN.json``.

    Idempotent: if the current content already matches a pinned version, that
    version is returned. Returns ``(version, sha)``; on an unwritable store the
    version is 0 (= "unpinned") so read-only consumers still work — callers
    surface that in their logs.
    """
    store = Path(store)
    cur = json.loads((store / "index.json").read_text())
    sha = canonical_sha(cur)
    vers = _versions(store)
    for n in sorted(vers):
        if canonical_sha(json.loads(vers[n].read_text())) == sha:
            return n, sha
    n = max(vers, default=0) + 1
    try:
        tmp = store / f"index_v{n}.json.tmp"
        tmp.write_text(json.dumps(cur))
        tmp.replace(store / f"index_v{n}.json")
    except OSError:
        return 0, sha
    return n, sha


def resolve_index(store, version: int | None = None) -> tuple[dict | list, int, str]:
    """Load a pinned index: ``(data, version, sha)``.

    ``version=None`` freezes and uses the CURRENT ``index.json`` — the default
    path automatically pins provenance for every run. An explicit ``version``
    loads that exact immutable snapshot regardless of later mutations.
    """
    store = Path(store)
    if version is None:
        n, sha = freeze_index(store)
        if n == 0:  # unwritable store: one read of the current index, hashed as parsed
            data = json.loads((store / "index.json").read_text())
            return data, 0, canonical_sha(data)
        # the pinned snapshot, never index.json again: index.json may have been replaced
        # since freeze_index read it, and the data must be the bytes the version names
        version = n
    p = store / f"index_v{version}.json"
    data = json.loads(p.read_text())
    return data, version, canonical_sha(data)


# ---------------------------------------------------------------------------
# Immutable stores (DECISIONS 2026-12-05 (g), review round 8): no store is ever appended to.
# Every build writes a NEW directory: staged under a private name, validated, given a
# completion record and renamed into place. A published store is never changed.

STORE_RECORD = "store_complete.json"
CROP_DIGESTS = "crops_sha256.json"


# recorded by size and modification time, not hashed: recordings (GBs) a build decodes
VIDEO_SUFFIXES = (".mp4", ".dav", ".mkv", ".avi")


def file_inputs(paths) -> dict:
    """The identity of every file a build reads: ``{resolved path: sha256}``, or for a video
    ``{"size", "mtime_ns"}``. Paths are resolved, so two spellings of one file are one key."""
    out = {}
    for p in paths:
        f = Path(p).resolve()
        if not f.is_file():
            raise SystemExit(f"{p}: a build input that is not a file; refusing")
        if f.suffix.lower() in VIDEO_SUFFIXES:
            st = f.stat()
            out[str(f)] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
        else:
            out[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
    return dict(sorted(out.items()))


def clip_input_paths(clip) -> list[Path]:
    """The files a crop build may decode for one ``clip``: the clip, the ``game.json``
    beside it, and every per-segment ``{seg}.mp4`` that game.json lists (the builders decode
    those in place of the clip when they are present). Only files that exist."""
    import json  # noqa: PLC0415

    cp = Path(str(clip or ""))
    if not cp.is_absolute():
        return []
    gdir = cp if cp.is_dir() else cp.parent
    out = [cp] if cp.is_file() else []
    gj = gdir / "game.json"
    if gj.is_file():
        out.append(gj)
        try:
            segs = json.loads(gj.read_text(encoding="utf-8", errors="ignore")).get(
                "segments"
            )
        except ValueError:
            segs = None
        for s in segs or []:
            p = gdir / f"{s.get('seg')}.mp4" if isinstance(s, dict) else None
            if p is not None and p.is_file():
                out.append(p)
    return out


def require_same_inputs(before: dict, after: dict, what: str) -> dict:
    """``after`` (the inputs a finished build used, hashed again) must each have been hashed,
    unchanged, in ``before`` (taken before the build read anything). Returns ``after``."""
    changed = sorted(k for k in after if before.get(k) != after[k])
    if changed:
        raise SystemExit(
            f"{what}: {len(changed)} build input(s) changed while it was built (first: "
            f"{changed[0]}); refusing"
        )
    return after


def require_inputs_unchanged(inputs: dict, what: str) -> None:
    """Refuse when any recorded build input changed (a corrected verdict, a new exclusion
    list, a moved polygon, a re-encoded video): the store was built from other data."""
    if not isinstance(inputs, dict) or not inputs:
        raise SystemExit(f"{what}: records no build inputs; build a new store")
    now = file_inputs(inputs)
    changed = sorted(k for k in inputs if now.get(k) != inputs[k])
    if changed:
        raise SystemExit(
            f"{what}: {len(changed)} build input(s) changed since it was built (first: "
            f"{changed[0]}); build a new store"
        )


def staging_for(final) -> Path:
    """A private staging directory for a store about to be built at ``final``. Refuses when
    ``final`` exists: a published store is never rebuilt in place."""
    import os  # noqa: PLC0415

    final = Path(final)
    if final.exists():
        raise SystemExit(
            f"{final} exists: a store is never changed after it is built (DECISIONS "
            "2026-12-05 (g)); build into a new directory"
        )
    staging = final.parent / f"{final.name}.staging-{os.getpid()}"
    staging.mkdir(parents=True)
    return staging


def stage_from(base, final) -> Path:
    """A staging directory for a store derived from the published store ``base``: its index
    copied and its crops linked (a published store's files never change; copied where links
    are not supported)."""
    import os  # noqa: PLC0415
    import shutil  # noqa: PLC0415

    base = Path(base)
    checked = load_verified_store(base)  # its index and crop bytes, checked once
    staging = staging_for(final)
    try:
        (staging / "crops").mkdir()
        for f in (base / "crops").iterdir():
            try:
                os.link(f, staging / "crops" / f.name)
            except OSError:
                shutil.copy2(f, staging / "crops" / f.name)
        (staging / "index.json").write_bytes(checked["index_bytes"])
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return staging


def publish_store(staging, final, record: dict) -> None:
    """Give a validated staging store its completion record (the sha256 of its index.json and
    of its crop digests, plus ``record``), the sha256 of every crop (``crops_sha256.json``)
    and its one version (``index_v1.json``), then rename it to ``final``. A crop changed
    after publication (here, or through a store that links it) fails
    ``require_complete_store(verify_crops=True)``. A failure removes the
    staging directory: nothing half-built is left to be read."""
    import os  # noqa: PLC0415
    import shutil  # noqa: PLC0415

    staging, final = Path(staging), Path(final)
    try:
        blob = (staging / "index.json").read_bytes()
        (staging / "index_v1.json").write_bytes(blob)
        crops = staging / "crops"
        digests = (
            {
                f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                for f in sorted(crops.iterdir())
            }
            if crops.is_dir()
            else {}
        )
        dblob = json.dumps(digests, sort_keys=True).encode("utf-8")
        (staging / CROP_DIGESTS).write_bytes(dblob)
        rec = {
            **record,
            "name": final.name,  # a staging directory left by a killed publish is not it
            "index_sha256": hashlib.sha256(blob).hexdigest(),
            "crops_sha256": hashlib.sha256(dblob).hexdigest(),
        }
        (staging / STORE_RECORD).write_text(json.dumps(rec, indent=1))
        if final.exists():
            raise SystemExit(f"{final} appeared while the store was built; refusing")
        os.replace(staging, final)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def load_verified_store(store) -> dict:
    """What a trainer reads, each file read ONCE and checked against the completion record:
    ``{"record", "index" (parsed from the checked bytes), "index_sha256", "crop_digests"}``.
    Every crop the index names is re-hashed here, and the digests go to the dataset so
    each crop read during training is checked again (a write through a hard link after
    this point is refused at that read, never trained on)."""
    store = Path(store)
    rp = store / STORE_RECORD
    if not rp.is_file():
        raise SystemExit(
            f"{store}: no {STORE_RECORD} (built before stores were immutable, or never "
            "finished); build a new store"
        )
    rec = json.loads(rp.read_text(encoding="utf-8"))
    _require_published_name(store, rec)
    blob = (store / "index.json").read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    if rec.get("index_sha256") != sha:
        raise SystemExit(
            f"{store}: index.json changed after the store was built; refusing"
        )
    dblob = (
        (store / CROP_DIGESTS).read_bytes() if (store / CROP_DIGESTS).is_file() else b""
    )
    if (
        not rec.get("crops_sha256")
        or hashlib.sha256(dblob).hexdigest() != rec["crops_sha256"]
    ):
        raise SystemExit(f"{store}: its crop digests are missing or changed; refusing")
    digests = json.loads(dblob)
    index = json.loads(blob)
    items = index["items"] if isinstance(index, dict) else index
    _require_crop_bytes(store, [it["file"] for it in items], digests)
    return {
        "record": rec,
        "index": index,
        "index_bytes": blob,
        "index_sha256": sha,
        "crop_digests": digests,
    }


def _require_published_name(store: Path, rec: dict) -> None:
    """A completion record is written in staging, just before the rename: a store read under
    any other name (a staging directory a killed publish left) never finished."""
    if rec.get("name") != Path(store).resolve().name:
        raise SystemExit(
            f"{store}: its completion record names {rec.get('name')!r}; a publication that "
            "never finished (or a renamed store). Build a new store"
        )


def _require_crop_bytes(store: Path, files, digests: dict) -> None:
    bad = [
        f
        for f in files
        if digests.get(f) is None
        or not (store / "crops" / f).is_file()
        or hashlib.sha256((store / "crops" / f).read_bytes()).hexdigest() != digests[f]
    ]
    if bad:
        raise SystemExit(
            f"{store}: {len(bad)} crop(s) missing or changed since the store was built "
            f"(first: {bad[0]}); refusing"
        )


def require_uniform_crops(store) -> tuple:
    """Every crop of a store being built has one shape (read from each .npy header, not
    the data): base crops with a geo channel and 3-channel human crops cannot share a batch,
    and are refused before publication, not at the first training batch."""
    import numpy as np  # noqa: PLC0415

    shapes: dict[tuple, str] = {}
    for f in sorted((Path(store) / "crops").glob("*.npy")):
        shapes.setdefault(tuple(np.load(f, mmap_mode="r").shape), f.name)
    if len(shapes) > 1:
        raise SystemExit(
            f"{store}: crops of {len(shapes)} shapes ({shapes}); one store, one shape"
        )
    return next(iter(shapes), ())


def read_checked_crop(path, digest: str):
    """A crop's array from bytes read once and checked against ``digest``."""
    import io  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    blob = Path(path).read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise RuntimeError(
            f"{path}: changed since its store was built; refusing to train on it"
        )
    return np.load(io.BytesIO(blob))


def require_complete_store(store, verify_crops: bool = False) -> dict:
    """A store's completion record, refused unless it exists and names the bytes of its
    index.json and of its crop digests: a store built before stores were immutable, or never
    finished, or changed after it was built is never read. ``verify_crops``: also re-hash
    every crop its index names against those digests (the trainer does, before training)."""
    store = Path(store)
    rp = store / STORE_RECORD
    if not rp.is_file():
        raise SystemExit(
            f"{store}: no {STORE_RECORD} (built before stores were immutable, or never "
            "finished); build a new store"
        )
    rec = json.loads(rp.read_text(encoding="utf-8"))
    _require_published_name(store, rec)
    got = hashlib.sha256((store / "index.json").read_bytes()).hexdigest()
    if rec.get("index_sha256") != got:
        raise SystemExit(
            f"{store}: index.json changed after the store was built; refusing"
        )
    dp = store / CROP_DIGESTS
    dblob = dp.read_bytes() if dp.is_file() else b""
    if (
        not rec.get("crops_sha256")
        or hashlib.sha256(dblob).hexdigest() != rec["crops_sha256"]
    ):
        raise SystemExit(f"{store}: its crop digests are missing or changed; refusing")
    if verify_crops:  # every crop the record names, not only the index's
        digests = json.loads(dblob)
        _require_crop_bytes(store, sorted(digests), digests)
    return rec
