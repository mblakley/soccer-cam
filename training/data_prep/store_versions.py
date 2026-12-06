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
from contextlib import contextmanager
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


# per game directory, append-only: each recording's full sha256, computed once (a JSONL
# sidecar beside the segments, like the game's other per-game records)
MEDIA_DIGESTS = "media_sha256.jsonl"
SAMPLE_BYTES = 4 << 20  # first, middle and last 4 MiB


def _sampled_sha256(f: Path, size: int) -> str:
    h = hashlib.sha256(str(size).encode())
    with open(f, "rb") as fh:
        for off in sorted(
            {0, max(0, size // 2 - SAMPLE_BYTES // 2), max(0, size - SAMPLE_BYTES)}
        ):
            fh.seek(off)
            h.update(fh.read(SAMPLE_BYTES))
    return h.hexdigest()


def _full_sha256(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _append_row(side: Path, row: dict) -> None:
    """Append one JSON row on a line of its own (after a half-written row a killed append
    left, a newline first: the new row is never glued onto it)."""
    with open(side, "ab") as fh:
        if fh.tell() > 0:
            with open(side, "rb") as rd:
                rd.seek(-1, 2)
                if rd.read(1) != b"\n":
                    fh.write(b"\n")
        fh.write((json.dumps(row) + "\n").encode("utf-8"))


LOCK_TIMEOUT_S = 1800  # a first full hash of a long game, under another build's lock
_HEX64 = re.compile(r"[0-9a-f]{64}")


@contextmanager
def _sidecar_lock(side: Path):
    """Exclusive ``media_sha256.jsonl.lock`` (created atomically) around a sidecar's scan,
    hash and append: two builds never both write a first entry, and nothing reads a row
    another is writing. Waits up to :data:`LOCK_TIMEOUT_S`, then refuses (naming the lock)."""
    import os  # noqa: PLC0415
    import time  # noqa: PLC0415

    lock = side.with_name(side.name + ".lock")
    t0 = time.monotonic()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except (FileExistsError, PermissionError):
            # Windows: a lock file pending deletion (still open elsewhere) refuses creation
            # with access denied; waited for like a held lock
            if time.monotonic() - t0 > LOCK_TIMEOUT_S:
                raise SystemExit(
                    f"{lock}: held for over {LOCK_TIMEOUT_S}s; another build is hashing "
                    "this game's recordings, or one died holding it (remove it only once no "
                    "build is running)"
                ) from None
            time.sleep(0.2)
            continue
        os.write(fd, f"{os.getpid()} {time.strftime('%Y-%m-%dT%H:%M:%S')}".encode())
        os.close(fd)
        break
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def _media_rows(side: Path, name: str) -> list[dict]:
    """The sidecar's rows for recording ``name``, in order, each checked: a row that is not
    JSON (a killed append) is skipped; a JSON row for ``name`` that lacks a valid field is
    refused. The rows must agree: a digest differs from the one before it only in a row
    re-attested with a reason, and two rows with one digest have one size and sampled hash
    (a row pairing new bytes' size or sample with an old digest is refused)."""
    rows: list[dict] = []
    if side.is_file():
        for line in side.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line) if line.strip() else None
            except ValueError:
                continue  # half-written by a killed append: no entry
            if not isinstance(row, dict) or row.get("file") != name:
                continue
            ok = (
                isinstance(row.get("size"), int)
                and isinstance(row.get("mtime_ns"), int)
                and isinstance(row.get("sampled"), str)
                and _HEX64.fullmatch(row["sampled"])
                and isinstance(row.get("sha256"), str)
                and _HEX64.fullmatch(row["sha256"])
                and (
                    "reattested" not in row
                    or (
                        isinstance(row["reattested"], str) and row["reattested"].strip()
                    )
                )
            )
            if not ok:
                raise SystemExit(
                    f"{side}: a malformed row for {name} ({row}); refusing"
                )
            rows.append(row)
    by_sha: dict[str, tuple] = {}
    for k, row in enumerate(rows):
        if k and row["sha256"] != rows[k - 1]["sha256"] and not row.get("reattested"):
            raise SystemExit(
                f"{side}: {name} has conflicting digests ({rows[k - 1]['sha256']} then "
                f"{row['sha256']}) with no re-attestation; refusing"
            )
        shape = (row["size"], row["sampled"])
        if by_sha.setdefault(row["sha256"], shape) != shape:
            raise SystemExit(
                f"{side}: {name}: a row pairs size/sample {shape} with digest "
                f"{row['sha256']}, recorded earlier for other bytes; refusing"
            )
    return rows


def video_identity(path) -> dict:
    """A recording's identity: its full sha256, computed ONCE and kept in the game dir's
    append-only ``media_sha256.jsonl`` (scan, hash and append under its lock); each later
    check reads only size, mtime and a sampled hash (first, middle, last 4 MiB). Any mismatch
    with the latest entry forces a full re-hash, and a changed full hash is refused (the
    recording is not the one recorded) unless an operator re-attested it. A symlinked
    recording, or one whose resolved directory is not its directory's, is refused: the
    decoder would read media from elsewhere while the game is read from here."""
    import os  # noqa: PLC0415
    import time  # noqa: PLC0415

    f = Path(os.path.abspath(path))
    real = Path(os.path.realpath(f))
    if f.is_symlink() or real.parent != Path(os.path.realpath(f.parent)):
        raise SystemExit(f"{f}: a linked recording ({real}); refusing")
    side = f.parent / MEDIA_DIGESTS
    # the common case reads only: the latest row matches size, mtime and sample. Nothing is
    # appended, so no lock is taken (a read-only share verifies too); anything else rescans,
    # hashes and appends under the lock
    st = f.stat()
    sampled = _sampled_sha256(f, st.st_size)
    rows = _media_rows(side, f.name)
    if rows and (rows[-1]["size"], rows[-1]["mtime_ns"], rows[-1]["sampled"]) == (
        st.st_size,
        st.st_mtime_ns,
        sampled,
    ):
        return {
            "resolved": str(real),
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "sha256": rows[-1]["sha256"],
        }
    with _sidecar_lock(side):
        st = f.stat()
        sampled = _sampled_sha256(f, st.st_size)
        rows = _media_rows(side, f.name)
        rec = rows[-1] if rows else None
        same = rec is not None and (
            rec["size"],
            rec["mtime_ns"],
            rec["sampled"],
        ) == (st.st_size, st.st_mtime_ns, sampled)
        if same:
            sha = rec["sha256"]
        else:
            sha = _full_sha256(f)
            # the bytes hashed are the bytes on disk now: a recording written to while it was
            # hashed (size, mtime or sample moved) is refused, never recorded
            st2 = f.stat()
            if (st2.st_size, st2.st_mtime_ns, _sampled_sha256(f, st2.st_size)) != (
                st.st_size,
                st.st_mtime_ns,
                sampled,
            ):
                raise SystemExit(
                    f"{f}: the recording changed while it was hashed; refusing"
                )
            if rec is not None and rec["sha256"] != sha:
                raise SystemExit(
                    f"{f}: the recording changed since its full sha256 was recorded in "
                    f"{side} ({rec['sha256']} -> {sha}); refusing. If the change is "
                    "deliberate, re-attest it (store_versions.reattest_recording)"
                )
            row = {
                "file": f.name,
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "sampled": sampled,
                "sha256": sha,
                "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            if rec is not None and (rec["size"], rec["sampled"]) != (
                st.st_size,
                sampled,
            ):
                raise SystemExit(
                    f"{f}: same full sha256 as recorded but another size or sample; refusing"
                )
            _append_row(side, row)
    return {
        "resolved": str(real),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "sha256": sha,
    }


def reattest_recording(path, reason: str) -> dict:
    """An operator's deliberate acceptance of a recording whose bytes changed (re-combined,
    re-trimmed): appends its new full sha256 to ``media_sha256.jsonl`` with ``reason``
    (under the sidecar's lock). Stores built from the old bytes stay refused (their recorded
    sha differs); new builds read the new bytes. Run by hand, never by a build:
    ``uv run python -c "from training.data_prep.store_versions import reattest_recording as
    r; r('<video>', '<why>')"``."""
    import os  # noqa: PLC0415
    import time  # noqa: PLC0415

    if not reason or not reason.strip():
        raise SystemExit("a re-attestation needs its reason")
    f = Path(os.path.abspath(path))
    side = f.parent / MEDIA_DIGESTS
    with _sidecar_lock(side):
        _media_rows(side, f.name)  # the history it extends must itself be consistent
        st = f.stat()
        row = {
            "file": f.name,
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "sampled": _sampled_sha256(f, st.st_size),
            "sha256": _full_sha256(f),
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "reattested": reason,
        }
        _append_row(side, row)
    return row


def file_inputs(paths, blobs: dict | None = None) -> dict:
    """The identity of every file a build reads, keyed by the path as discovered (absolute,
    not resolved): ``{"resolved", "sha256"}``, the resolved target included so a link
    retargeted later is caught; a recording by :func:`video_identity`. ``blobs``: bytes the
    caller already read (and parsed) for a path, hashed instead of read again."""
    import os  # noqa: PLC0415

    got = {os.path.abspath(k): v for k, v in (blobs or {}).items()}
    out = {}
    for p in paths:
        key = os.path.abspath(p)
        f = Path(key)
        if not f.is_file():
            raise SystemExit(f"{p}: a build input that is not a file; refusing")
        if f.suffix.lower() in VIDEO_SUFFIXES:
            out[key] = video_identity(f)
        else:
            b = got[key] if key in got else f.read_bytes()
            out[key] = {
                "resolved": os.path.realpath(f),
                "sha256": hashlib.sha256(b).hexdigest(),
            }
    return dict(sorted(out.items()))


class ReadOnce(dict):
    """The bytes of each small build input (game.json, manifest.json, labels.json), keyed by
    absolute path, read at most ONCE: what is hashed into the inputs record is what the build
    parses. After :meth:`seal` (the pre-build hash is done), a path not read before refuses:
    nothing enters a build without being hashed first (Review gate round 10)."""

    sealed = False

    def read(self, path) -> bytes:
        import os  # noqa: PLC0415

        k = os.path.abspath(path)
        if k not in self:
            if self.sealed:
                raise SystemExit(
                    f"{path}: read by the build but not hashed before it; refusing"
                )
            self[k] = Path(k).read_bytes()
        if self[k] is None:
            raise SystemExit(
                f"{path}: already parsed by this build (read once); refusing"
            )
        return self[k]

    def take(self, path) -> bytes:
        """:meth:`read`, then drop the bytes (a large input parsed once is not held for the
        rest of the build); a second read of it refuses."""
        import os  # noqa: PLC0415

        b = self.read(path)
        self[os.path.abspath(path)] = None
        return b

    def seal(self) -> ReadOnce:
        self.sealed = True
        return self


def reader(blobs: ReadOnce | None):
    """``blobs.read``, or a plain file read when the caller keeps no :class:`ReadOnce`."""
    return blobs.read if blobs is not None else (lambda p: Path(p).read_bytes())


def clip_input_paths(clip, blobs: ReadOnce | None = None) -> list[Path]:
    """The files a crop build may decode for one ``clip``: the clip, the ``game.json``
    beside it, and every per-segment ``{seg}.mp4`` that game.json lists (the builders decode
    those in place of the clip when they are present). Only files that exist. A relative
    clip is taken from the working directory, as the decoder opens it. ``blobs``: the
    game.json bytes are read through it, for :func:`file_inputs` to hash and the build to
    parse (read once)."""
    import json  # noqa: PLC0415
    import os  # noqa: PLC0415

    if not clip:
        return []
    cp = Path(os.path.abspath(str(clip)))
    gdir = cp if cp.is_dir() else cp.parent
    out = [cp] if cp.is_file() else []
    if cp.is_dir():
        # a folder clip is probed through one of the game's whole recordings (round 13)
        from training.data_prep.segment_decode import (  # noqa: PLC0415
            GAME_RECORDING_NAMES,
        )

        out += [gdir / n for n in GAME_RECORDING_NAMES if (gdir / n).is_file()]
        out += sorted(gdir.glob("*-raw.mp4"))
    gj = gdir / "game.json"
    if gj.is_file():
        out.append(gj)
        gb = reader(blobs)(gj)
        try:
            gjd = json.loads(gb.decode("utf-8", errors="ignore"))
            segs = gjd.get("segments")
        except ValueError:
            gjd, segs = {}, None
        if cp.is_dir() and isinstance(gjd, dict):
            # the recording the build probes first (game.json's own, as game_recording finds
            # it); the build's own guard refuses one outside the folder
            from training.data_prep.segment_decode import (
                game_recording,  # noqa: PLC0415
            )

            try:
                rp = game_recording(gdir, gjd, within=True)
            except SystemExit:
                rp = None
            if rp is not None and rp.is_file() and rp not in out:
                out.append(rp)
        for s in segs or []:
            p = gdir / f"{s.get('seg')}.mp4" if isinstance(s, dict) else None
            if p is not None and p.is_file():
                out.append(p)
    return out


def _identity(v):
    """What decides that an input is the same file: its content digest and resolved target
    (a recording's size and mtime only decide whether its full hash is recomputed)."""
    return (v.get("resolved"), v.get("sha256")) if isinstance(v, dict) else v


def require_same_inputs(before: dict, after: dict, what: str) -> dict:
    """``after`` (the inputs a finished build used, hashed again) must be exactly ``before``
    (taken before the build read anything): the same members, each unchanged; a file that
    vanished or appeared is a change. Returns ``after``."""
    changed = sorted(
        k
        for k in set(before) | set(after)
        if k not in before
        or k not in after
        or _identity(before[k]) != _identity(after[k])
    )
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
    if any(not isinstance(v, dict) or "resolved" not in v for v in inputs.values()):
        raise SystemExit(
            f"{what}: its inputs record is from before round 10 (no resolved targets or "
            "full recording hashes); build a new store"
        )
    now = file_inputs(inputs)
    changed = sorted(k for k in inputs if _identity(now.get(k)) != _identity(inputs[k]))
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
        # only the crops the base's record names (a file added to its crops/ later is not
        # part of the verified base, and is not inherited)
        for name in sorted(checked["crop_digests"]):
            f = base / "crops" / name
            try:
                os.link(f, staging / "crops" / f.name)
            except OSError:
                shutil.copy2(f, staging / "crops" / f.name)
        (staging / "index.json").write_bytes(checked["index_bytes"])
        # the base's checked digests: publication refuses an inherited crop whose bytes
        # changed since (a hard link shares any later write to the base's file)
        (staging / INHERITED_DIGESTS).write_text(
            json.dumps(checked["crop_digests"], sort_keys=True)
        )
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return staging


# staging only (removed before publication): the crop digests a derived store inherited
INHERITED_DIGESTS = "inherited_sha256.json"


def publish_store(staging, final, record: dict) -> None:
    """Give a validated staging store its completion record (the sha256 of its index.json and
    of its crop digests, plus ``record``), the sha256 of every crop (``crops_sha256.json``)
    and its one version (``index_v1.json``), then rename it to ``final``. A crop changed
    after publication (here, or through a store that links it) fails
    ``require_complete_store(verify_crops=True)``. A failure removes the
    staging directory: nothing half-built is left to be read."""
    import os  # noqa: PLC0415
    import shutil  # noqa: PLC0415

    from training.data_prep import reference_label_dataset as dd  # noqa: PLC0415

    staging, final = Path(staging), Path(final)
    # every store names the held-out list it was built under (the loader re-checks it)
    record = {**record, "held_out_games_sha256": dd.held_out_digest()}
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
        inh = staging / INHERITED_DIGESTS
        if inh.is_file():
            want = json.loads(inh.read_text(encoding="utf-8"))
            changed = sorted(n for n, d in want.items() if digests.get(n) != d)
            if changed:
                raise SystemExit(
                    f"{final}: {len(changed)} inherited crop(s) changed since the base was "
                    f"checked (first: {changed[0]}); refusing"
                )
            inh.unlink()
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
    from training.data_prep import reference_label_dataset as dd  # noqa: PLC0415

    dd.require_held_out_record(rec.get("held_out_games_sha256"), f"store {store}")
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
