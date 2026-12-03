"""On-disk cache of downloaded model files, keyed by their sha256.

Two kinds of file go through here:

- a **licensed** model's encrypted artifact (ciphertext only: it is decrypted in
  memory on every run, exactly as when it is downloaded, so nothing plaintext of a
  licensed model ever touches disk);
- the **public model**, a plaintext ``.onnx`` published openly with a pinned
  sha256.

A file is only ever cached under the sha256 the caller expected *and* verified, so
the cache can never hand back bytes nobody vouched for. Every read re-hashes the
file; a mismatch (corruption, tampering, a partial copy) deletes it and reports a
miss, so the caller simply downloads again. Writes go to a temp file in the same
directory and are renamed into place, so a crash never leaves a half-written
entry under a real name. Each ``group`` (a licensed model key, or the public
model) keeps its ``keep`` most recently used entries; older ones are deleted.

No sha256, no cache: a caller without an expected hash downloads every time.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_KEEP = 2
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_INDEX = "index.json"
_CHUNK = 1 << 20


class ModelCacheError(RuntimeError):
    """A downloaded file did not match its expected sha256."""


def normalize_sha256(value: str | None) -> str | None:
    """Lowercase hex sha256, or ``None`` when absent or malformed."""
    if not value or not isinstance(value, str):
        return None
    sha = value.strip().lower()
    return sha if _SHA_RE.match(sha) else None


def cache_dir(storage_path: str | os.PathLike) -> Path:
    """The cache directory under soccer-cam's shared-data root."""
    return Path(storage_path) / "model_cache"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelCache:
    def __init__(self, root: str | os.PathLike, keep: int = DEFAULT_KEEP):
        if keep < 1:
            raise ValueError("keep must be at least 1")
        self.root = Path(root)
        self.keep = keep

    # -- paths ---------------------------------------------------------------

    def path_for(self, sha256: str, suffix: str) -> Path:
        sha = normalize_sha256(sha256)
        if sha is None:
            raise ValueError("not a sha256 hex digest")
        if not re.match(r"^\.[a-z0-9]{1,8}$", suffix):
            raise ValueError("suffix must look like '.enc' or '.onnx'")
        return self.root / f"{sha}{suffix}"

    # -- read ----------------------------------------------------------------

    def lookup(self, sha256: str, suffix: str, group: str) -> Path | None:
        """The cached file for ``sha256`` if present and intact, else ``None``.

        A file whose contents no longer hash to its name is deleted.
        """
        path = self.path_for(sha256, suffix)
        if not path.is_file():
            return None
        try:
            actual = _sha256_file(path)
        except OSError as exc:
            logger.warning("model cache: cannot read %s (%s)", path.name, exc)
            return None
        if actual != normalize_sha256(sha256):
            logger.warning("model cache: %s is corrupt; discarding it", path.name)
            self._unlink(path)
            return None
        self._touch(group, path.name)
        return path

    # -- write ---------------------------------------------------------------

    def store_bytes(self, sha256: str, suffix: str, group: str, data: bytes) -> Path:
        """Verify ``data`` against ``sha256`` and cache it atomically."""
        expected = normalize_sha256(sha256)
        if expected is None:
            raise ValueError("not a sha256 hex digest")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ModelCacheError("downloaded file does not match its expected SHA-256")

        def write(f) -> None:
            f.write(data)

        return self._commit(expected, suffix, group, write)

    def store_stream(
        self,
        sha256: str,
        suffix: str,
        group: str,
        write_chunks: Callable[[Callable[[bytes], None]], None],
    ) -> Path:
        """Stream a download into the cache, verifying the hash as it arrives.

        ``write_chunks(sink)`` calls ``sink(chunk)`` for each chunk. On a hash
        mismatch nothing is kept and :class:`ModelCacheError` is raised.
        """
        expected = normalize_sha256(sha256)
        if expected is None:
            raise ValueError("not a sha256 hex digest")
        h = hashlib.sha256()

        def write(f) -> None:
            def sink(chunk: bytes) -> None:
                h.update(chunk)
                f.write(chunk)

            write_chunks(sink)
            if h.hexdigest() != expected:
                raise ModelCacheError(
                    "downloaded file does not match its expected SHA-256"
                )

        return self._commit(expected, suffix, group, write)

    def _commit(self, sha: str, suffix: str, group: str, write) -> Path:
        final = self.path_for(sha, suffix)
        self.root.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".partial-", dir=self.root)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as f:
                write(f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, final)
        except BaseException:
            self._unlink(tmp)
            raise
        self._touch(group, final.name)
        self._prune(group)
        return final

    # -- bookkeeping ---------------------------------------------------------

    def _read_index(self) -> dict[str, dict[str, float]]:
        try:
            raw = json.loads((self.root / _INDEX).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(raw, dict):
            return {}
        return {
            g: {n: float(t) for n, t in entries.items() if isinstance(t, int | float)}
            for g, entries in raw.items()
            if isinstance(entries, dict)
        }

    def _write_index(self, index: dict[str, dict[str, float]]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".index-", dir=self.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(index, f, sort_keys=True)
            os.replace(tmp_name, self.root / _INDEX)
        except OSError as exc:
            self._unlink(Path(tmp_name))
            logger.warning("model cache: cannot update index (%s)", exc)

    def _touch(self, group: str, name: str) -> None:
        index = self._read_index()
        index.setdefault(group, {})[name] = time.time()
        self._write_index(index)

    def _prune(self, group: str) -> None:
        index = self._read_index()
        entries = index.get(group, {})
        newest_first = sorted(entries, key=lambda n: entries[n], reverse=True)
        stale = newest_first[self.keep :]
        if not stale:
            return
        for name in stale:
            del entries[name]
            # Another group may still use the same file (same sha256).
            if not any(name in other for other in index.values()):
                self._unlink(self.root / name)
        self._write_index(index)

    @staticmethod
    def _unlink(path: Path) -> None:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("model cache: cannot delete %s (%s)", path.name, exc)


def fetch_public_model(
    url: str,
    sha256: str,
    cache: ModelCache,
    group: str = "public",
    http_client=None,
) -> Path:
    """Path to the openly published model at ``url``, verified against ``sha256``.

    A cache hit makes no network call. A miss streams the file into the cache,
    verifying it on the way; a wrong hash keeps nothing and raises
    :class:`ModelCacheError`. Network problems raise ``RuntimeError`` naming the
    status or error type only.
    """
    import httpx

    sha = normalize_sha256(sha256)
    if sha is None:
        raise ValueError("the public model needs a pinned 64-character sha256")
    hit = cache.lookup(sha, ".onnx", group)
    if hit is not None:
        return hit

    logger.info("Downloading the public model (%s...)", sha[:12])
    client = http_client or httpx.Client(timeout=120.0, follow_redirects=True)

    def write_chunks(sink) -> None:
        try:
            with client.stream("GET", url, follow_redirects=True) as resp:
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"Public model download failed (HTTP {resp.status_code})"
                    )
                for chunk in resp.iter_bytes(_CHUNK):
                    sink(chunk)
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Public model download failed ({type(exc).__name__})"
            ) from None

    try:
        return cache.store_stream(sha, ".onnx", group, write_chunks)
    finally:
        if http_client is None:
            client.close()
