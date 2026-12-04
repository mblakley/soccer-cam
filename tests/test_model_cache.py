"""model_cache: sha256-keyed, verified, atomic cache of downloaded model files."""

from __future__ import annotations

import hashlib
import os
from unittest.mock import MagicMock

import httpx
import pytest

from video_grouper.ball_tracking.model_cache import (
    ModelCache,
    ModelCacheError,
    fetch_public_model,
    normalize_sha256,
)


# Disable root-level autouse fixtures.
@pytest.fixture(autouse=True)
def mock_file_system():
    yield None


@pytest.fixture(autouse=True)
def mock_httpx():
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    yield None


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _files(root) -> list[str]:
    return sorted(p.name for p in root.iterdir() if p.name != "index.json")


class TestNormalize:
    def test_accepts_upper_and_whitespace(self):
        assert normalize_sha256(" " + "AB" * 32 + "\n") == "ab" * 32

    @pytest.mark.parametrize("value", [None, "", "abc", "zz" * 32, 5])
    def test_rejects(self, value):
        assert normalize_sha256(value) is None


class TestStoreAndLookup:
    def test_round_trip(self, tmp_path):
        cache = ModelCache(tmp_path)
        data = b"ciphertext"
        path = cache.store_bytes(_sha(data), ".enc", "m", data)
        assert path.name == f"{_sha(data)}.enc"
        assert cache.lookup(_sha(data), ".enc", "m") == path
        assert path.read_bytes() == data

    def test_miss(self, tmp_path):
        assert ModelCache(tmp_path).lookup(_sha(b"x"), ".enc", "m") is None

    def test_corrupt_file_is_a_miss_and_is_replaced(self, tmp_path):
        cache = ModelCache(tmp_path)
        data = b"good bytes"
        path = cache.store_bytes(_sha(data), ".enc", "m", data)
        path.write_bytes(b"flipped bytes")
        assert cache.lookup(_sha(data), ".enc", "m") is None
        assert cache.store_bytes(_sha(data), ".enc", "m", data) == path
        assert cache.lookup(_sha(data), ".enc", "m") == path

    def test_damaged_index_timestamps_are_ignored(self, tmp_path):
        cache = ModelCache(tmp_path)
        data = b"good bytes"
        path = cache.store_bytes(_sha(data), ".enc", "m", data)
        (tmp_path / "index.json").write_text(
            '{"m": {"' + path.name + '": 1' + "0" * 400 + "}}", encoding="utf-8"
        )
        assert cache.lookup(_sha(data), ".enc", "m") == path

    def test_deeply_nested_index_is_ignored(self, tmp_path):
        cache = ModelCache(tmp_path)
        data = b"good bytes"
        path = cache.store_bytes(_sha(data), ".enc", "m", data)
        (tmp_path / "index.json").write_text(
            "[" * 100000 + "]" * 100000, encoding="utf-8"
        )
        assert cache.lookup(_sha(data), ".enc", "m") == path

    def test_publish_happens_under_the_index_lock(self, tmp_path, monkeypatch):
        cache = ModelCache(tmp_path)
        data = b"good bytes"
        seen: list = []
        real_replace = os.replace

        def spy(src, dst):
            if str(dst).endswith(".enc"):
                seen.append((tmp_path / "index.json.lock").exists())
            return real_replace(src, dst)

        monkeypatch.setattr(os, "replace", spy)
        cache.store_bytes(_sha(data), ".enc", "m", data)
        assert seen == [True]

    def test_store_publishes_even_when_the_index_is_locked_out(
        self, tmp_path, monkeypatch
    ):
        cache = ModelCache(tmp_path)
        data = b"good bytes"

        def refuse(*a, **k):
            raise TimeoutError("busy")

        monkeypatch.setattr("video_grouper.utils.locking.FileLock.acquire", refuse)
        path = cache.store_bytes(_sha(data), ".enc", "m", data)
        assert path.read_bytes() == data

    def test_prune_spares_a_file_republished_after_its_last_use(self, tmp_path):
        import json as _json

        cache = ModelCache(tmp_path, keep=1)
        old = b"old version"
        old_path = cache.store_bytes(_sha(old), ".enc", "m", old)
        # Its index entry predates the file's write time, as when another
        # process republished it without the lock after the entry was made.
        index = _json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
        index["m"][old_path.name] = 1.0
        (tmp_path / "index.json").write_text(_json.dumps(index), encoding="utf-8")
        cache.store_bytes(_sha(b"new version"), ".enc", "m", b"new version")
        assert old_path.exists()

    def test_hit_survives_an_index_that_cannot_be_written(self, tmp_path, monkeypatch):
        cache = ModelCache(tmp_path)
        data = b"good bytes"
        path = cache.store_bytes(_sha(data), ".enc", "m", data)

        def refuse(*a, **k):
            raise PermissionError("read-only")

        monkeypatch.setattr("video_grouper.utils.locking.FileLock.acquire", refuse)
        assert cache.lookup(_sha(data), ".enc", "m") == path

    def test_wrong_hash_keeps_nothing(self, tmp_path):
        cache = ModelCache(tmp_path)
        with pytest.raises(ModelCacheError):
            cache.store_bytes(_sha(b"expected"), ".enc", "m", b"something else")
        assert not tmp_path.exists() or _files(tmp_path) == []

    def test_stream_wrong_hash_leaves_no_partial_file(self, tmp_path):
        cache = ModelCache(tmp_path)

        def chunks(sink):
            sink(b"part one ")
            sink(b"part two")

        with pytest.raises(ModelCacheError):
            cache.store_stream(_sha(b"other"), ".onnx", "p", chunks)
        assert _files(tmp_path) == []

    def test_stream_failure_mid_download_leaves_nothing(self, tmp_path):
        cache = ModelCache(tmp_path)

        def chunks(sink):
            sink(b"part")
            raise RuntimeError("connection dropped")

        with pytest.raises(RuntimeError):
            cache.store_stream(_sha(b"part"), ".onnx", "p", chunks)
        assert _files(tmp_path) == []

    def test_keeps_last_n_per_group(self, tmp_path):
        cache = ModelCache(tmp_path, keep=2)
        blobs = [b"v1", b"v2", b"v3"]
        for b in blobs:
            cache.store_bytes(_sha(b), ".enc", "m", b)
        assert _files(tmp_path) == sorted(f"{_sha(b)}.enc" for b in blobs[1:])

    def test_recent_use_protects_from_pruning(self, tmp_path, monkeypatch):
        import video_grouper.ball_tracking.model_cache as mc

        # A fake clock ahead of the files' real write times (prune spares a
        # file written after its last recorded use).
        start = int(mc.time.time()) + 1000
        clock = iter(range(start, start + 100))
        monkeypatch.setattr(mc.time, "time", lambda: next(clock))
        cache = ModelCache(tmp_path, keep=2)
        cache.store_bytes(_sha(b"v1"), ".enc", "m", b"v1")
        cache.store_bytes(_sha(b"v2"), ".enc", "m", b"v2")
        assert cache.lookup(_sha(b"v1"), ".enc", "m")  # v1 is now most recent
        cache.store_bytes(_sha(b"v3"), ".enc", "m", b"v3")
        assert _files(tmp_path) == sorted(f"{_sha(b)}.enc" for b in (b"v1", b"v3"))

    def test_groups_are_pruned_independently(self, tmp_path):
        cache = ModelCache(tmp_path, keep=1)
        cache.store_bytes(_sha(b"a1"), ".enc", "a", b"a1")
        cache.store_bytes(_sha(b"b1"), ".enc", "b", b"b1")
        cache.store_bytes(_sha(b"a2"), ".enc", "a", b"a2")
        assert _files(tmp_path) == sorted([f"{_sha(b'a2')}.enc", f"{_sha(b'b1')}.enc"])

    def test_file_shared_by_another_group_survives(self, tmp_path):
        cache = ModelCache(tmp_path, keep=1)
        shared = b"same bytes"
        cache.store_bytes(_sha(shared), ".enc", "a", shared)
        cache.store_bytes(_sha(shared), ".enc", "b", shared)
        cache.store_bytes(_sha(b"newer"), ".enc", "a", b"newer")
        assert (tmp_path / f"{_sha(shared)}.enc").exists()

    def test_bad_suffix_or_sha_refused(self, tmp_path):
        cache = ModelCache(tmp_path)
        with pytest.raises(ValueError):
            cache.path_for("../etc", ".enc")
        with pytest.raises(ValueError):
            cache.path_for(_sha(b"x"), "/../x")


def _client(payload: bytes, status: int = 200, calls: list | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(str(request.url))
        return httpx.Response(status, content=payload)

    return httpx.Client(transport=httpx.MockTransport(handler))


class TestFetchPublicModel:
    URL = "https://example.invalid/releases/download/v1/model.onnx"

    def test_miss_downloads_verifies_and_caches(self, tmp_path):
        data = b"onnx bytes" * 1000
        calls: list = []
        path = fetch_public_model(
            self.URL,
            _sha(data),
            ModelCache(tmp_path),
            http_client=_client(data, calls=calls),
        )
        assert path.read_bytes() == data
        assert calls == [self.URL]

    def test_hit_makes_no_http_call(self, tmp_path):
        data = b"onnx bytes"
        cache = ModelCache(tmp_path)
        cache.store_bytes(_sha(data), ".onnx", "public", data)
        http = MagicMock()
        path = fetch_public_model(self.URL, _sha(data), cache, http_client=http)
        assert path.read_bytes() == data
        http.stream.assert_not_called()
        http.get.assert_not_called()

    def test_corrupt_cache_is_downloaded_again(self, tmp_path):
        data = b"onnx bytes"
        cache = ModelCache(tmp_path)
        cache.store_bytes(_sha(data), ".onnx", "public", data).write_bytes(b"rot")
        calls: list = []
        path = fetch_public_model(
            self.URL, _sha(data), cache, http_client=_client(data, calls=calls)
        )
        assert path.read_bytes() == data
        assert len(calls) == 1

    def test_sha_mismatch_is_hard_failure(self, tmp_path):
        with pytest.raises(ModelCacheError):
            fetch_public_model(
                self.URL,
                _sha(b"pinned"),
                ModelCache(tmp_path),
                http_client=_client(b"tampered"),
            )
        assert _files(tmp_path) == []

    def test_http_error(self, tmp_path):
        with pytest.raises(RuntimeError, match="HTTP 404"):
            fetch_public_model(
                self.URL,
                _sha(b"x"),
                ModelCache(tmp_path),
                http_client=_client(b"", 404),
            )

    def test_unpinned_refused(self, tmp_path):
        with pytest.raises(ValueError):
            fetch_public_model(
                self.URL, "", ModelCache(tmp_path), http_client=MagicMock()
            )


class TestHardening:
    def test_index_entries_cannot_point_outside_the_cache(self, tmp_path):
        import json

        root = tmp_path / "cache"
        root.mkdir()
        victim = tmp_path / "config.ini"
        victim.write_text("keep me")
        (root / "index.json").write_text(
            json.dumps(
                {"m": {"../config.ini": 0, str(victim): 0, "x" * 64 + ".enc": 0}}
            )
        )
        cache = ModelCache(root, keep=1)
        cache.store_bytes(_sha(b"new"), ".enc", "m", b"new")
        assert victim.read_text() == "keep me"
        index = json.loads((root / "index.json").read_text())
        assert list(index["m"]) == [f"{_sha(b'new')}.enc"]

    def test_replace_race_with_identical_file_is_success(self, tmp_path, monkeypatch):
        import video_grouper.ball_tracking.model_cache as mc

        data = b"same content"
        cache = ModelCache(tmp_path)
        final = cache.path_for(_sha(data), ".enc")
        tmp_path.mkdir(exist_ok=True)
        final.write_bytes(data)  # the other process won the race

        def locked(src, dst):
            raise PermissionError("in use")

        monkeypatch.setattr(mc.os, "replace", locked)
        assert cache.store_bytes(_sha(data), ".enc", "m", data) == final
        assert not list(tmp_path.glob(".partial-*"))

    def test_replace_failure_without_valid_file_raises(self, tmp_path, monkeypatch):
        import video_grouper.ball_tracking.model_cache as mc

        monkeypatch.setattr(
            mc.os, "replace", lambda s, d: (_ for _ in ()).throw(PermissionError("x"))
        )
        with pytest.raises(PermissionError):
            ModelCache(tmp_path).store_bytes(_sha(b"d"), ".enc", "m", b"d")
        assert not list(tmp_path.glob(".partial-*"))
