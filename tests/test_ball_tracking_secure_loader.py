"""Tests for video_grouper.ball_tracking.secure_loader."""

from __future__ import annotations

import base64
import hashlib
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from video_grouper.ball_tracking import secure_loader as sl
from video_grouper.ball_tracking.secure_loader import (
    SecureLoader,
    SecureLoaderError,
)
from video_grouper.integrations.entitlements.fake import FakeEntitlements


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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


USER_ID = "00000000-0000-0000-0000-000000000001"
OTHER_USER_ID = "11111111-1111-1111-1111-111111111111"
MODEL_KEY = "ball_detection"
VERSION = "1.0.0"
MASTER_KEY_ID = "mk-test"


def _gen_keypair() -> tuple[Ed25519PrivateKey, str]:
    priv = Ed25519PrivateKey.generate()
    pub_hex = (
        priv.public_key()
        .public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        .hex()
    )
    return priv, pub_hex


def _build_artifact(plaintext: bytes, content_key: bytes) -> bytes:
    nonce = b"\x00" * 12  # deterministic for tests
    header = {
        "model_key": MODEL_KEY,
        "version": VERSION,
        "master_key_id": MASTER_KEY_ID,
        "nonce_b64": base64.b64encode(nonce).decode("ascii"),
        "format_version": 1,
    }
    header_bytes = sl._canonical_json(header)
    aad = sl._build_aad(MODEL_KEY, VERSION, MASTER_KEY_ID)
    ct = AESGCM(content_key).encrypt(nonce, plaintext, aad)
    out = bytearray()
    out += sl.ARTIFACT_MAGIC
    out += bytes([sl.ARTIFACT_FORMAT_VERSION])
    out += len(header_bytes).to_bytes(4, "big")
    out += header_bytes
    out += ct
    return bytes(out)


def _build_license_response(
    priv: Ed25519PrivateKey,
    artifact_bytes: bytes,
    wrapped_key: bytes,
    *,
    user_id: str = USER_ID,
    expires_at: datetime | None = None,
    artifact_url: str = "https://cdn.example/ball_detector-1.0.0.enc",
    tier: str = "free",
    version: str = VERSION,
) -> dict:
    expires = expires_at or datetime.now(UTC) + timedelta(days=30)
    manifest = {
        "artifact_sha256": hashlib.sha256(artifact_bytes).hexdigest(),
        "artifact_url": artifact_url,
        "expires_at": expires.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "issued_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "license_id": "abcd-1234",
        "master_key_id": MASTER_KEY_ID,
        "model_key": MODEL_KEY,
        "model_version": version,
        "tier": tier,
        "user_id": user_id,
    }
    manifest_bytes = sl._canonical_json(manifest)
    sig = priv.sign(manifest_bytes)
    return {
        "license_id": manifest["license_id"],
        "license_token": base64.b64encode(manifest_bytes).decode("ascii"),
        "license_signature": sig.hex(),
        "wrapped_key": wrapped_key.hex(),
        "model_key": MODEL_KEY,
        "version": version,
        "tier": tier,
        "expires_at": manifest["expires_at"],
    }


def _make_ttt_client(license_response: dict, user_id: str = USER_ID):
    """An entitlements port that grants the prepared licence for MODEL_KEY.

    SecureLoader only sees the IEntitlements interface; the TTT implementation
    is tested on its own (tests/integrations/entitlements/).
    """
    return FakeEntitlements(licensee=user_id, licenses={MODEL_KEY: license_response})


def _make_http_client(artifact_bytes: bytes):
    """Mock httpx client that returns the artifact bytes on GET."""
    http = MagicMock()
    response = MagicMock()
    response.status_code = 200
    response.content = artifact_bytes
    http.get.return_value = response
    return http


def _fake_session_factory(monkeypatch, providers=("CPUExecutionProvider",)):
    """Replace onnxruntime.InferenceSession with a stub so we don't need a real model.

    Patches the lazy `_onnxruntime()` accessor; works even when the real
    onnxruntime package fails to load (e.g. missing DirectX runtime).
    """
    fake_session = MagicMock()
    fake_session.get_providers.return_value = [providers[0]]

    fake_session_class = MagicMock(return_value=fake_session)

    fake_module = MagicMock()
    fake_module.InferenceSession = fake_session_class
    fake_module.get_available_providers = lambda: list(providers)

    monkeypatch.setattr(sl, "_onnxruntime", lambda: fake_module)
    return fake_session_class


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


class TestAcquireHappyPath:
    def test_loads_session_for_entitled_user(self, monkeypatch):
        priv, pub_hex = _gen_keypair()
        content_key = b"\x42" * 32
        plaintext = b"FAKE_ONNX_BYTES_FOR_TESTING"
        artifact = _build_artifact(plaintext, content_key)
        license_response = _build_license_response(priv, artifact, content_key)

        fake_session_class = _fake_session_factory(monkeypatch)

        ttt = _make_ttt_client(license_response)
        http = _make_http_client(artifact)
        loader = SecureLoader(ttt, [pub_hex], http_client=http)

        loaded = loader.acquire(MODEL_KEY)

        assert loaded.model_key == MODEL_KEY
        assert loaded.version == VERSION
        assert loaded.tier == "free"
        assert loaded.provider == "CPUExecutionProvider"
        # ONNX session was constructed with decrypted bytes
        fake_session_class.assert_called_once()
        args, kwargs = fake_session_class.call_args
        assert args[0] == plaintext

    def test_directml_build_opens_the_session_on_directml(self, monkeypatch):
        """The Windows build offers DirectML only; the session must ask for it."""
        priv, pub_hex = _gen_keypair()
        content_key = b"\x24" * 32
        artifact = _build_artifact(b"x", content_key)
        license_response = _build_license_response(priv, artifact, content_key)
        fake_session_class = _fake_session_factory(
            monkeypatch, providers=("DmlExecutionProvider", "CPUExecutionProvider")
        )
        loader = SecureLoader(
            _make_ttt_client(license_response),
            [pub_hex],
            http_client=_make_http_client(artifact),
        )

        loaded = loader.acquire(MODEL_KEY)

        assert fake_session_class.call_args.kwargs["providers"] == [
            (
                "DmlExecutionProvider",
                {"performance_preference": "high_performance", "device_filter": "gpu"},
            ),
            "CPUExecutionProvider",
        ]
        assert loaded.provider == "DmlExecutionProvider"

    def test_passes_session_options_to_onnxruntime(self, monkeypatch):
        priv, pub_hex = _gen_keypair()
        content_key = b"$" * 32
        artifact = _build_artifact(b"x", content_key)
        license_response = _build_license_response(priv, artifact, content_key)
        fake_session_class = _fake_session_factory(monkeypatch)
        loader = SecureLoader(
            _make_ttt_client(license_response),
            [pub_hex],
            http_client=_make_http_client(artifact),
        )
        opts = object()

        loader.acquire(MODEL_KEY, session_options=opts)

        assert fake_session_class.call_args.kwargs["sess_options"] is opts

    def test_passes_channel_through_to_ttt(self, monkeypatch):
        priv, pub_hex = _gen_keypair()
        content_key = b"\x33" * 32
        artifact = _build_artifact(b"x", content_key)
        license_response = _build_license_response(priv, artifact, content_key)
        _fake_session_factory(monkeypatch)

        ttt = _make_ttt_client(license_response)
        http = _make_http_client(artifact)
        loader = SecureLoader(ttt, [pub_hex], http_client=http)

        loader.acquire(MODEL_KEY, channel="beta", pipeline_version="2.0.0")

        assert ("license_model", MODEL_KEY, "beta", "2.0.0") in ttt.calls


# ---------------------------------------------------------------------------
# License verification failures
# ---------------------------------------------------------------------------


class TestLicenseVerification:
    def test_rejects_unsigned_license(self, monkeypatch):
        priv, pub_hex = _gen_keypair()
        wrong_priv, _ = _gen_keypair()
        content_key = b"\x42" * 32
        artifact = _build_artifact(b"x", content_key)
        # Sign with the WRONG key
        license_response = _build_license_response(wrong_priv, artifact, content_key)

        ttt = _make_ttt_client(license_response)
        http = _make_http_client(artifact)
        loader = SecureLoader(ttt, [pub_hex], http_client=http)

        with pytest.raises(SecureLoaderError, match="signature"):
            loader.acquire(MODEL_KEY)

    def test_rejects_expired_license(self, monkeypatch):
        priv, pub_hex = _gen_keypair()
        content_key = b"\x42" * 32
        artifact = _build_artifact(b"x", content_key)
        license_response = _build_license_response(
            priv,
            artifact,
            content_key,
            expires_at=datetime.now(UTC) - timedelta(days=1),
        )

        ttt = _make_ttt_client(license_response)
        http = _make_http_client(artifact)
        loader = SecureLoader(ttt, [pub_hex], http_client=http)

        with pytest.raises(SecureLoaderError, match="expired"):
            loader.acquire(MODEL_KEY)

    def test_rejects_license_for_different_user(self, monkeypatch):
        priv, pub_hex = _gen_keypair()
        content_key = b"\x42" * 32
        artifact = _build_artifact(b"x", content_key)
        # License is for OTHER_USER_ID
        license_response = _build_license_response(
            priv, artifact, content_key, user_id=OTHER_USER_ID
        )

        # But the authenticated user is USER_ID
        ttt = _make_ttt_client(license_response, user_id=USER_ID)
        http = _make_http_client(artifact)
        loader = SecureLoader(ttt, [pub_hex], http_client=http)

        with pytest.raises(SecureLoaderError, match="user_id"):
            loader.acquire(MODEL_KEY)

    def test_accepts_any_of_multiple_public_keys(self, monkeypatch):
        # Old key still listed alongside the new one — rotation-friendly.
        old_priv, old_pub = _gen_keypair()
        new_priv, new_pub = _gen_keypair()
        content_key = b"\x42" * 32
        artifact = _build_artifact(b"x", content_key)

        # Server is now signing with the NEW key; client lists both.
        license_response = _build_license_response(new_priv, artifact, content_key)
        _fake_session_factory(monkeypatch)

        ttt = _make_ttt_client(license_response)
        http = _make_http_client(artifact)
        loader = SecureLoader(ttt, [old_pub, new_pub], http_client=http)

        loader.acquire(MODEL_KEY)  # no exception

        # And vice versa — server still on old key
        license_response_old = _build_license_response(old_priv, artifact, content_key)
        ttt2 = _make_ttt_client(license_response_old)
        http2 = _make_http_client(artifact)
        loader2 = SecureLoader(ttt2, [old_pub, new_pub], http_client=http2)
        loader2.acquire(MODEL_KEY)


# ---------------------------------------------------------------------------
# Artifact tampering
# ---------------------------------------------------------------------------


class TestArtifactTampering:
    def test_rejects_artifact_with_tampered_version_in_header(self, monkeypatch):
        priv, pub_hex = _gen_keypair()
        content_key = b"\x42" * 32
        artifact = _build_artifact(b"x", content_key)
        license_response = _build_license_response(priv, artifact, content_key)

        # Flip "1.0.0" to "9.9.9" in the artifact header (same length)
        tampered = artifact.replace(b'"version":"1.0.0"', b'"version":"9.9.9"', 1)
        # Need to update the SHA in the manifest to point at the tampered bytes
        # so we exercise the AAD check, not the SHA check first.
        license_response["wrapped_key"]  # noqa
        license_for_tampered = _build_license_response(priv, tampered, content_key)
        # But the manifest now claims version=9.9.9 which won't match the artifact
        # header anyway, so the loader catches one or the other.

        ttt = _make_ttt_client(license_for_tampered)
        http = _make_http_client(tampered)
        loader = SecureLoader(ttt, [pub_hex], http_client=http)

        with pytest.raises(SecureLoaderError):
            loader.acquire(MODEL_KEY)

    def test_rejects_when_artifact_sha_does_not_match_manifest(self, monkeypatch):
        priv, pub_hex = _gen_keypair()
        content_key = b"\x42" * 32
        artifact = _build_artifact(b"x", content_key)
        license_response = _build_license_response(priv, artifact, content_key)

        # Hand the loader DIFFERENT bytes than what the manifest's SHA claims
        different_artifact = _build_artifact(b"y" * 100, content_key)

        ttt = _make_ttt_client(license_response)
        http = _make_http_client(different_artifact)
        loader = SecureLoader(ttt, [pub_hex], http_client=http)

        with pytest.raises(SecureLoaderError, match="SHA-256"):
            loader.acquire(MODEL_KEY)

    def test_rejects_artifact_with_bad_magic(self, monkeypatch):
        priv, pub_hex = _gen_keypair()
        content_key = b"\x42" * 32
        artifact = _build_artifact(b"x", content_key)

        bad_artifact = b"WRNG" + artifact[4:]
        # SHA in manifest will mismatch — but also the magic check fires; either
        # error is acceptable. We assert the loader rejects.
        license_for_bad = _build_license_response(priv, bad_artifact, content_key)

        ttt = _make_ttt_client(license_for_bad)
        http = _make_http_client(bad_artifact)
        loader = SecureLoader(ttt, [pub_hex], http_client=http)

        with pytest.raises(SecureLoaderError, match="magic"):
            loader.acquire(MODEL_KEY)

    def test_rejects_artifact_with_wrong_wrapped_key(self, monkeypatch):
        priv, pub_hex = _gen_keypair()
        content_key = b"\x42" * 32
        artifact = _build_artifact(b"x", content_key)
        # Build the license but rewrite the wrapped_key to be wrong
        wrong_key = b"\x77" * 32
        license_response = _build_license_response(priv, artifact, wrong_key)

        ttt = _make_ttt_client(license_response)
        http = _make_http_client(artifact)
        loader = SecureLoader(ttt, [pub_hex], http_client=http)

        with pytest.raises(SecureLoaderError, match="tag"):
            loader.acquire(MODEL_KEY)


# ---------------------------------------------------------------------------
# Auth + transport
# ---------------------------------------------------------------------------


class TestAuthAndTransport:
    def test_unauthenticated_client_raises(self, monkeypatch):
        ttt = FakeEntitlements(licensee=None)
        loader = SecureLoader(ttt, ["abcd"], http_client=MagicMock())

        with pytest.raises(SecureLoaderError, match="signed in"):
            loader.acquire(MODEL_KEY)

    def test_ttt_error_propagates_as_loader_error(self, monkeypatch):
        ttt = FakeEntitlements(licensee=USER_ID)  # holds no licence for MODEL_KEY

        loader = SecureLoader(ttt, ["abcd"], http_client=MagicMock())

        with pytest.raises(SecureLoaderError, match="Could not acquire license"):
            loader.acquire(MODEL_KEY)

    def test_artifact_download_failure_raises(self, monkeypatch):
        priv, pub_hex = _gen_keypair()
        content_key = b"\x42" * 32
        artifact = _build_artifact(b"x", content_key)
        license_response = _build_license_response(priv, artifact, content_key)

        http = MagicMock()
        bad_resp = MagicMock()
        bad_resp.status_code = 500
        http.get.return_value = bad_resp

        ttt = _make_ttt_client(license_response)
        loader = SecureLoader(ttt, [pub_hex], http_client=http)

        with pytest.raises(SecureLoaderError, match="HTTP 500"):
            loader.acquire(MODEL_KEY)


# ---------------------------------------------------------------------------
# Provider selection
# ---------------------------------------------------------------------------


def _patch_providers(monkeypatch, providers: list[str]) -> None:
    fake_module = MagicMock()
    fake_module.get_available_providers = lambda: providers
    monkeypatch.setattr(sl, "_onnxruntime", lambda: fake_module)


class TestProviderSelection:
    def test_prefers_cuda_when_available(self, monkeypatch):
        _patch_providers(
            monkeypatch,
            ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"],
        )
        assert sl._select_providers()[0] == "CUDAExecutionProvider"

    def test_falls_back_to_directml_when_no_cuda(self, monkeypatch):
        _patch_providers(monkeypatch, ["DmlExecutionProvider", "CPUExecutionProvider"])
        assert sl._select_providers()[0][0] == "DmlExecutionProvider"

    def test_falls_back_to_cpu_when_nothing_else(self, monkeypatch):
        _patch_providers(monkeypatch, ["CPUExecutionProvider"])
        assert sl._select_providers() == ["CPUExecutionProvider"]

    def test_returns_cpu_when_provider_list_is_empty(self, monkeypatch):
        _patch_providers(monkeypatch, [])
        assert sl._select_providers() == ["CPUExecutionProvider"]


# ---------------------------------------------------------------------------
# Tier observability
# ---------------------------------------------------------------------------


class TestTier:
    def test_premium_tier_surfaced_in_loaded_model(self, monkeypatch):
        priv, pub_hex = _gen_keypair()
        content_key = b"\x42" * 32
        artifact = _build_artifact(b"x", content_key)
        license_response = _build_license_response(
            priv, artifact, content_key, tier="premium"
        )
        _fake_session_factory(monkeypatch)

        ttt = _make_ttt_client(license_response)
        http = _make_http_client(artifact)
        loader = SecureLoader(ttt, [pub_hex], http_client=http)

        loaded = loader.acquire(MODEL_KEY)
        assert loaded.tier == "premium"

    def test_free_tier_surfaced_when_lapsed_subscriber_downshifts(self, monkeypatch):
        # Same loader; server returns a free-tier license this time.
        priv, pub_hex = _gen_keypair()
        content_key = b"\x42" * 32
        artifact = _build_artifact(b"x", content_key)
        license_response = _build_license_response(
            priv, artifact, content_key, tier="free"
        )
        _fake_session_factory(monkeypatch)

        ttt = _make_ttt_client(license_response)
        http = _make_http_client(artifact)
        loader = SecureLoader(ttt, [pub_hex], http_client=http)

        loaded = loader.acquire(MODEL_KEY)
        # Caller (tray UI etc.) can compare against the user's last-known tier
        # to decide whether to surface a "now using free" notification.
        assert loaded.tier == "free"


@pytest.mark.parametrize("transport_error", [False, True])
def test_artifact_download_failure_omits_query_from_traceback(transport_error):
    import traceback

    import httpx

    from video_grouper.ball_tracking.secure_loader import _download_artifact

    def respond(request):
        if transport_error:
            raise httpx.ConnectError(str(request.url), request=request)
        return httpx.Response(403)

    url = "https://example.invalid/model?token=test-query"
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(SecureLoaderError) as exc:
            _download_artifact(url, client)
    assert "test-query" not in "".join(traceback.format_exception(exc.value))


# ---------------------------------------------------------------------------
# Ciphertext cache keyed by the manifest's artifact_sha256
# ---------------------------------------------------------------------------


def _cache_setup(monkeypatch, tmp_path, *, with_sha=True, tier="free"):
    from video_grouper.ball_tracking.model_cache import ModelCache

    priv, pub_hex = _gen_keypair()
    content_key = b"\x42" * 32
    plaintext = b"FAKE_ONNX_PLAINTEXT"
    artifact = _build_artifact(plaintext, content_key)
    license_response = _build_license_response(priv, artifact, content_key, tier=tier)
    if not with_sha:
        import json

        manifest = json.loads(base64.b64decode(license_response["license_token"]))
        del manifest["artifact_sha256"]
        manifest_bytes = sl._canonical_json(manifest)
        license_response["license_token"] = base64.b64encode(manifest_bytes).decode()
        license_response["license_signature"] = priv.sign(manifest_bytes).hex()
    session_cls = _fake_session_factory(monkeypatch)
    cache = ModelCache(tmp_path / "cache")
    http = _make_http_client(artifact)
    loader = SecureLoader(
        _make_ttt_client(license_response), [pub_hex], http_client=http, cache=cache
    )
    return loader, http, cache, artifact, plaintext, session_cls


class TestArtifactCache:
    def test_miss_downloads_and_caches_ciphertext_only(self, monkeypatch, tmp_path):
        loader, http, cache, artifact, plaintext, _ = _cache_setup(
            monkeypatch, tmp_path
        )
        loader.acquire(MODEL_KEY)
        assert http.get.call_count == 1
        cached = list((tmp_path / "cache").glob("*.enc"))
        assert [p.name for p in cached] == [
            f"{hashlib.sha256(artifact).hexdigest()}.enc"
        ]
        assert cached[0].read_bytes() == artifact
        # Nothing plaintext anywhere in the cache directory.
        for p in (tmp_path / "cache").iterdir():
            assert plaintext not in p.read_bytes()

    def test_hit_makes_no_http_call(self, monkeypatch, tmp_path):
        loader, http, cache, artifact, plaintext, session_cls = _cache_setup(
            monkeypatch, tmp_path
        )
        loader.acquire(MODEL_KEY)
        http.get.reset_mock()
        session_cls.reset_mock()

        loaded = loader.acquire(MODEL_KEY)

        http.get.assert_not_called()
        assert session_cls.call_args.args[0] == plaintext
        assert loaded.version == VERSION

    def test_corrupt_cache_is_downloaded_again(self, monkeypatch, tmp_path):
        loader, http, cache, artifact, _, _ = _cache_setup(monkeypatch, tmp_path)
        loader.acquire(MODEL_KEY)
        (cached,) = (tmp_path / "cache").glob("*.enc")
        cached.write_bytes(b"bit rot")
        http.get.reset_mock()

        loader.acquire(MODEL_KEY)

        assert http.get.call_count == 1
        assert cached.read_bytes() == artifact

    def test_sha_mismatch_is_hard_failure_and_nothing_cached(
        self, monkeypatch, tmp_path
    ):
        loader, http, cache, artifact, _, _ = _cache_setup(monkeypatch, tmp_path)
        http.get.return_value.content = artifact[:-1] + b"\x00"

        with pytest.raises(SecureLoaderError, match="SHA-256"):
            loader.acquire(MODEL_KEY)
        assert not list((tmp_path / "cache").glob("*.enc"))

    def test_missing_sha_means_no_cache(self, monkeypatch, tmp_path):
        loader, http, cache, _, plaintext, session_cls = _cache_setup(
            monkeypatch, tmp_path, with_sha=False
        )
        loader.acquire(MODEL_KEY)
        loader.acquire(MODEL_KEY)
        assert http.get.call_count == 2
        assert not (tmp_path / "cache").exists() or not list(
            (tmp_path / "cache").glob("*.enc")
        )
        assert session_cls.call_args.args[0] == plaintext

    def test_expired_presigned_url_says_reacquire(self, monkeypatch, tmp_path):
        loader, http, *_ = _cache_setup(monkeypatch, tmp_path)
        http.get.return_value.status_code = 403
        with pytest.raises(SecureLoaderError, match="re-acquire"):
            loader.acquire(MODEL_KEY)


@pytest.mark.parametrize("status", [403, 404, 410])
def test_licence_refusals_name_the_reason(status):
    from video_grouper.api_integrations.ttt_api import TTTApiError

    ent = FakeEntitlements(licensee=USER_ID)
    ent.license_model = MagicMock(
        side_effect=TTTApiError("refused", status_code=status)
    )
    with pytest.raises(SecureLoaderError, match="Could not acquire license"):
        SecureLoader(ent, ["abcd"], http_client=MagicMock()).acquire(MODEL_KEY)


def test_artifact_that_fails_to_decrypt_is_not_cached(monkeypatch, tmp_path):
    """A download whose hash matches the manifest but doesn't decrypt (e.g. a
    mis-published file) must not land in the cache."""
    from video_grouper.ball_tracking.model_cache import ModelCache

    priv, pub_hex = _gen_keypair()
    good_key = b"\x42" * 32
    artifact = _build_artifact(b"PLAINTEXT", good_key)
    # Licence hands out the wrong content key -> GCM tag check fails.
    license_response = _build_license_response(priv, artifact, b"\x43" * 32)
    _fake_session_factory(monkeypatch)
    cache = ModelCache(tmp_path / "cache")
    loader = SecureLoader(
        _make_ttt_client(license_response),
        [pub_hex],
        http_client=_make_http_client(artifact),
        cache=cache,
    )
    with pytest.raises(SecureLoaderError):
        loader.acquire(MODEL_KEY)
    assert not list((tmp_path / "cache").glob("*.enc"))
