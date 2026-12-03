"""Acquire, decrypt, and load a ball-detection ONNX session from TTT."""

from __future__ import annotations

import base64
import hashlib
import importlib
import json
import logging
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx
from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

logger = logging.getLogger(__name__)

ARTIFACT_MAGIC = b"TTBM"
ARTIFACT_FORMAT_VERSION = 1


def _onnxruntime():
    """Lazy import of onnxruntime so the module is importable even if the
    runtime fails to load (e.g. missing DirectX runtime in CI / unit tests)."""
    return importlib.import_module("onnxruntime")


# Native (Cython-compiled) implementations are loaded when available.
# Production builds compile _secure_loader_native.pyx to .pyd/.so/.dylib;
# dev/test workflows fall back to the pure-Python definitions below.
try:
    from video_grouper.ball_tracking import _secure_loader_native as _native

    _NATIVE_AVAILABLE = True
    logger.debug("secure_loader: using native module")
except ImportError:
    _native = None
    _NATIVE_AVAILABLE = False
    logger.debug("secure_loader: native module not built; using pure-Python fallback")


class SecureLoaderError(Exception):
    """Raised when a model cannot be loaded for any reason."""


class NoEntitledModelError(SecureLoaderError):
    """The account has no licensed model to offer here: the request was refused
    (not entitled), no compatible version exists, the version was withdrawn, or
    the licence offered a tier the caller did not ask for.

    Distinct from every other failure (network, signature, download, decrypt) so
    a caller can fall back to another model source on this one only.
    """


@dataclass
class LoadedModel:
    session: Any
    model_key: str
    version: str
    tier: str
    provider: str


def _translate_native_error(exc: Exception) -> SecureLoaderError:
    """Re-raise native module's NativeSecureLoaderError as SecureLoaderError."""
    return SecureLoaderError(str(exc))


def _canonical_json(obj: dict) -> bytes:
    if _NATIVE_AVAILABLE:
        return _native.canonical_json(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _parse_expires_at(value: str) -> datetime:
    if _NATIVE_AVAILABLE:
        return _native.parse_expires_at(value)
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


def _verify_signature(
    message: bytes, signature_hex: str, public_keys: list[str]
) -> bool:
    if _NATIVE_AVAILABLE:
        return _native.verify_signature(message, signature_hex, public_keys)
    try:
        sig = bytes.fromhex(signature_hex.strip())
    except ValueError:
        return False
    for key_hex in public_keys:
        try:
            pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(key_hex))
            pub.verify(sig, message)
            return True
        except (InvalidSignature, ValueError):
            continue
    return False


def _verify_license(
    license_response: dict,
    public_keys: list[str],
    expected_user_id: str,
    now: datetime | None = None,
) -> dict:
    """Validate the license response shape and signature; return the parsed manifest."""
    if _NATIVE_AVAILABLE:
        try:
            return _native.verify_license(
                license_response, public_keys, expected_user_id, now
            )
        except _native.NativeSecureLoaderError as exc:
            raise _translate_native_error(exc) from exc

    check_time = now or datetime.now(UTC)
    try:
        token_b64 = license_response["license_token"]
        signature_hex = license_response["license_signature"]
    except KeyError as exc:
        raise SecureLoaderError(f"License response missing field: {exc}") from None

    try:
        manifest_bytes = base64.b64decode(token_b64)
    except Exception as exc:
        raise SecureLoaderError(f"License token is not valid base64: {exc}") from None

    if not _verify_signature(manifest_bytes, signature_hex, public_keys):
        raise SecureLoaderError(
            "License signature did not validate against any known key"
        )

    try:
        manifest = json.loads(manifest_bytes)
    except json.JSONDecodeError as exc:
        raise SecureLoaderError(f"License manifest is not valid JSON: {exc}") from None

    if str(manifest.get("user_id")) != str(expected_user_id):
        raise SecureLoaderError("License user_id does not match the authenticated user")

    expires_at_raw = manifest.get("expires_at")
    if not expires_at_raw:
        raise SecureLoaderError("License manifest missing expires_at")
    if _parse_expires_at(expires_at_raw) <= check_time:
        raise SecureLoaderError("License has expired")

    return manifest


def _parse_artifact(artifact_bytes: bytes) -> tuple[dict, bytes]:
    if _NATIVE_AVAILABLE:
        try:
            return _native.parse_artifact(artifact_bytes)
        except _native.NativeSecureLoaderError as exc:
            raise _translate_native_error(exc) from exc
    if len(artifact_bytes) < 9:
        raise SecureLoaderError("Artifact too short")
    if artifact_bytes[:4] != ARTIFACT_MAGIC:
        raise SecureLoaderError("Artifact magic mismatch")
    format_version = artifact_bytes[4]
    if format_version != ARTIFACT_FORMAT_VERSION:
        raise SecureLoaderError(f"Unsupported artifact format version {format_version}")
    header_len = int.from_bytes(artifact_bytes[5:9], "big")
    header_bytes = artifact_bytes[9 : 9 + header_len]
    try:
        header = json.loads(header_bytes)
    except json.JSONDecodeError as exc:
        raise SecureLoaderError(f"Artifact header is not valid JSON: {exc}") from None
    ciphertext = artifact_bytes[9 + header_len :]
    return header, ciphertext


def _build_aad(model_key: str, version: str, master_key_id: str) -> bytes:
    if _NATIVE_AVAILABLE:
        return _native.build_aad(model_key, version, master_key_id)
    return _canonical_json(
        {
            "master_key_id": master_key_id,
            "model_key": model_key,
            "version": version,
        }
    )


def _decrypt_artifact(
    artifact_bytes: bytes,
    wrapped_key_hex: str,
    expected_model_key: str,
    expected_version: str,
) -> bytes:
    """Validate the artifact header against the license, then AES-GCM decrypt."""
    if _NATIVE_AVAILABLE:
        try:
            return _native.decrypt_artifact(
                artifact_bytes, wrapped_key_hex, expected_model_key, expected_version
            )
        except _native.NativeSecureLoaderError as exc:
            raise _translate_native_error(exc) from exc

    header, ciphertext = _parse_artifact(artifact_bytes)

    if header.get("model_key") != expected_model_key:
        raise SecureLoaderError("Artifact model_key does not match license")
    if header.get("version") != expected_version:
        raise SecureLoaderError("Artifact version does not match license")

    try:
        wrapped_key = bytes.fromhex(wrapped_key_hex)
    except ValueError as exc:
        raise SecureLoaderError(f"wrapped_key is not hex-encoded: {exc}") from None

    try:
        nonce = base64.b64decode(header["nonce_b64"])
    except (KeyError, Exception) as exc:
        raise SecureLoaderError(
            f"Artifact header missing/invalid nonce: {exc}"
        ) from None

    aad = _build_aad(header["model_key"], header["version"], header["master_key_id"])
    try:
        return AESGCM(wrapped_key).decrypt(nonce, ciphertext, aad)
    except InvalidTag as exc:
        raise SecureLoaderError("Artifact decryption failed (tag mismatch)") from exc


def _select_providers() -> list[str]:
    """Return the preferred-first list of available ONNX Runtime providers."""
    available = _onnxruntime().get_available_providers()
    preferred = (
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    )
    chosen = [p for p in preferred if p in available]
    if not chosen:
        chosen = ["CPUExecutionProvider"]
    return chosen


def _download_artifact(url: str, http_client: httpx.Client | None = None) -> bytes:
    """Fetch the encrypted artifact bytes from `url`."""
    client = http_client or httpx.Client(timeout=60.0, follow_redirects=True)
    try:
        try:
            resp = client.get(url, follow_redirects=True)
        except httpx.RequestError as exc:
            # Transport errors can include the signed URL in their message.
            raise SecureLoaderError(
                f"Artifact download failed ({type(exc).__name__})"
            ) from None
        if resp.status_code in (401, 403):
            # A presigned link that outlived its few minutes answers 403.
            raise SecureLoaderError(
                f"Artifact download was refused (HTTP {resp.status_code}); the "
                "download link may have expired. Run again to re-acquire the "
                "licence and a fresh link."
            )
        if resp.status_code >= 400:
            raise SecureLoaderError(
                f"Artifact download failed (HTTP {resp.status_code})"
            )
        return resp.content
    finally:
        if http_client is None:
            client.close()


class SecureLoader:
    """Acquire a licence through the entitlements port, download the encrypted
    artifact, decrypt it, and produce an `onnxruntime.InferenceSession`.

    The licence is verified here against soccer-cam's own trust anchors
    (``public_keys``) and bound to ``entitlements.licensee()`` -- the provider
    is never trusted to say a licence is valid.
    """

    def __init__(
        self,
        entitlements,
        public_keys: list[str],
        http_client: httpx.Client | None = None,
        state_storage_path: str | None = None,
        cache: Any = None,
    ):
        self._entitlements = entitlements
        self._public_keys = list(public_keys)
        self._http = http_client
        # Optional ModelCache for the encrypted artifact (ciphertext only).
        self._cache = cache
        # When set, every successful acquire is recorded for the tray UI.
        self._state_storage_path = state_storage_path

    def _fetch_artifact(self, manifest: dict) -> tuple[bytes, bool]:
        """The encrypted artifact's bytes, and whether they came from the cache.

        With a manifest ``artifact_sha256`` and a cache, a cached copy that
        still hashes right is used without any network call. A download is
        verified against the sha256 here but cached only by :meth:`_cache_artifact`,
        after it has decrypted: only authenticated ciphertext is ever cached.
        """
        from video_grouper.ball_tracking.model_cache import (
            normalize_sha256,
        )

        raw_sha = manifest.get("artifact_sha256")
        sha = normalize_sha256(raw_sha)
        if raw_sha and sha is None:
            raise SecureLoaderError("License manifest has a malformed artifact_sha256")
        group = str(manifest.get("model_key") or "licensed")

        if sha and self._cache is not None:
            hit = self._cache.lookup(sha, ".enc", group)
            if hit is not None:
                try:
                    data = hit.read_bytes()
                except OSError:
                    data = None
                # Re-hash what was actually read: the file may change after lookup.
                if data is not None and hashlib.sha256(data).hexdigest() == sha:
                    logger.info("Using cached model artifact %s", hit.name)
                    return data, True

        artifact_url = manifest.get("artifact_url")
        if not artifact_url:
            raise SecureLoaderError("License manifest missing artifact_url")
        artifact_bytes = _download_artifact(artifact_url, self._http)

        if sha and hashlib.sha256(artifact_bytes).hexdigest() != sha:
            raise SecureLoaderError("Artifact SHA-256 does not match license manifest")
        return artifact_bytes, False

    def _cache_artifact(self, manifest: dict, artifact_bytes: bytes) -> None:
        """Cache a downloaded artifact that has just decrypted successfully."""
        from video_grouper.ball_tracking.model_cache import (
            ModelCacheError,
            normalize_sha256,
        )

        sha = normalize_sha256(manifest.get("artifact_sha256"))
        if self._cache is None or sha is None:
            return
        group = str(manifest.get("model_key") or "licensed")
        try:
            self._cache.store_bytes(sha, ".enc", group, artifact_bytes)
        except (OSError, ModelCacheError) as exc:
            # A cache that can't be written costs a re-download next time,
            # nothing more; the bytes in hand are verified.
            logger.warning("Could not cache the model artifact: %s", exc)

    def acquire(
        self,
        model_key: str,
        channel: str | None = None,
        pipeline_version: str | None = None,
        allowed_tiers: Collection[str] | None = None,
    ) -> LoadedModel:
        """Licence, fetch, verify, decrypt and load ``model_key``.

        ``allowed_tiers`` (e.g. ``{"premium"}``) stops before any download when
        the licence offers another tier, raising :class:`NoEntitledModelError`.
        """
        if not self._entitlements.available:
            raise SecureLoaderError(
                "No entitlements provider is signed in (sign in to Team Tech "
                "Tools from the dashboard)"
            )

        try:
            license_response = self._entitlements.license_model(
                model_key, channel=channel, pipeline_version=pipeline_version
            )
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            error_type = SecureLoaderError
            if status in (403, 404, 410):
                error_type = NoEntitledModelError
            if status == 403:
                reason = "provider denied the license request"
                body = (
                    (getattr(exc, "response_body", None) or "")
                    .lower()
                    .replace("_", " ")
                )
                if "not entitled" in body:
                    reason = "account is not entitled to this model"
            elif status == 404:
                reason = "no compatible version was found"
            elif status == 410:
                reason = "the offered version has been withdrawn"
            else:
                reason = str(exc)
            raise error_type(
                f"Could not acquire license for {model_key}: {reason}. "
                "A local model can be supplied with model_path."
            ) from exc

        user_id = self._entitlements.licensee()
        if not user_id:
            raise SecureLoaderError("Entitlements provider returned no licensee")

        manifest = _verify_license(license_response, self._public_keys, user_id)

        if allowed_tiers is not None and manifest.get("tier") not in allowed_tiers:
            raise NoEntitledModelError(
                f"The licence for {model_key} is tier {manifest.get('tier')!r}, "
                f"not one of {sorted(allowed_tiers)}"
            )

        artifact_bytes, from_cache = self._fetch_artifact(manifest)

        plaintext = _decrypt_artifact(
            artifact_bytes,
            license_response["wrapped_key"],
            manifest["model_key"],
            manifest["model_version"],
        )
        if not from_cache:
            self._cache_artifact(manifest, artifact_bytes)

        providers = _select_providers()
        try:
            session = _onnxruntime().InferenceSession(plaintext, providers=providers)
        except Exception as exc:
            raise SecureLoaderError(f"ONNX Runtime rejected the model: {exc}") from exc

        loaded = LoadedModel(
            session=session,
            model_key=manifest["model_key"],
            version=manifest["model_version"],
            tier=manifest.get("tier", "unknown"),
            provider=session.get_providers()[0]
            if session.get_providers()
            else "unknown",
        )

        # Record state for the tray UI (best-effort; failure must not break inference).
        if self._state_storage_path:
            try:
                from video_grouper.ball_tracking import license_state

                license_state.record(
                    self._state_storage_path,
                    model_key=loaded.model_key,
                    version=loaded.version,
                    tier=loaded.tier,
                    expires_at=manifest.get("expires_at", ""),
                )
            except Exception:
                logger.exception("Failed to record license state")

        return loaded
