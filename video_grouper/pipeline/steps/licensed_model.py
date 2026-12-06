"""Shared helper for steps that run a TTT-licensed model.

Any step whose config carries a ``model_key`` acquires its model the same
way: run the :class:`SecureLoader` against the step context's entitlements
port and use the decrypted in-memory session. The encrypted artifact is cached
on disk by its sha256 (``<storage_path>/model_cache``), so a model version is
not downloaded again while it stays cached; it is still decrypted in memory on every run, and a licence is
still requested every run. This module holds that one path
so each step doesn't re-implement it (``detect`` and ``field_detect`` today).

A model file may also carry a small companion payload in its ONNX metadata
(today: the ball selector's weights, under :data:`SELECTOR_META_KEY`), so one
model version ships everything the steps that use it need. Payloads read from a
licensed model stay in memory (:attr:`StepContext.model_payloads`); they are
never written to disk.

Import is cheap -- the loader is imported lazily inside the function.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import logging
from typing import Any

from video_grouper.pipeline.base import StepContext

logger = logging.getLogger(__name__)

# ONNX metadata key holding a base64 selector_net_npz/1 file.
SELECTOR_META_KEY = "selector_npz_b64"


def app_pipeline_version() -> str:
    """This install's version, sent with licence requests so the server only
    hands out model versions this install can run (``min_pipeline_version``)."""
    from video_grouper.version import VERSION

    return VERSION


def acquire_licensed_model(
    step_name: str,
    model_key: str,
    channel: str | None,
    pipeline_version: str | None,
    ctx: StepContext,
    session_options: Any = None,
    use_gpu: bool = True,
) -> Any:
    """Acquire a licence + decrypted ONNX session through the entitlements port.

    Returns the loader's ``LoadedModel`` (``session``, ``model_key``,
    ``version``, ``tier``, ``provider``). ``pipeline_version`` defaults to this
    install's version. ``step_name`` only scopes the log/error messages.
    ``use_gpu=False`` (the step's ``device = cpu``) keeps the session on the CPU.
    """
    from video_grouper.ball_tracking.model_cache import ModelCache, cache_dir
    from video_grouper.ball_tracking.secure_loader import SecureLoader

    entitlements = ctx.entitlements
    if entitlements is None or not entitlements.available:
        raise RuntimeError(
            f"{step_name}: model_key {model_key!r} is a licensed model, but no "
            "entitlements provider is signed in. Sign in to Team Tech Tools "
            "from the dashboard, or use model_path for a community / "
            "bring-your-own model."
        )

    loader = SecureLoader(
        entitlements,
        ctx.signing_public_keys,
        state_storage_path=str(ctx.storage_path),
        cache=ModelCache(cache_dir(ctx.storage_path)),
    )
    loaded = loader.acquire(
        model_key,
        channel=channel,
        pipeline_version=pipeline_version or app_pipeline_version(),
        **({"session_options": session_options} if session_options else {}),
        **({} if use_gpu else {"use_gpu": False}),
    )
    logger.info(
        "%s: licensed %s v%s (%s, provider=%s)",
        step_name,
        loaded.model_key,
        loaded.version,
        loaded.tier,
        loaded.provider,
    )
    return loaded


def build_secure_loader_session(
    step_name: str,
    model_key: str,
    channel: str | None,
    pipeline_version: str | None,
    ctx: StepContext,
    use_gpu: bool = True,
    session_options: Any = None,
) -> Any:
    """:func:`acquire_licensed_model`, returning just the ``InferenceSession``."""
    return acquire_licensed_model(
        step_name,
        model_key,
        channel,
        pipeline_version,
        ctx,
        session_options=session_options,
        use_gpu=use_gpu,
    ).session


def embedded_selector(session: Any) -> bytes | None:
    """The selector file embedded in a model's metadata, or ``None``.

    A malformed payload is an error, not ``None``: a model that claims to carry
    a selector and doesn't must not silently run without one.
    """
    try:
        meta = session.get_modelmeta().custom_metadata_map or {}
    except AttributeError:  # not an onnxruntime session (tests, stand-ins)
        return None
    raw = meta.get(SELECTOR_META_KEY)
    if not raw:
        return None
    try:
        return base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as e:
        raise RuntimeError(
            f"the model's embedded selector ({SELECTOR_META_KEY}) is not valid "
            f"base64: {e}"
        ) from e


def payload_key(model_key: str, version: str) -> str:
    """Key for :attr:`StepContext.model_payloads` (one entry per model version)."""
    return f"{model_key}@{version}"


def selector_digest(data: bytes) -> str:
    """Identify the exact embedded selector used with a candidates artifact."""
    return hashlib.sha256(data).hexdigest()
