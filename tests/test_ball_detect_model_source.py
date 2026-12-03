"""ball_detect picks its model: model_path > licensed (premium) > public model."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from video_grouper.ball_tracking.secure_loader import (
    NoEntitledModelError,
    SecureLoaderError,
)
from video_grouper.integrations.entitlements.fake import FakeEntitlements
from video_grouper.pipeline.base import StepContext
from video_grouper.pipeline.steps import ball_detect

SHA = "ab" * 32


@pytest.fixture
def calls(monkeypatch, tmp_path):
    rec: dict = {"licensed": [], "public": [], "opened": []}
    public_file = tmp_path / "model_cache" / f"{SHA}.onnx"

    def fake_acquire(step, model_key, channel, pipeline_version, ctx, tiers=None):
        rec["licensed"].append((model_key, tiers))
        outcome = rec.get("licence_outcome")
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(session="licensed-session", version="1.0.0")

    def fake_fetch(url, sha, cache, group="public", http_client=None):
        rec["public"].append((url, sha, Path(cache.root)))
        return public_file

    def fake_create(path, use_gpu):
        rec["opened"].append(Path(path))
        return "plain-session"

    monkeypatch.setattr(ball_detect, "acquire_licensed_model", fake_acquire)
    monkeypatch.setattr(
        "video_grouper.ball_tracking.model_cache.fetch_public_model", fake_fetch
    )
    monkeypatch.setattr(ball_detect, "create_session", fake_create)
    rec["public_file"] = public_file
    return rec


def _ctx(tmp_path, signed_in: bool):
    return StepContext(
        group_dir=tmp_path,
        team_name=None,
        storage_path=tmp_path,
        entitlements=FakeEntitlements(licensee="u1" if signed_in else None),
    )


async def _open(tmp_path, signed_in=True, **cfg):
    step = ball_detect.BallDetectStep(ball_detect.BallDetectStepConfig(**cfg))
    return await step._open_model(_ctx(tmp_path, signed_in))


@pytest.mark.asyncio
async def test_model_path_wins(tmp_path, calls):
    session, info = await _open(tmp_path, model_path=str(tmp_path / "own.onnx"))
    assert session == "plain-session"
    assert info["source"] == "path"
    assert calls["licensed"] == [] and calls["public"] == []


@pytest.mark.asyncio
async def test_explicit_model_key_is_licensed_any_tier(tmp_path, calls):
    session, info = await _open(tmp_path, model_key="ball_detection")
    assert session == "licensed-session"
    assert calls["licensed"] == [("ball_detection", None)]
    assert info["source"] == "licensed"


@pytest.mark.asyncio
async def test_signed_in_premium_account_gets_the_licensed_model(tmp_path, calls):
    session, info = await _open(tmp_path)
    assert session == "licensed-session"
    assert calls["licensed"] == [(ball_detect.DEFAULT_MODEL_KEY, {"premium"})]
    assert calls["public"] == []
    assert info == {
        "source": "licensed",
        "has_selector": False,
        "key": ball_detect.DEFAULT_MODEL_KEY,
        "version": "1.0.0",
        "channel": None,
        "pipeline_version": None,
    }


@pytest.mark.asyncio
async def test_no_premium_model_falls_back_to_public(tmp_path, calls):
    calls["licence_outcome"] = NoEntitledModelError("tier 'free'")
    session, info = await _open(tmp_path)
    assert session == "plain-session"
    assert calls["public"] == [
        (
            ball_detect.PUBLIC_MODEL_URL,
            ball_detect.PUBLIC_MODEL_SHA256,
            tmp_path / "model_cache",
        )
    ]
    assert info["source"] == "path"
    assert info["path"] == str(calls["public_file"])
    assert info["public_sha256"] == ball_detect.PUBLIC_MODEL_SHA256


@pytest.mark.asyncio
async def test_not_signed_in_uses_public_without_asking(tmp_path, calls):
    session, _ = await _open(tmp_path, signed_in=False)
    assert session == "plain-session"
    assert calls["licensed"] == []
    assert len(calls["public"]) == 1


@pytest.mark.asyncio
async def test_other_licensing_failures_do_not_silently_downgrade(tmp_path, calls):
    calls["licence_outcome"] = SecureLoaderError("signature did not validate")
    with pytest.raises(SecureLoaderError):
        await _open(tmp_path)
    assert calls["public"] == []


@pytest.mark.asyncio
async def test_public_disabled_and_no_licence_is_clear_error(tmp_path, calls):
    with pytest.raises(RuntimeError, match="model_path"):
        await _open(tmp_path, signed_in=False, public_model_url="")


@pytest.mark.asyncio
async def test_public_disabled_reraises_licence_refusal(tmp_path, calls):
    calls["licence_outcome"] = NoEntitledModelError("not entitled")
    with pytest.raises(NoEntitledModelError):
        await _open(tmp_path, public_model_url="")


@pytest.mark.asyncio
async def test_unpinned_public_model_is_refused(tmp_path, calls):
    with pytest.raises(RuntimeError, match="sha256"):
        await _open(tmp_path, signed_in=False, public_model_sha256=None)
    assert calls["public"] == []


def test_pinned_default_is_well_formed():
    from video_grouper.ball_tracking.model_cache import normalize_sha256

    assert (
        normalize_sha256(ball_detect.PUBLIC_MODEL_SHA256)
        == ball_detect.PUBLIC_MODEL_SHA256
    )
    assert ball_detect.PUBLIC_MODEL_URL.startswith("https://github.com/")
