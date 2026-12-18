"""Unit tests for the built-in pipeline steps (registration + wiring)."""

from __future__ import annotations

import json

import pytest

# Importing register_steps registers all built-ins as a side effect. In the dev
# venv the ONNX/cv2/av stack is present, so all of them register.
import video_grouper.pipeline.register_steps  # noqa: F401
from video_grouper.pipeline import create_step, get_step_meta, list_steps
from video_grouper.pipeline.base import StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps.ball_detect import BallDetectStep
from video_grouper.pipeline.steps.stitch_correct import StitchCorrectStep

BUILTINS = {
    "autocam",
    "stitch_correct",
    "field_detect",
    "ball_detect",
    "ball_select",
    "plan_camera",
    "render",
}

POLY = [
    [100.0, 1000.0],
    [500.0, 1010.0],
    [960.0, 1015.0],
    [1420.0, 1010.0],
    [1820.0, 1000.0],
    [1600.0, 300.0],
    [1280.0, 295.0],
    [960.0, 290.0],
    [640.0, 295.0],
    [320.0, 300.0],
]


def _ctx(tmp_path):
    return StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)


def test_register_steps_registers_all_builtins():
    assert BUILTINS <= set(list_steps())
    assert "track" not in list_steps()  # replaced by ball_select


def test_step_metadata():
    detect = get_step_meta("ball_detect")
    assert detect.runtime == "service"
    assert detect.resources == ("gpu",)
    assert detect.requires == ("onnxruntime", "cv2")
    assert detect.available is True  # deps present in dev venv

    autocam = get_step_meta("autocam")
    assert autocam.runtime == "tray"
    assert autocam.resources == ("autocam_ui",)
    assert autocam.requires == ()

    render = get_step_meta("render")
    # The cylindrical broadcast render uses cv2.remap (de-fisheye) in addition
    # to av, so it requires both.
    assert render.requires == ("av", "cv2")
    assert render.resources == ("ram_heavy",)

    select = get_step_meta("ball_select")
    assert select.runtime == "service"
    assert select.resources == ()


def test_create_detect_step_validates_config():
    step = create_step(
        "ball_detect", {"model_path": "m.onnx", "detect_confidence": 0.3}
    )
    assert isinstance(step, BallDetectStep)
    assert step.config.model_path == "m.onnx"
    assert step.config.detect_confidence == 0.3
    assert step.config.device == "cuda:0"  # default
    assert step.config.model_key is None


@pytest.mark.asyncio
async def test_stitch_passthrough_when_no_profile(tmp_path):
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(tmp_path / "game.mp4"), str(tmp_path / "out.mp4")
    )
    step = create_step("stitch_correct", {})  # no stitch_profile_path
    assert isinstance(step, StitchCorrectStep)
    ok = await step.run(manifest, _ctx(tmp_path))
    assert ok is True
    assert manifest.get("stitched_path") is None
    # input_path unchanged on pass-through
    assert manifest.get("input_path") == str(tmp_path / "game.mp4")


def _stitch_profile(dx: int) -> dict:
    return {
        "source_width": 7680,
        "source_height": 2160,
        "seam_x": 3840,
        "dx_anchors": [[0, dx], [2160, 0]],
        "metadata": {"created_utc": "2026-11-27T10:00:00+00:00"},
    }


async def _run_stitch(tmp_path, monkeypatch, config: dict) -> list[str]:
    """Run stitch_correct with the encode stubbed; return the profiles it used."""
    from video_grouper.pipeline.steps import stitch_correct

    used: list[str] = []

    def fake_correct(in_path: str, out_path: str, profile_path: str) -> bool:
        used.append(profile_path)
        return True

    monkeypatch.setattr(stitch_correct, "_correct_video", fake_correct)
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(tmp_path / "game.mp4"), str(tmp_path / "out.mp4")
    )
    assert await create_step("stitch_correct", config).run(manifest, _ctx(tmp_path))
    return used


@pytest.mark.asyncio
async def test_stitch_uses_a_profile_pulled_from_the_account_by_default(
    tmp_path, monkeypatch
):
    """The device link installs a pulled profile; renders use it unconfigured."""
    from video_grouper.utils.stitch_remap import (
        install_pulled_profile,
        local_profile_path,
    )

    saved = local_profile_path(tmp_path)  # tmp_path is the storage root
    assert install_pulled_profile(saved, _stitch_profile(-10)) == "written"

    assert await _run_stitch(tmp_path, monkeypatch, {}) == [str(saved)]
    # The preset's empty string means "not set by hand" too.
    used = await _run_stitch(tmp_path, monkeypatch, {"stitch_profile_path": ""})
    assert used == [str(saved)]


@pytest.mark.asyncio
async def test_a_hand_set_stitch_profile_wins_over_the_saved_one(tmp_path, monkeypatch):
    from video_grouper.utils.stitch_remap import local_profile_path

    local_profile_path(tmp_path).write_text(json.dumps(_stitch_profile(-10)))
    mine = tmp_path / "my_calibration.json"
    mine.write_text(json.dumps(_stitch_profile(-7)))

    used = await _run_stitch(tmp_path, monkeypatch, {"stitch_profile_path": str(mine)})
    assert used == [str(mine)]


@pytest.mark.asyncio
async def test_detect_step_local_path(tmp_path, monkeypatch):
    captured = {}

    def fake_create_session(model_path, use_gpu=False, **kwargs):
        captured["model_path"] = str(model_path)
        captured["use_gpu"] = use_gpu
        return object()

    def fake_detect_video_candidates(video_path, session, polygon, **kw):
        captured["polygon_len"] = len(polygon)
        captured["stride"] = kw["stride"]
        captured["threshold"] = kw["threshold"]
        return {0: [(1.0, 2.0, 0.9)]}, {
            "src_w": 1920,
            "src_h": 1080,
            "fps": 20.0,
            "n_frames": 1,
            "timing": {"fps_assumed": False, "frames_with_estimated_time": 0},
        }

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.ball_detect.open_model", fake_create_session
    )
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.ball_detect.detect_video_candidates",
        fake_detect_video_candidates,
    )

    in_path = tmp_path / "game.mp4"
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(in_path), str(tmp_path / "out.mp4")
    )
    poly_path = tmp_path / "field.json"
    poly_path.write_text(json.dumps({"polygon": POLY}), encoding="utf-8")
    manifest.put("field_polygon_path", str(poly_path))
    step = create_step(
        "ball_detect",
        {"model_path": "m.onnx", "detect_confidence": 0.3, "detect_frame_interval": 4},
    )
    ok = await step.run(manifest, _ctx(tmp_path))
    assert ok is True

    det_path = tmp_path / "detections.json"
    assert det_path.exists()
    art = json.loads(det_path.read_text(encoding="utf-8"))
    assert art["schema"] == "candidates/2"  # rows now carry size_px (EXP-BALL-47)
    assert art["frames"]["0"][0][2] == 0.9
    assert manifest.get("detections_path") == str(det_path)
    # config threaded through to the detector
    assert captured["threshold"] == 0.3
    assert captured["stride"] == 4
    assert captured["polygon_len"] == 10


@pytest.mark.asyncio
async def test_detect_step_requires_field_polygon(tmp_path):
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(tmp_path / "game.mp4"), str(tmp_path / "out.mp4")
    )
    step = create_step("ball_detect", {"model_path": "m.onnx"})
    with pytest.raises(RuntimeError, match="field polygon"):
        await step.run(manifest, _ctx(tmp_path))


@pytest.mark.asyncio
async def test_detect_step_errors_without_model(tmp_path):
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(tmp_path / "game.mp4"), str(tmp_path / "out.mp4")
    )
    poly_path = tmp_path / "field.json"
    poly_path.write_text(json.dumps({"polygon": POLY}), encoding="utf-8")
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(tmp_path / "game.mp4"), str(tmp_path / "out.mp4")
    )
    manifest.put("field_polygon_path", str(poly_path))
    step = create_step("ball_detect", {"model_key": "ball_detection"})
    # not signed in -> plain error naming both options
    with pytest.raises(RuntimeError, match="Sign in to Team Tech Tools.*model_path"):
        await step.run(manifest, _ctx(tmp_path))


def _detect_manifest(tmp_path):
    poly_path = tmp_path / "field.json"
    poly_path.write_text(json.dumps({"polygon": POLY}), encoding="utf-8")
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(tmp_path / "game.mp4"), str(tmp_path / "out.mp4")
    )
    manifest.put("field_polygon_path", str(poly_path))
    return manifest


class _Meta:
    def __init__(self, m):
        self.custom_metadata_map = m


class _Session:
    def __init__(self, meta=None):
        self._meta = meta or {}

    def get_modelmeta(self):
        return _Meta(self._meta)


def _fake_detect(monkeypatch):
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.ball_detect.detect_video_candidates",
        lambda *a, **k: (
            {0: [(1.0, 2.0, 0.9, 5.0)]},
            {
                "src_w": 1920,
                "src_h": 1080,
                "fps": 20.0,
                "n_frames": 1,
                "timing": {"fps_assumed": False, "frames_with_estimated_time": 0},
            },
        ),
    )


@pytest.mark.asyncio
async def test_detect_explicit_model_key_uses_licensed_model(tmp_path, monkeypatch):
    """Explicit model_key + signed in -> the licensed model is requested, with
    this install's version; its embedded selector is kept in memory only."""
    import base64
    import threading
    from unittest.mock import MagicMock

    from video_grouper.integrations.entitlements.fake import FakeEntitlements
    from video_grouper.pipeline.steps.ball_detect import DEFAULT_MODEL_KEY
    from video_grouper.pipeline.steps.licensed_model import SELECTOR_META_KEY
    from video_grouper.version import VERSION

    _fake_detect(monkeypatch)
    loaded = MagicMock(
        session=_Session({SELECTOR_META_KEY: base64.b64encode(b"SEL").decode()}),
        model_key=DEFAULT_MODEL_KEY,
        version="0.9.0",
        tier="t",
        provider="cpu",
    )
    calls = []

    class _Loader:
        def __init__(self, *a, **k):
            pass

        def acquire(self, key, channel=None, pipeline_version=None, **kwargs):
            calls.append((key, channel, pipeline_version))
            return loaded

    monkeypatch.setattr(
        "video_grouper.ball_tracking.secure_loader.SecureLoader", _Loader
    )
    loop_thread = threading.get_ident()

    class WorkerEntitlements(FakeEntitlements):
        @property
        def available(self):
            assert threading.get_ident() != loop_thread
            return super().available

    ctx = StepContext(
        group_dir=tmp_path,
        team_name=None,
        storage_path=tmp_path,
        entitlements=WorkerEntitlements(licensee="u1"),
    )
    from video_grouper.pipeline.presets import PRESETS

    manifest = PipelineManifest.load_or_init(
        tmp_path, str(tmp_path / "game.mp4"), str(tmp_path / "out.mp4")
    )
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect._detect_field_polygon",
        lambda *args: (POLY, 0.9),
    )
    # Nothing configured for field_detect: it uses the public field model.
    monkeypatch.setattr(
        "video_grouper.ball_tracking.model_cache.fetch_public_model",
        lambda url, sha, cache, group: tmp_path / "public-field.onnx",
    )
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect.create_field_session",
        lambda path, use_gpu=False, **kwargs: object(),
    )
    for _, name, config in PRESETS["homegrown"]:
        if name == "field_detect":
            assert await create_step(name, config).run(manifest, ctx)
        elif name == "ball_detect":
            assert await create_step(
                name, {**config, "model_key": DEFAULT_MODEL_KEY}
            ).run(manifest, ctx)
    assert calls == [(DEFAULT_MODEL_KEY, None, VERSION)]
    art = json.loads((tmp_path / "detections.json").read_text(encoding="utf-8"))
    assert art["model"]["source"] == "licensed"
    assert art["model"]["key"] == DEFAULT_MODEL_KEY
    assert art["model"]["version"] == "0.9.0"
    assert ctx.model_payloads == {f"{DEFAULT_MODEL_KEY}@0.9.0": b"SEL"}
    assert not list(tmp_path.glob("*.npz"))  # nothing written to disk


class _RefusingEntitlements:
    """Signed in, but the licence request fails the way TTT answers it."""

    available = True

    def __init__(self, exc):
        self._exc = exc

    def licensee(self):
        return "u1"

    def license_model(self, *a, **k):
        raise self._exc


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body", "reason"),
    [
        (403, "not_entitled", "not entitled"),
        (403, "forbidden", "provider denied"),
        (404, "", "no compatible version"),
    ],
)
async def test_detect_reports_license_failure(
    tmp_path, monkeypatch, status, body, reason
):
    from video_grouper.api_integrations.ttt_api import TTTApiError
    from video_grouper.ball_tracking.secure_loader import SecureLoaderError

    _fake_detect(monkeypatch)
    ctx = StepContext(
        group_dir=tmp_path,
        team_name=None,
        storage_path=tmp_path,
        entitlements=_RefusingEntitlements(
            TTTApiError("no", status_code=status, response_body=body)
        ),
    )
    with pytest.raises(SecureLoaderError, match=reason + ".*model_path"):
        await create_step("ball_detect", {"model_key": "ball_detection"}).run(
            _detect_manifest(tmp_path), ctx
        )
    assert not (tmp_path / "detections.json").exists()


@pytest.mark.asyncio
async def test_detect_unreachable_ttt_is_not_called_a_plan_problem(
    tmp_path, monkeypatch
):
    _fake_detect(monkeypatch)
    ctx = StepContext(
        group_dir=tmp_path,
        team_name=None,
        storage_path=tmp_path,
        entitlements=_RefusingEntitlements(ConnectionError("offline")),
    )
    from video_grouper.ball_tracking.secure_loader import SecureLoaderError

    with pytest.raises(SecureLoaderError, match="ball_detection: offline"):
        await create_step("ball_detect", {"model_key": "ball_detection"}).run(
            _detect_manifest(tmp_path), ctx
        )


@pytest.mark.asyncio
async def test_detect_local_model_path_wins_over_sign_in(tmp_path, monkeypatch):
    from video_grouper.integrations.entitlements.fake import FakeEntitlements

    _fake_detect(monkeypatch)
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.ball_detect.open_model",
        lambda path, use_gpu, **kwargs: _Session(),
    )
    ent = FakeEntitlements(licensee="u1")
    ctx = StepContext(
        group_dir=tmp_path, team_name=None, storage_path=tmp_path, entitlements=ent
    )
    step = create_step("ball_detect", {"model_path": "m.onnx", "model_key": "k"})
    assert await step.run(_detect_manifest(tmp_path), ctx) is True
    assert ent.calls == []  # TTT never asked
    art = json.loads((tmp_path / "detections.json").read_text(encoding="utf-8"))
    from pathlib import Path

    assert art["model"] == {
        "source": "path",
        "path": str(Path("m.onnx").resolve()),
        # The file's version; unknown here (not on disk), so never reused.
        "sha256": None,
        "selector_sha256": None,
    }


@pytest.mark.asyncio
async def test_detect_defaults_to_public_model_without_account(tmp_path, monkeypatch):
    """With no model_path or model_key, ball_detect fetches the pinned public
    model without needing an account."""
    from video_grouper.pipeline.steps.ball_detect import (
        PUBLIC_MODEL_SHA256,
        PUBLIC_MODEL_URL,
    )

    _fake_detect(monkeypatch)
    fetched: list[tuple[str, str, str]] = []
    cached = tmp_path / "public-ball.onnx"
    cached.write_bytes(b"fake-onnx")

    def fake_fetch(url, sha, cache, group):
        fetched.append((url, sha, group))
        return cached

    monkeypatch.setattr(
        "video_grouper.ball_tracking.model_cache.fetch_public_model", fake_fetch
    )
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.ball_detect.open_model",
        lambda path, use_gpu, **kwargs: _Session(),
    )
    ctx = StepContext(
        group_dir=tmp_path, team_name=None, storage_path=tmp_path, entitlements=None
    )
    assert await create_step("ball_detect", {}).run(_detect_manifest(tmp_path), ctx)
    assert fetched == [(PUBLIC_MODEL_URL, PUBLIC_MODEL_SHA256, "public-ball")]
    art = json.loads((tmp_path / "detections.json").read_text(encoding="utf-8"))
    assert art["model"] == {
        "source": "public",
        "url": PUBLIC_MODEL_URL,
        "sha256": PUBLIC_MODEL_SHA256,
        "selector_sha256": None,
    }


@pytest.mark.asyncio
async def test_detect_public_model_opt_out_and_sha_pin(tmp_path):
    from video_grouper.pipeline.steps.ball_detect import BallDetectStepConfig

    assert BallDetectStepConfig(public_model_url=None).public_model_url == ""
    assert BallDetectStepConfig(public_model_sha256=None).public_model_sha256 == ""
    assert BallDetectStepConfig().public_model_url.startswith("https://")

    ctx = StepContext(
        group_dir=tmp_path, team_name=None, storage_path=tmp_path, entitlements=None
    )
    with pytest.raises(RuntimeError, match="no ball model is configured"):
        await create_step("ball_detect", {"public_model_url": ""}).run(
            _detect_manifest(tmp_path), ctx
        )
    with pytest.raises(RuntimeError, match="public_model_sha256"):
        await create_step("ball_detect", {"public_model_sha256": "short"}).run(
            _detect_manifest(tmp_path), ctx
        )


def test_detect_evidence_models_defaults_to_bundled_person_for_box_query(
    tmp_path, monkeypatch
):
    from video_grouper.pipeline.steps.ball_detect import (
        BallDetectStepConfig,
        _evidence_models,
    )

    bundled = tmp_path / "person.onnx"
    bundled.write_bytes(b"p")
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.ball_detect.resolve_person_model",
        lambda: str(bundled),
    )

    # Box-query models default to bundled person.onnx when unset.
    assert _evidence_models(BallDetectStepConfig(), default_person=True) == {
        "person": bundled.resolve()
    }
    # Legacy/non-box-query models do not auto-enable person evidence.
    assert _evidence_models(BallDetectStepConfig(), default_person=False) == {}
    # Empty string explicitly disables bundled person evidence.
    assert (
        _evidence_models(
            BallDetectStepConfig(person_model_path=""), default_person=True
        )
        == {}
    )
