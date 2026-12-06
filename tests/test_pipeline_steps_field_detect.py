"""Unit tests for the field_detect pipeline step."""

from __future__ import annotations

import json

import pytest

# Importing register_steps registers all built-ins as a side effect.
import video_grouper.pipeline.register_steps  # noqa: F401
from video_grouper.pipeline import create_step, get_step_meta
from video_grouper.pipeline.base import StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps.field_detect import (
    FieldDetectStep,
    _sample_times,
)


def _ctx(tmp_path):
    return StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)


def _manifest(tmp_path):
    return PipelineManifest.load_or_init(
        tmp_path, str(tmp_path / "game.mp4"), str(tmp_path / "out.mp4")
    )


def test_field_detect_registered_with_expected_metadata():
    meta = get_step_meta("field_detect")
    assert meta.runtime == "service"
    assert meta.resources == ("gpu",)
    assert meta.requires == ("onnxruntime", "cv2", "av")


def test_create_field_detect_step_validates_config():
    step = create_step(
        "field_detect", {"model_path": "f.onnx", "field_sample_frames": 3}
    )
    assert isinstance(step, FieldDetectStep)
    assert step.config.model_path == "f.onnx"
    assert step.config.field_sample_frames == 3
    assert step.config.model_key is None
    assert step.config.field_score_threshold == 0.5  # default
    assert step.config.field_min_keypoints == 6  # default


def test_sample_times_spread_across_middle():
    times = _sample_times(100.0, 5)
    assert len(times) == 5
    assert times[0] == pytest.approx(10.0)  # 10% in
    assert times[-1] == pytest.approx(90.0)  # 90% in
    assert times == sorted(times)


def test_sample_times_degenerate_durations():
    # Unknown / zero duration falls back to a single midpoint sample.
    assert _sample_times(0.0, 5) == [0.0]
    assert _sample_times(60.0, 1) == [30.0]


@pytest.mark.asyncio
async def test_field_detect_requires_a_model_when_the_public_one_is_off(tmp_path):
    manifest = _manifest(tmp_path)
    step = create_step("field_detect", {"public_model_url": ""})
    with pytest.raises(RuntimeError, match="no field model is configured"):
        await step.run(manifest, _ctx(tmp_path))
    assert manifest.get("field_polygon_path") is None


def _fake_polygon(monkeypatch):
    polygon = [[float(i * 100), float(100 + (i % 5))] for i in range(10)]
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect._detect_field_polygon",
        lambda *args: (polygon, 0.8),
    )


def _record_sessions(monkeypatch, opened):
    def fake_create_session(model_path, use_gpu=False, **_k):
        opened.append(str(model_path))
        return object()

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect.create_field_session",
        fake_create_session,
    )


def _no_licence(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("no licence may be requested")

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect.build_secure_loader_session",
        refuse,
    )


@pytest.mark.asyncio
async def test_field_detect_defaults_to_the_public_model(tmp_path, monkeypatch):
    """Nothing configured: the pinned public model is fetched through the cache
    and loaded from its cached path; no licence is requested."""
    from video_grouper.pipeline.steps.field_detect import (
        PUBLIC_MODEL_SHA256,
        PUBLIC_MODEL_URL,
    )

    fetched = {}
    cached = tmp_path / "model_cache" / f"{PUBLIC_MODEL_SHA256}.onnx"

    def fake_fetch(url, sha, cache, group):
        fetched.update(url=url, sha=sha, root=cache.root, group=group)
        return cached

    monkeypatch.setattr(
        "video_grouper.ball_tracking.model_cache.fetch_public_model", fake_fetch
    )
    opened: list[str] = []
    _record_sessions(monkeypatch, opened)
    _fake_polygon(monkeypatch)
    _no_licence(monkeypatch)

    manifest = _manifest(tmp_path)
    step = create_step("field_detect", {"device": "cpu"})
    assert await step.run(manifest, _ctx(tmp_path)) is True

    assert fetched == {
        "url": PUBLIC_MODEL_URL,
        "sha": PUBLIC_MODEL_SHA256,
        "root": tmp_path / "model_cache",
        "group": "public-field",
    }
    assert opened == [str(cached)]
    payload = json.loads((tmp_path / "field_polygon.json").read_text("utf-8"))
    assert payload["source"] == "public"


@pytest.mark.asyncio
async def test_field_detect_public_model_downloads_verifies_and_caches(
    tmp_path, monkeypatch
):
    """End to end through the real cache: the first run downloads and verifies
    the file, the second is served from the cache without the network."""
    import hashlib

    import httpx

    body = b"public field model bytes"
    sha = hashlib.sha256(body).hexdigest()
    requests = []

    def handler(request):
        requests.append(str(request.url))
        return httpx.Response(200, content=body)

    real_client = httpx.Client
    monkeypatch.setattr(
        "httpx.Client",
        lambda *a, **k: real_client(transport=httpx.MockTransport(handler)),
    )
    opened: list[str] = []
    _record_sessions(monkeypatch, opened)
    _fake_polygon(monkeypatch)
    _no_licence(monkeypatch)
    config = {
        "device": "cpu",
        "public_model_url": "https://example.invalid/model.onnx",
        "public_model_sha256": sha,
    }

    for _ in range(2):
        step = create_step("field_detect", config)
        assert await step.run(_manifest(tmp_path), _ctx(tmp_path)) is True

    assert requests == ["https://example.invalid/model.onnx"]  # downloaded once
    cached = tmp_path / "model_cache" / f"{sha}.onnx"
    assert cached.read_bytes() == body
    assert opened == [str(cached), str(cached)]


@pytest.mark.asyncio
async def test_field_detect_public_model_hash_mismatch_is_fatal(tmp_path, monkeypatch):
    import httpx

    real_client = httpx.Client
    monkeypatch.setattr(
        "httpx.Client",
        lambda *a, **k: real_client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, content=b"tampered")
            )
        ),
    )
    opened: list[str] = []
    _record_sessions(monkeypatch, opened)
    _no_licence(monkeypatch)
    step = create_step(
        "field_detect",
        {
            "public_model_url": "https://example.invalid/m.onnx",
            "public_model_sha256": "a" * 64,
        },
    )
    manifest = _manifest(tmp_path)
    with pytest.raises(RuntimeError, match="SHA-256"):
        await step.run(manifest, _ctx(tmp_path))
    assert opened == []
    assert manifest.get("field_polygon_path") is None
    assert not list((tmp_path / "model_cache").glob("*.onnx"))


@pytest.mark.asyncio
@pytest.mark.parametrize("sha", ["not-a-hash", "", None])
async def test_field_detect_public_model_needs_a_pinned_sha(tmp_path, monkeypatch, sha):
    _no_licence(monkeypatch)

    def no_download(*a, **k):
        raise AssertionError("an unpinned public model must not be downloaded")

    monkeypatch.setattr(
        "video_grouper.ball_tracking.model_cache.fetch_public_model", no_download
    )
    step = create_step("field_detect", {"public_model_sha256": sha})
    with pytest.raises(RuntimeError, match="public_model_sha256"):
        await step.run(_manifest(tmp_path), _ctx(tmp_path))


def test_field_detect_none_url_is_stored_as_disabled():
    from video_grouper.pipeline.steps.field_detect import FieldDetectStepConfig

    assert FieldDetectStepConfig(public_model_url=None).public_model_url == ""
    assert FieldDetectStepConfig(public_model_sha256=None).public_model_sha256 == ""
    assert FieldDetectStepConfig().public_model_url.startswith("https://")


@pytest.mark.asyncio
async def test_field_detect_explicit_model_key_is_licensed(tmp_path, monkeypatch):
    """An explicit model_key is always the licensed path; the public model is
    not consulted, and a licensing failure is not hidden by it."""
    calls = []

    def fake_licensed(
        step_name, key, channel, pipeline_version, ctx, use_gpu=True, *_a
    ):
        calls.append((step_name, key, channel))
        return object()

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect.build_secure_loader_session",
        fake_licensed,
    )

    def no_public(*a, **k):
        raise AssertionError("the public model must not be fetched")

    monkeypatch.setattr(
        "video_grouper.ball_tracking.model_cache.fetch_public_model", no_public
    )
    _fake_polygon(monkeypatch)
    step = create_step(
        "field_detect", {"model_key": "<model-key>", "field_detect_channel": "beta"}
    )
    assert await step.run(_manifest(tmp_path), _ctx(tmp_path)) is True
    assert calls == [("field_detect", "<model-key>", "beta")]
    payload = json.loads((tmp_path / "field_polygon.json").read_text("utf-8"))
    assert payload["source"] == "model_key"

    def failing(*a, **k):
        raise RuntimeError("licence refused")

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect.build_secure_loader_session",
        failing,
    )
    with pytest.raises(RuntimeError, match="licence refused"):
        await step.run(_manifest(tmp_path), _ctx(tmp_path))


@pytest.mark.asyncio
async def test_field_detect_model_path_beats_model_key(tmp_path, monkeypatch):
    opened: list[str] = []
    _record_sessions(monkeypatch, opened)
    _fake_polygon(monkeypatch)
    _no_licence(monkeypatch)
    step = create_step(
        "field_detect",
        {"model_path": "local.onnx", "model_key": "<model-key>", "device": "cpu"},
    )
    assert await step.run(_manifest(tmp_path), _ctx(tmp_path)) is True
    assert opened == ["local.onnx"]


@pytest.mark.asyncio
async def test_field_detect_writes_polygon_and_manifest(tmp_path, monkeypatch):
    """With a model configured and a polygon found, the step writes
    field_polygon.json and records field_polygon_path — the artifact key the
    track and render steps read."""
    captured = {}
    polygon = [[float(i * 100), float(100 + (i % 5))] for i in range(10)]

    def fake_create_session(model_path, use_gpu=False, **_k):
        captured["model_path"] = str(model_path)
        captured["use_gpu"] = use_gpu
        return object()

    def fake_detect_polygon(
        video_path,
        session,
        score_threshold,
        min_keypoints,
        sample_frames,
        min_confident_frames=1,
        fallback_to_best=True,
        after_run=None,
    ):
        captured["video_path"] = video_path
        captured["score_threshold"] = score_threshold
        captured["min_keypoints"] = min_keypoints
        captured["sample_frames"] = sample_frames
        captured["min_confident_frames"] = min_confident_frames
        captured["fallback_to_best"] = fallback_to_best
        return polygon, 0.91

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect.create_field_session",
        fake_create_session,
    )
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect._detect_field_polygon",
        fake_detect_polygon,
    )

    manifest = _manifest(tmp_path)
    step = create_step(
        "field_detect",
        {"model_path": "f.onnx", "device": "cpu", "field_sample_frames": 3},
    )
    ok = await step.run(manifest, _ctx(tmp_path))
    assert ok is True

    polygon_path = tmp_path / "field_polygon.json"
    assert manifest.get("field_polygon_path") == str(polygon_path)
    payload = json.loads(polygon_path.read_text(encoding="utf-8"))
    assert payload["polygon"] == polygon
    assert payload["mean_score"] == 0.91
    assert payload["source"] == "model_path"
    # config threaded through
    assert captured["use_gpu"] is False
    assert captured["sample_frames"] == 3
    # The render/track loaders read payload["polygon"] — same shape they parse.
    assert len(payload["polygon"]) == 10


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [None, ([[0, 0]] * 9, 0.9)])
async def test_field_detect_requires_ten_points(tmp_path, monkeypatch, result):
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect.create_field_session",
        lambda *a, **_k: object(),
    )
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect._detect_field_polygon",
        lambda *a: result,
    )
    manifest = _manifest(tmp_path)
    with pytest.raises(RuntimeError, match="10-point field polygon"):
        await create_step("field_detect", {"model_path": "f.onnx"}).run(
            manifest, _ctx(tmp_path)
        )
    assert manifest.get("field_polygon_path") is None


def test_render_defaults_to_full_frame_polygon():
    """Render's polygon requirement: absent a real polygon it synthesizes the
    full-frame rectangle (one geometry code path either way)."""
    import numpy as np

    from video_grouper.pipeline.steps.render import _polygon_or_full_frame

    full = _polygon_or_full_frame(None, 5120, 1440)
    assert full.dtype == np.float32
    assert full.tolist() == [
        [0.0, 0.0],
        [5120.0, 0.0],
        [5120.0, 1440.0],
        [0.0, 1440.0],
    ]
    # A real polygon passes through untouched.
    real = np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.float32)
    assert _polygon_or_full_frame(real, 5120, 1440) is real


@pytest.mark.asyncio
async def test_field_detect_model_key_requires_a_signed_in_entitlements_provider(
    tmp_path,
):
    """model_key with no entitlements provider raises (same contract as detect)."""
    manifest = _manifest(tmp_path)
    step = create_step("field_detect", {"model_key": "some-key"})
    with pytest.raises(RuntimeError, match="licensed model.*model_path"):
        await step.run(manifest, _ctx(tmp_path))  # ctx has no entitlements


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("device", "use_gpu"),
    [
        ("cuda:0", True),
        ("dml", True),
        ("DirectML", True),
        ("gpu", True),
        ("cpu", False),
        (" CPU ", False),
    ],
)
async def test_any_device_but_cpu_asks_for_the_gpu(
    tmp_path, monkeypatch, device, use_gpu
):
    """Windows runs DirectML: ``device = dml`` must not silently mean the CPU."""
    captured = {}

    def fake_create_session(model_path, use_gpu=False, **_k):
        captured["use_gpu"] = use_gpu
        return object()

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect.create_field_session",
        fake_create_session,
    )
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect._detect_field_polygon",
        lambda *_a, **_k: ([[float(i), float(i % 3)] for i in range(10)], 0.9),
    )
    step = create_step("field_detect", {"model_path": "f.onnx", "device": device})
    await step.run(_manifest(tmp_path), _ctx(tmp_path))
    assert captured["use_gpu"] is use_gpu


@pytest.mark.asyncio
@pytest.mark.parametrize("reset", [False, True])
async def test_field_detect_reports_a_cpu_fallback_without_failing(
    tmp_path, monkeypatch, reset
):
    """DirectML dropped at session creation, or reset to the CPU by ONNX Runtime
    during the first run: the step still writes the polygon, and the fallback goes
    into the polygon file, the dashboard record and one alert."""
    from video_grouper.inference import execution_report, field_detector

    providers = {
        "now": ["CPUExecutionProvider"]
        if not reset
        else ["DmlExecutionProvider", "CPUExecutionProvider"]
    }

    class _Session:
        def get_providers(self):
            return list(providers["now"])

    monkeypatch.setattr(
        field_detector.ort,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect.create_field_session",
        lambda *_a, **_k: _Session(),
    )
    polygon = [[float(i * 100), float(100 + (i % 5))] for i in range(10)]

    def fake_detect(*args):
        providers["now"] = ["CPUExecutionProvider"]  # the run's reset, if any
        args[-1]()  # after_run
        return polygon, 0.8

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect._detect_field_polygon", fake_detect
    )
    alerts: list[tuple[str, str]] = []

    async def notify(title, message):
        alerts.append((title, message))
        return True

    from video_grouper.pipeline.steps import gpu_fallback

    monkeypatch.setattr(gpu_fallback, "_alerted", set())
    ctx = StepContext(
        group_dir=tmp_path, team_name=None, storage_path=tmp_path, notify=notify
    )
    manifest = _manifest(tmp_path)
    step = create_step("field_detect", {"model_path": "f.onnx"})
    assert await step.run(manifest, ctx) is True

    written = json.loads((tmp_path / "field_polygon.json").read_text())
    assert written["execution"]["gpu_fallback"] is True
    assert written["execution"]["providers"] == ["CPUExecutionProvider"]
    expected = "failed during inference" if reset else "could not start"
    assert expected in written["execution"]["warning"]
    record = execution_report.read(tmp_path, "field")
    assert record["gpu_fallback"] is True and record["recording"] == tmp_path.name
    assert len(alerts) == 1 and alerts[0][0] == "Field outline is running on the CPU"


@pytest.mark.asyncio
async def test_field_detect_on_the_gpu_records_no_fallback(tmp_path, monkeypatch):
    from video_grouper.inference import execution_report, field_detector

    class _Session:
        def get_providers(self):
            return ["DmlExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setattr(
        field_detector.ort,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect.create_field_session",
        lambda *_a, **_k: _Session(),
    )
    _fake_polygon(monkeypatch)
    manifest = _manifest(tmp_path)
    step = create_step("field_detect", {"model_path": "f.onnx"})
    assert await step.run(manifest, _ctx(tmp_path)) is True
    written = json.loads((tmp_path / "field_polygon.json").read_text())
    assert written["execution"]["gpu_fallback"] is False
    assert execution_report.read(tmp_path, "field")["gpu_fallback"] is False


@pytest.mark.asyncio
async def test_licensed_field_model_honours_device_cpu(tmp_path, monkeypatch):
    seen = {}

    def fake_build(step, key, channel, version, ctx, use_gpu=True, *_a):
        seen["use_gpu"] = use_gpu
        return object()

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect.build_secure_loader_session",
        fake_build,
    )
    _fake_polygon(monkeypatch)
    step = create_step("field_detect", {"model_key": "field-v1", "device": "cpu"})
    assert await step.run(_manifest(tmp_path), _ctx(tmp_path)) is True
    assert seen["use_gpu"] is False


def test_field_polygon_checks_the_providers_after_every_frame(monkeypatch):
    """ONNX Runtime can move the session to the CPU on any run, not just the first:
    the provider check follows every sampled frame."""
    import sys
    import types

    import numpy as np

    from video_grouper.pipeline.steps import field_detect

    class _Frame:
        def to_ndarray(self, format):
            return np.zeros((4, 4, 3), dtype=np.uint8)

    class _Container:
        duration = None
        streams = types.SimpleNamespace(
            video=[types.SimpleNamespace(duration=100, time_base=1, thread_type="")]
        )

        def seek(self, *_a, **_k):
            pass

        def decode(self, _stream):
            return iter([_Frame()])

        def close(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "av",
        types.SimpleNamespace(open=lambda _p: _Container(), time_base=1_000_000),
    )
    runs: list[str] = []
    monkeypatch.setattr(
        field_detect,
        "_infer_keypoints",
        lambda _img, _s: (runs.append("run"), (np.zeros((10, 2)), np.zeros(10)))[1],
    )
    field_detect._detect_field_polygon(
        "v.mp4", object(), 0.5, 4, 5, after_run=lambda: runs.append("check")
    )
    assert runs == ["run", "check"] * 5


@pytest.mark.asyncio
async def test_field_detect_with_its_nodes_on_the_cpu_is_a_fallback(
    tmp_path, monkeypatch
):
    """DirectML stays registered, but the first run's nodes ran on the CPU: the
    placement of that run says so, as for ball detection."""
    from video_grouper.inference import field_detector

    class _Session:
        def get_providers(self):
            return ["DmlExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setattr(
        field_detector.ort,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect.create_field_session",
        lambda *_a, **_k: _Session(),
    )
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect.node_placement",
        lambda _s: {
            "nodes": {"CPUExecutionProvider": 25},
            "kernel_us": {},
            "cpu_compute_nodes": 25,
            "cpu_compute_share": 1.0,
        },
    )
    polygon = [[float(i * 100), float(100 + (i % 5))] for i in range(10)]

    def fake_detect(*args):
        args[-1]()  # after_run
        return polygon, 0.8

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect._detect_field_polygon", fake_detect
    )
    step = create_step("field_detect", {"model_path": "f.onnx"})
    assert await step.run(_manifest(tmp_path), _ctx(tmp_path)) is True
    written = json.loads((tmp_path / "field_polygon.json").read_text())
    assert written["execution"]["gpu_fallback"] is True
    assert written["execution"]["cause"] == "nodes_on_cpu"


def _cpu_field_step(monkeypatch):
    """A field step whose model's nodes ran on the CPU (a fallback to alert)."""
    from video_grouper.inference import field_detector
    from video_grouper.pipeline.steps import gpu_fallback

    class _Session:
        def get_providers(self):
            return ["DmlExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setattr(gpu_fallback, "_alerted", set())
    monkeypatch.setattr(
        field_detector.ort,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect.create_field_session",
        lambda *_a, **_k: _Session(),
    )
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect.node_placement",
        lambda _s: {
            "nodes": {"CPUExecutionProvider": 25},
            "kernel_us": {},
            "cpu_compute_nodes": 25,
            "cpu_compute_share": 1.0,
        },
    )
    polygon = [[float(i * 100), float(100 + (i % 5))] for i in range(10)]

    def fake_detect(*args):
        args[-1]()  # after_run
        return polygon, 0.8

    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect._detect_field_polygon", fake_detect
    )
    return create_step("field_detect", {"model_path": "f.onnx"})


@pytest.mark.asyncio
async def test_field_detect_publishes_its_polygon_before_it_alerts(
    tmp_path, monkeypatch
):
    """The alert waits on the network: the polygon is written and in the
    manifest first, so a cancel or shutdown during the alert keeps it."""
    import asyncio

    step = _cpu_field_step(monkeypatch)
    manifest = _manifest(tmp_path)
    at_alert: dict = {}
    entered = asyncio.Event()

    async def notify(title, message):
        at_alert["polygon"] = (tmp_path / "field_polygon.json").exists()
        at_alert["manifest"] = manifest.get("field_polygon_path")
        entered.set()
        await asyncio.Event().wait()  # a shutdown cancels it here

    ctx = StepContext(
        group_dir=tmp_path, team_name=None, storage_path=tmp_path, notify=notify
    )
    run = asyncio.create_task(step.run(manifest, ctx))
    await asyncio.wait_for(entered.wait(), 5)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert at_alert["polygon"] is True
    assert at_alert["manifest"] == str(tmp_path / "field_polygon.json")
    assert (tmp_path / "field_polygon.json").exists()


@pytest.mark.asyncio
async def test_field_detect_reports_a_fallback_when_no_polygon_is_found(
    tmp_path, monkeypatch
):
    """The run raised (no 10-point polygon): its fallback is still alerted."""
    step = _cpu_field_step(monkeypatch)
    monkeypatch.setattr(
        "video_grouper.pipeline.steps.field_detect._detect_field_polygon",
        lambda *args: (args[-1](), None)[1],
    )
    sent = []

    async def notify(title, message):
        sent.append(title)
        return True

    ctx = StepContext(
        group_dir=tmp_path, team_name=None, storage_path=tmp_path, notify=notify
    )
    with pytest.raises(RuntimeError, match="10-point field polygon"):
        await step.run(_manifest(tmp_path), ctx)
    assert sent == ["Field outline is running on the CPU"]
