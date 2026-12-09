"""ball_select step: candidates/2 (or legacy /1) + polygon -> dense trajectory.json."""

from __future__ import annotations

import json
from hashlib import sha256

import numpy as np
import pytest

from video_grouper.inference.ball_selector import FEATURE_NAMES
from video_grouper.inference.world_geometry import polygon_sha256
from video_grouper.pipeline import _STEP_REGISTRY  # noqa: PLC2701 (test-only)
from video_grouper.pipeline.steps.ball_select import (
    BallSelectStepConfig,
    _read_candidates,
    _reference_candidates,
    _run_selection,
)
from video_grouper.pipeline.steps.render_motion import source_coordinates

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


@pytest.mark.parametrize("schema", ["candidates/1", "candidates/2"])
def test_motion_projects_candidates_without_rewriting_raw_coordinates(tmp_path, schema):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"unchanged bytes for source identity")
    field = tmp_path / "field.json"
    field.write_text(json.dumps({"polygon": POLY}), encoding="utf-8")
    digest = sha256(source.read_bytes()).hexdigest()
    inset = (5, 7)
    affine = ((1.08, -0.03, 11.0), (0.03, 1.08, -8.0))
    reference = (960.0, 710.0)
    x, y = source_coordinates(*reference, inset, affine)
    raw = [x, y, 0.81]
    if schema == "candidates/2":
        raw.append(10 * np.hypot(1.08, 0.03))
    art = {
        "schema": schema,
        "input_binding": {
            "video_sha256": digest,
            "polygon_sha256": polygon_sha256(np.asarray(POLY)),
        },
        "src_w": 1920,
        "src_h": 1080,
        "n_frames": 1,
        "frames": {"0": [raw]},
    }
    motion = tmp_path / "motion.json"
    motion.write_text(
        json.dumps(
            {
                "format": "render_motion/1",
                "input_sha256": digest,
                "source_size": [1920, 1080],
                "frames": [{"pts": 12, "sampling_affine": affine}],
                "safe_inset": inset,
                "time_base": [1, 20],
            }
        ),
        encoding="utf-8",
    )
    original = json.dumps(art)
    result = _reference_candidates(art, str(field), str(motion), str(source))
    expected = [*reference, 0.81] + ([10.0] if schema == "candidates/2" else [])
    assert result["frames"]["0"][0] == pytest.approx(expected)
    assert json.dumps(art) == original

    field.write_text(json.dumps({"polygon": POLY[::-1]}), encoding="utf-8")
    with pytest.raises(ValueError, match="different source or field geometry"):
        _reference_candidates(art, str(field), str(motion), str(source))


def _write_selector_npz(path, n_features):
    rng = np.random.default_rng(0)
    hidden, emb = 4, 2
    np.savez(
        path,
        schema="selector_net_npz/1",
        w0=rng.normal(scale=0.3, size=(hidden, n_features)).astype(np.float32),
        b0=np.zeros(hidden, np.float32),
        w1=rng.normal(scale=0.3, size=(hidden, hidden)).astype(np.float32),
        b1=np.zeros(hidden, np.float32),
        w2=rng.normal(scale=0.3, size=(emb, hidden)).astype(np.float32),
        b2=np.zeros(emb, np.float32),
        head_w=rng.normal(scale=0.3, size=(1, emb)).astype(np.float32),
        head_b=np.zeros(1, np.float32),
        none_w=rng.normal(scale=0.3, size=(1, 2 * emb)).astype(np.float32),
        none_b=np.full(1, -2.0, np.float32),  # none stays unlikely
        temperature=np.float32(1.0),
        keep=np.ones(len(FEATURE_NAMES), bool),
    )


def _write_candidates(path, stride=4, n=25, schema="candidates/1"):
    frames = {}
    for i in range(n):
        g = i * stride
        ball = [400.0 + 15.0 * i, 700.0, 0.5]
        static = [1200.0, 650.0, 0.9]
        if schema == "candidates/2":  # rows carry size_px
            ball.append(6.0)
            static.append(9.0)
        frames[str(g)] = [ball, static]
    art = {
        "schema": schema,
        "stride": stride,
        "src_w": 1920,
        "src_h": 1080,
        "fps": 20.0,
        "n_frames": n * stride,
        "frames": frames,
    }
    path.write_text(json.dumps(art))


@pytest.mark.parametrize("schema", ["candidates/2", "candidates/1"])
def test_select_writes_dense_trajectory(tmp_path, schema):
    det = tmp_path / "detections.json"
    _write_candidates(det, schema=schema)
    poly = tmp_path / "field.json"
    poly.write_text(json.dumps({"polygon": POLY}))
    net = tmp_path / "sel.npz"
    _write_selector_npz(net, len(FEATURE_NAMES))
    out = tmp_path / "trajectory.json"

    cfg = BallSelectStepConfig(select_model_path=str(net))
    populated = _run_selection(_read_candidates(str(det)), str(poly), str(out), cfg)
    traj = json.loads(out.read_text())
    assert populated > 0
    assert len(traj) == 25 * 4
    assert traj[-3:] == [None] * 3
    xs = [p[0] for p in traj if p is not None]
    # the physics stack must follow the moving ball, not the bright static
    on_ball = sum(1 for x in xs if abs(x - 1200.0) > 50.0)
    assert on_ball >= 0.8 * len(xs)


def test_select_rejects_wrong_schema(tmp_path):
    det = tmp_path / "detections.json"
    det.write_text(json.dumps({"schema": "nope", "frames": {}}))
    poly = tmp_path / "field.json"
    poly.write_text(json.dumps({"polygon": POLY}))
    cfg = BallSelectStepConfig(select_model_path="x.npz")
    with pytest.raises(RuntimeError, match="candidates/2"):
        _run_selection(
            _read_candidates(str(det)), str(poly), str(tmp_path / "t.json"), cfg
        )


def test_select_requires_valid_homography(tmp_path):
    det = tmp_path / "detections.json"
    _write_candidates(det)
    poly = tmp_path / "field.json"
    poly.write_text(json.dumps({"polygon": [[0, 0], [10, 0], [10, 10], [0, 10]]}))
    net = tmp_path / "sel.npz"
    _write_selector_npz(net, len(FEATURE_NAMES))
    cfg = BallSelectStepConfig(select_model_path=str(net))
    with pytest.raises(RuntimeError, match="homography"):
        _run_selection(
            _read_candidates(str(det)), str(poly), str(tmp_path / "t.json"), cfg
        )


def test_step_registered():
    import video_grouper.pipeline.register_steps  # noqa: F401

    assert "ball_select" in _STEP_REGISTRY
    assert "track" not in _STEP_REGISTRY


def test_select_reads_what_detect_writes(tmp_path, monkeypatch):
    """Contract: the artifact ball_detect's own writer produces is accepted by
    ball_select (the two schemas drifted apart once; this pins them together)."""
    from video_grouper.pipeline.steps import ball_detect

    n, stride = 25, 4
    cands = {
        i * stride: [(400.0 + 15.0 * i, 700.0, 0.5, 6.0), (1200.0, 650.0, 0.9, 9.0)]
        for i in range(n)
    }
    info = {
        "src_w": 1920,
        "src_h": 1080,
        "fps": 20.0,
        "n_frames": n * stride,
        "timing": {"fps_assumed": False, "frames_with_estimated_time": 0},
    }
    monkeypatch.setattr(
        ball_detect, "detect_video_candidates", lambda *a, **k: (cands, info)
    )
    det = tmp_path / "detections.json"
    ball_detect._run_detection_with_session(
        "game.mp4",
        str(det),
        object(),
        np.asarray(POLY, float),
        ball_detect.BallDetectStepConfig(
            model_path="m.onnx", detect_frame_interval=stride
        ),
    )
    poly = tmp_path / "field.json"
    poly.write_text(json.dumps({"polygon": POLY}))
    net = tmp_path / "sel.npz"
    _write_selector_npz(net, len(FEATURE_NAMES))
    out = tmp_path / "trajectory.json"
    cfg = BallSelectStepConfig(select_model_path=str(net))
    assert _run_selection(_read_candidates(str(det)), str(poly), str(out), cfg) > 0


# --- where the selector comes from ------------------------------------------


def _selector_bytes(tmp_path):
    p = tmp_path / "shipped.npz"
    _write_selector_npz(p, len(FEATURE_NAMES))
    data = p.read_bytes()
    p.unlink()
    return data


def _select_setup(tmp_path, model=None):
    from video_grouper.pipeline.manifest import PipelineManifest

    det = tmp_path / "detections.json"
    _write_candidates(det, schema="candidates/2")
    if model is not None:
        art = json.loads(det.read_text())
        art["model"] = model
        det.write_text(json.dumps(art))
    poly = tmp_path / "field.json"
    poly.write_text(json.dumps({"polygon": POLY}))
    manifest = PipelineManifest.load_or_init(
        tmp_path, str(tmp_path / "game.mp4"), str(tmp_path / "out.mp4")
    )
    manifest.put("detections_path", str(det))
    manifest.put("field_polygon_path", str(poly))
    return manifest


def _ctx(tmp_path, **kw):
    from video_grouper.pipeline.base import StepContext

    return StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path, **kw)


def _step(cfg=None):
    import video_grouper.pipeline.register_steps  # noqa: F401
    from video_grouper.pipeline import create_step

    return create_step("ball_select", cfg or {})


LICENSED = {
    "source": "licensed",
    "key": "k",
    "version": "0.9.0",
    "channel": None,
    "pipeline_version": None,
}


class _Meta:
    def __init__(self, m):
        self.custom_metadata_map = m


class _Session:
    def __init__(self, meta):
        self._meta = meta

    def get_modelmeta(self):
        return _Meta(self._meta)


def _shipped_session(data):
    import base64

    from video_grouper.pipeline.steps.licensed_model import SELECTOR_META_KEY

    return _Session({SELECTOR_META_KEY: base64.b64encode(data).decode()})


@pytest.mark.asyncio
async def test_select_uses_the_selector_detect_kept_in_memory(tmp_path, monkeypatch):
    import threading

    loop_thread = threading.get_ident()
    reads = []
    load = json.load

    def observe_read(file):
        if file.name == str(tmp_path / "detections.json"):
            reads.append(threading.get_ident())
        return load(file)

    manifest = _select_setup(tmp_path, LICENSED)
    ctx = _ctx(tmp_path, model_payloads={"k@0.9.0": _selector_bytes(tmp_path)})
    monkeypatch.setattr(json, "load", observe_read)
    assert await _step().run(manifest, ctx) is True
    assert len(reads) == 1 and reads[0] != loop_thread
    assert (tmp_path / "trajectory.json").exists()
    assert not list(tmp_path.glob("*.npz"))


@pytest.mark.asyncio
async def test_select_relicenses_the_same_version_on_restart(tmp_path, monkeypatch):
    """Restarted from ball_select (nothing in memory): the same model version is
    licensed again and its selector read from memory."""
    from unittest.mock import MagicMock

    from video_grouper.pipeline.steps import ball_select

    data = _selector_bytes(tmp_path)
    calls = []

    def fake_acquire(step, key, channel, pv, ctx):
        calls.append(key)
        return MagicMock(session=_shipped_session(data), version="0.9.0")

    monkeypatch.setattr(ball_select, "acquire_licensed_model", fake_acquire)
    manifest = _select_setup(tmp_path, LICENSED)
    assert await _step().run(manifest, _ctx(tmp_path)) is True
    assert calls == ["k"]
    assert not list(tmp_path.glob("*.npz"))


@pytest.mark.asyncio
async def test_select_refuses_a_newer_model_version_than_detect_used(
    tmp_path, monkeypatch
):
    from unittest.mock import MagicMock

    from video_grouper.pipeline.steps import ball_select

    data = _selector_bytes(tmp_path)
    monkeypatch.setattr(
        ball_select,
        "acquire_licensed_model",
        lambda *a: MagicMock(session=_shipped_session(data), version="0.10.0"),
    )
    manifest = _select_setup(tmp_path, LICENSED)
    with pytest.raises(RuntimeError, match="again from ball_detect"):
        await _step().run(manifest, _ctx(tmp_path))


@pytest.mark.asyncio
async def test_select_reads_the_selector_inside_a_local_model(tmp_path, monkeypatch):
    from video_grouper.pipeline.steps import ball_select

    data = _selector_bytes(tmp_path)
    from hashlib import sha256

    seen = []

    def fake_from_file(path):
        seen.append(path)
        return data

    monkeypatch.setattr(ball_select, "_selector_from_model_file", fake_from_file)
    manifest = _select_setup(
        tmp_path,
        {
            "source": "path",
            "path": "m.onnx",
            "selector_sha256": sha256(data).hexdigest(),
        },
    )
    assert await _step().run(manifest, _ctx(tmp_path)) is True
    assert seen == ["m.onnx"]


@pytest.mark.asyncio
async def test_select_local_selector_path_wins(tmp_path, monkeypatch):
    from video_grouper.pipeline.steps import ball_select

    def boom(*a, **k):
        raise AssertionError("must not look for a shipped selector")

    monkeypatch.setattr(ball_select, "acquire_licensed_model", boom)
    net = tmp_path / "mine.npz"
    _write_selector_npz(net, len(FEATURE_NAMES))
    manifest = _select_setup(tmp_path, LICENSED)
    step = _step({"select_model_path": str(net)})
    assert await step.run(manifest, _ctx(tmp_path)) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        None,
        {**LICENSED, "has_selector": False},
        {"source": "path", "path": "box.onnx", "selector_sha256": None},
    ],
)
async def test_select_without_any_selector_uses_heuristic(
    tmp_path, monkeypatch, caplog, model
):
    from video_grouper.pipeline.steps import ball_select

    def unexpected_open(path):
        pytest.fail("Selector absence was already recorded")

    monkeypatch.setattr(ball_select, "_selector_from_model_file", unexpected_open)
    manifest = _select_setup(tmp_path, model)
    caplog.set_level("INFO", logger=ball_select.__name__)
    assert await _step().run(manifest, _ctx(tmp_path))
    assert "in-field score heuristic" in caplog.text
    assert json.loads((tmp_path / "trajectory.json").read_text())[0] == [1200, 650]


def test_heuristic_scores_continuity_and_no_ball(tmp_path):
    det = tmp_path / "detections.json"
    det.write_text(
        json.dumps(
            {
                "schema": "candidates/2",
                "src_w": 1000,
                "frames": {
                    "0": [[10, 10, 0.70, None], [80, 50, 0.6, 4], [110, 60, 0.99, 4]],
                    "2": [[20, 10, 0.70, 4], [80, 50, 0.75, 4]],
                    "4": [[22, 10, 0.19, 4], [110, 50, 0.9, 4]],
                    "6": [[22, 10, 0.70, 4], [80, 50, 0.75, 4]],
                    "8": [[22, 10, 0.95, 4], [82, 50, 0.75, 4]],
                    "36": [[24, 10, 0.70, 4], [80, 50, 0.75, 4]],
                    "38": [],
                },
            }
        )
    )
    poly = tmp_path / "field.json"
    poly.write_text(json.dumps({"polygon": [[0, 0], [100, 0], [100, 100], [0, 100]]}))
    out = tmp_path / "trajectory.json"
    _run_selection(
        _read_candidates(str(det)), str(poly), str(out), BallSelectStepConfig()
    )
    traj = json.loads(out.read_text())
    assert traj[:9] == [
        [10, 10],
        [15, 10],
        [20, 10],
        None,
        None,
        None,
        [80, 50],
        [51, 30],
        [22, 10],
    ]
    assert traj[9:36] == [None] * 27
    assert traj[36:] == [[80, 50], None, None]


@pytest.mark.parametrize("use_size", [False, True])
def test_blob_size_reaches_the_selector_only_when_enabled(
    tmp_path, monkeypatch, use_size
):
    """The selector was validated with size unknown: by default the candidates/2
    sizes must not reach its features (or the tracker)."""
    from video_grouper.pipeline.steps import ball_select

    seen = []
    real = ball_select.build_features

    def spy(frames, geom, **kw):
        seen.extend(c.size_px for fr in frames for c in fr)
        return real(frames, geom, **kw)

    monkeypatch.setattr(ball_select, "build_features", spy)
    det = tmp_path / "detections.json"
    _write_candidates(det, schema="candidates/2")
    poly = tmp_path / "field.json"
    poly.write_text(json.dumps({"polygon": POLY}))
    net = tmp_path / "sel.npz"
    _write_selector_npz(net, len(FEATURE_NAMES))
    cfg = BallSelectStepConfig(
        select_model_path=str(net), select_use_blob_size=use_size
    )
    _run_selection(_read_candidates(str(det)), str(poly), str(tmp_path / "t.json"), cfg)
    assert seen
    if use_size:
        assert all(s is not None for s in seen)
    else:
        assert all(s is None for s in seen)
    assert BallSelectStepConfig().select_use_blob_size is False


@pytest.mark.asyncio
async def test_local_selector_from_detection_survives_file_replacement(
    tmp_path, monkeypatch
):
    from video_grouper.pipeline.steps import ball_detect, ball_select

    data = _selector_bytes(tmp_path)
    monkeypatch.setattr(
        ball_detect, "create_session", lambda *args, **kwargs: _shipped_session(data)
    )
    ctx = _ctx(tmp_path)
    path = tmp_path / "local.onnx"
    _, model = await ball_detect.BallDetectStep(
        ball_detect.BallDetectStepConfig(model_path=str(path))
    )._open_model(ctx)
    manifest = _select_setup(tmp_path, model)
    monkeypatch.setattr(
        ball_select, "_selector_from_model_file", lambda path: b"replacement"
    )
    assert await _step().run(manifest, ctx)
    with pytest.raises(RuntimeError, match="selector changed"):
        await _step().run(manifest, _ctx(tmp_path))

    def missing(path):
        raise FileNotFoundError(path)

    monkeypatch.setattr(ball_select, "_selector_from_model_file", missing)
    with pytest.raises(RuntimeError, match="cannot reopen"):
        await _step().run(manifest, _ctx(tmp_path))


@pytest.mark.asyncio
async def test_legacy_local_model_requires_explicit_selector_or_redetection(tmp_path):
    manifest = _select_setup(tmp_path, {"source": "path", "path": "m.onnx"})
    with pytest.raises(RuntimeError, match="ball_detect or set select_model_path"):
        await _step().run(manifest, _ctx(tmp_path))


@pytest.mark.asyncio
async def test_embedded_selector_with_all_empty_samples(tmp_path):
    manifest = _select_setup(tmp_path, LICENSED)
    path = tmp_path / "detections.json"
    art = json.loads(path.read_text())
    art.update(frames={"0": [], "4": [], "8": []}, n_frames=11)
    path.write_text(json.dumps(art))
    ctx = _ctx(tmp_path, model_payloads={"k@0.9.0": _selector_bytes(tmp_path)})
    assert await _step().run(manifest, ctx)
    assert json.loads((tmp_path / "trajectory.json").read_text()) == [None] * 11
