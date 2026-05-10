"""Tests for the ball-tracking secondary-render feature.

Covers the three pieces wired by the secondary flow:

* ``SecondaryRenderConfig`` parsing from INI-style CSV
* ``BallTrackingSecondaryTask`` execute / state-recording behavior
* ``BallTrackingSecondaryDiscoveryProcessor`` discovery + idempotency

Stages and provider internals are exercised by their own tests; here we
mock ``HomegrownProvider.run`` so the secondary glue is the only thing
under test.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from video_grouper.ball_tracking.config import (
    BallTrackingConfig,
    HomegrownProviderConfig,
    SecondaryModelEntry,
    SecondaryRenderConfig,
)
from video_grouper.task_processors.ball_tracking_secondary_discovery_processor import (
    BallTrackingSecondaryDiscoveryProcessor,
)
from video_grouper.task_processors.tasks.ball_tracking.ball_tracking_secondary_task import (
    BallTrackingSecondaryTask,
)


@pytest.fixture
def sample_group_dir():
    with tempfile.TemporaryDirectory() as temp_dir:
        group = Path(temp_dir) / "2024.06.01-12.00.00"
        group.mkdir()
        yield group


# ---------------------------------------------------------------------------
# SecondaryRenderConfig parsing
# ---------------------------------------------------------------------------


class TestSecondaryConfigParsing:
    def test_default_disabled_no_models(self):
        cfg = SecondaryRenderConfig()
        assert cfg.enabled is False
        assert cfg.models == []

    def test_csv_model_string_parsed(self):
        cfg = SecondaryRenderConfig.model_validate(
            {"enabled": True, "models": "decrypted:/path/a.onnx, native:/path/b.onnx"}
        )
        assert len(cfg.models) == 2
        assert cfg.models[0].label == "decrypted"
        assert cfg.models[0].model_path == "/path/a.onnx"
        assert cfg.models[1].label == "native"
        assert cfg.models[1].model_path == "/path/b.onnx"

    def test_csv_with_windows_path_keeps_drive_letter(self):
        cfg = SecondaryRenderConfig.model_validate(
            {"models": r"decrypted:T:\onnx_models\foo.onnx"}
        )
        assert cfg.models[0].model_path == r"T:\onnx_models\foo.onnx"

    def test_default_stages_skip_stitch_correct(self):
        cfg = SecondaryRenderConfig()
        assert cfg.enabled_stages == ["detect", "track", "render"]

    def test_csv_stages(self):
        cfg = SecondaryRenderConfig.model_validate({"stages": "detect, track, render"})
        assert cfg.enabled_stages == ["detect", "track", "render"]

    def test_attached_to_ball_tracking_config(self):
        cfg = BallTrackingConfig.model_validate(
            {
                "SECONDARY": {
                    "enabled": True,
                    "models": [{"label": "x", "model_path": "/m.onnx"}],
                }
            }
        )
        assert cfg.secondary.enabled is True
        assert cfg.secondary.models[0].label == "x"


# ---------------------------------------------------------------------------
# BallTrackingSecondaryTask
# ---------------------------------------------------------------------------


class TestSecondaryTaskFields:
    def test_serialize_round_trip(self, sample_group_dir):
        task = BallTrackingSecondaryTask(
            group_dir=sample_group_dir,
            input_path="/x/in-raw.mp4",
            output_path="/x/in_secondary_native.mp4",
            provider_config={"model_path": "/m.onnx", "enabled_stages": ["detect"]},
            label="native",
            model_path="/m.onnx",
            team_name="flash",
            storage_path=str(sample_group_dir.parent),
        )
        data = task.serialize()
        restored = BallTrackingSecondaryTask.deserialize(data)
        assert restored == task
        assert restored.label == "native"
        assert restored.model_path == "/m.onnx"
        assert restored.provider_name == "homegrown"
        assert data["task_type"] == "ball_tracking_secondary"

    def test_item_path_includes_label(self, sample_group_dir):
        task = BallTrackingSecondaryTask(
            group_dir=sample_group_dir,
            input_path="/x/in-raw.mp4",
            output_path="/x/in_secondary_a.mp4",
            provider_config={},
            label="a",
            model_path="/m.onnx",
        )
        assert task.get_item_path() == f"{sample_group_dir}::a"


class TestSecondaryTaskExecute:
    @pytest.mark.asyncio
    async def test_records_done_on_success(self, sample_group_dir):
        input_path = sample_group_dir / "in-raw.mp4"
        input_path.write_bytes(b"\x00" * 20_000)

        task = BallTrackingSecondaryTask(
            group_dir=sample_group_dir,
            input_path=str(input_path),
            output_path=str(sample_group_dir / "in_secondary_native.mp4"),
            provider_config=HomegrownProviderConfig(
                model_path="/m.onnx", enabled_stages=["detect"]
            ).model_dump(),
            label="native",
            model_path="/m.onnx",
        )

        with (
            patch.object(
                BallTrackingSecondaryTask,
                "_validate_video_file",
                return_value=True,
            ),
            patch(
                "video_grouper.ball_tracking.providers.homegrown.HomegrownProvider.run",
                new=AsyncMock(return_value=True),
            ) as mock_run,
        ):
            ok = await task.execute()

        assert ok is True
        # extra_artifacts seeded with per-pass JSON paths
        kwargs = mock_run.await_args.kwargs
        extra = kwargs["extra_artifacts"]
        assert extra["detections_path"].endswith(
            str(Path("secondary/native/detections.json"))
        ) or extra["detections_path"].endswith("secondary\\native\\detections.json")
        assert extra["trajectory_path"].endswith("trajectory.json")
        # state.json gets a record under secondary_runs[label]
        state = json.loads((sample_group_dir / "state.json").read_text())
        assert state["secondary_runs"]["native"]["status"] == "done"
        assert state["secondary_runs"]["native"]["model_path"] == "/m.onnx"

    @pytest.mark.asyncio
    async def test_records_failed_when_provider_returns_false(self, sample_group_dir):
        input_path = sample_group_dir / "in-raw.mp4"
        input_path.write_bytes(b"\x00" * 20_000)

        task = BallTrackingSecondaryTask(
            group_dir=sample_group_dir,
            input_path=str(input_path),
            output_path=str(sample_group_dir / "in_secondary_native.mp4"),
            provider_config=HomegrownProviderConfig(
                model_path="/m.onnx", enabled_stages=["detect"]
            ).model_dump(),
            label="native",
            model_path="/m.onnx",
        )

        with (
            patch.object(
                BallTrackingSecondaryTask,
                "_validate_video_file",
                return_value=True,
            ),
            patch(
                "video_grouper.ball_tracking.providers.homegrown.HomegrownProvider.run",
                new=AsyncMock(return_value=False),
            ),
        ):
            ok = await task.execute()

        assert ok is False
        state = json.loads((sample_group_dir / "state.json").read_text())
        assert state["secondary_runs"]["native"]["status"] == "failed"

    @pytest.mark.asyncio
    async def test_records_failed_when_provider_raises(self, sample_group_dir):
        input_path = sample_group_dir / "in-raw.mp4"
        input_path.write_bytes(b"\x00" * 20_000)

        task = BallTrackingSecondaryTask(
            group_dir=sample_group_dir,
            input_path=str(input_path),
            output_path=str(sample_group_dir / "in_secondary_native.mp4"),
            provider_config=HomegrownProviderConfig(
                model_path="/m.onnx", enabled_stages=["detect"]
            ).model_dump(),
            label="native",
            model_path="/m.onnx",
        )

        with (
            patch.object(
                BallTrackingSecondaryTask,
                "_validate_video_file",
                return_value=True,
            ),
            patch(
                "video_grouper.ball_tracking.providers.homegrown.HomegrownProvider.run",
                new=AsyncMock(side_effect=RuntimeError("boom")),
            ),
        ):
            ok = await task.execute()

        assert ok is False
        state = json.loads((sample_group_dir / "state.json").read_text())
        assert state["secondary_runs"]["native"]["status"] == "failed"
        assert "boom" in state["secondary_runs"]["native"]["error"]


# ---------------------------------------------------------------------------
# BallTrackingSecondaryDiscoveryProcessor
# ---------------------------------------------------------------------------


def _stub_config(secondary_models: list[SecondaryModelEntry], enabled: bool = True):
    """Bare minimum config object exposing the fields the processor reads."""
    cfg = MagicMock()
    cfg.ball_tracking.secondary = SecondaryRenderConfig(
        enabled=enabled, models=secondary_models
    )
    cfg.ball_tracking.homegrown = HomegrownProviderConfig(
        model_path="/primary.onnx",
        enabled_stages=["detect", "track", "render"],
    )
    cfg.ttt = MagicMock(enabled=False)
    return cfg


def _stage_completed_group(storage_dir: Path, name: str, raw_size: int = 20_000):
    group = storage_dir / name
    sub = group / "2024.06.01 - flash vs heat (home)"
    sub.mkdir(parents=True)
    raw = sub / "flash-heat-home-06-01-2024-raw.mp4"
    raw.write_bytes(b"\x00" * raw_size)
    state = {"status": "ball_tracking_complete"}
    (group / "state.json").write_text(json.dumps(state))
    return group, raw


@pytest.mark.asyncio
async def test_discovery_disabled_when_no_models():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _stub_config(secondary_models=[], enabled=True)
        proc = BallTrackingSecondaryDiscoveryProcessor(
            storage_path=tmp,
            config=cfg,
            ball_tracking_processor=MagicMock(add_work=AsyncMock()),
        )
        await proc.discover_work()
        proc.ball_tracking_processor.add_work.assert_not_awaited()


@pytest.mark.asyncio
async def test_discovery_disabled_when_flag_off():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _stub_config(
            secondary_models=[SecondaryModelEntry(label="a", model_path="/a.onnx")],
            enabled=False,
        )
        proc = BallTrackingSecondaryDiscoveryProcessor(
            storage_path=tmp,
            config=cfg,
            ball_tracking_processor=MagicMock(add_work=AsyncMock()),
        )
        await proc.discover_work()
        proc.ball_tracking_processor.add_work.assert_not_awaited()


@pytest.mark.asyncio
async def test_discovery_enqueues_one_task_per_model():
    with tempfile.TemporaryDirectory() as tmp:
        storage = Path(tmp)
        _stage_completed_group(storage, "2024.06.01-12.00.00")

        cfg = _stub_config(
            secondary_models=[
                SecondaryModelEntry(label="decrypted", model_path="/a.onnx"),
                SecondaryModelEntry(label="native", model_path="/b.onnx"),
            ]
        )
        bt_proc = MagicMock(add_work=AsyncMock())
        proc = BallTrackingSecondaryDiscoveryProcessor(
            storage_path=str(storage),
            config=cfg,
            ball_tracking_processor=bt_proc,
        )
        await proc.discover_work()

        assert bt_proc.add_work.await_count == 2
        labels = sorted(call.args[0].label for call in bt_proc.add_work.await_args_list)
        assert labels == ["decrypted", "native"]
        # output paths follow the <base>_secondary_<label>.mp4 convention
        outputs = sorted(
            call.args[0].output_path for call in bt_proc.add_work.await_args_list
        )
        assert all("_secondary_" in p and p.endswith(".mp4") for p in outputs)


@pytest.mark.asyncio
async def test_discovery_skips_already_done_labels():
    with tempfile.TemporaryDirectory() as tmp:
        storage = Path(tmp)
        group, _ = _stage_completed_group(storage, "2024.06.01-12.00.00")
        # Pretend "decrypted" already finished; only "native" should enqueue.
        state = json.loads((group / "state.json").read_text())
        state["secondary_runs"] = {"decrypted": {"status": "done", "output": "x"}}
        (group / "state.json").write_text(json.dumps(state))

        cfg = _stub_config(
            secondary_models=[
                SecondaryModelEntry(label="decrypted", model_path="/a.onnx"),
                SecondaryModelEntry(label="native", model_path="/b.onnx"),
            ]
        )
        bt_proc = MagicMock(add_work=AsyncMock())
        proc = BallTrackingSecondaryDiscoveryProcessor(
            storage_path=str(storage),
            config=cfg,
            ball_tracking_processor=bt_proc,
        )
        await proc.discover_work()

        assert bt_proc.add_work.await_count == 1
        assert bt_proc.add_work.await_args.args[0].label == "native"


@pytest.mark.asyncio
async def test_discovery_retries_failed_labels():
    """A previously-failed pass should be re-enqueued so the user can pick
    up after a transient error (a model file that wasn't on disk yet, etc.)."""
    with tempfile.TemporaryDirectory() as tmp:
        storage = Path(tmp)
        group, _ = _stage_completed_group(storage, "2024.06.01-12.00.00")
        state = json.loads((group / "state.json").read_text())
        state["secondary_runs"] = {"native": {"status": "failed"}}
        (group / "state.json").write_text(json.dumps(state))

        cfg = _stub_config(
            secondary_models=[SecondaryModelEntry(label="native", model_path="/b.onnx")]
        )
        bt_proc = MagicMock(add_work=AsyncMock())
        proc = BallTrackingSecondaryDiscoveryProcessor(
            storage_path=str(storage),
            config=cfg,
            ball_tracking_processor=bt_proc,
        )
        await proc.discover_work()
        assert bt_proc.add_work.await_count == 1


@pytest.mark.asyncio
async def test_discovery_skips_groups_not_in_complete_state():
    with tempfile.TemporaryDirectory() as tmp:
        storage = Path(tmp)
        group, _ = _stage_completed_group(storage, "2024.06.01-12.00.00")
        # Roll the group back to "trimmed" — secondary should NOT enqueue
        state = {"status": "trimmed"}
        (group / "state.json").write_text(json.dumps(state))

        cfg = _stub_config(
            secondary_models=[SecondaryModelEntry(label="native", model_path="/b.onnx")]
        )
        bt_proc = MagicMock(add_work=AsyncMock())
        proc = BallTrackingSecondaryDiscoveryProcessor(
            storage_path=str(storage),
            config=cfg,
            ball_tracking_processor=bt_proc,
        )
        await proc.discover_work()
        bt_proc.add_work.assert_not_awaited()


def test_per_pass_config_overrides_model_path_and_clears_model_key():
    """Even if the primary homegrown config used a model_key (TTT-licensed
    flow), the secondary pass should use the plaintext model_path branch."""
    homegrown = HomegrownProviderConfig(
        model_key="video.ball_detection",
        enabled_stages=["stitch_correct", "detect", "track", "render"],
        device="cuda:1",
        detect_confidence=0.5,
    )
    sec = SecondaryRenderConfig(
        enabled=True,
        models=[SecondaryModelEntry(label="x", model_path="/m.onnx")],
        device="cpu",
    )
    derived = BallTrackingSecondaryDiscoveryProcessor._build_per_pass_config(
        homegrown, sec, "/m.onnx"
    )
    assert derived["model_path"] == "/m.onnx"
    assert derived["model_key"] is None
    assert derived["enabled_stages"] == ["detect", "track", "render"]
    assert derived["device"] == "cpu"  # secondary override wins
    assert derived["detect_confidence"] == 0.5  # primary config preserved


def test_per_pass_config_inherits_device_when_secondary_omits():
    homegrown = HomegrownProviderConfig(model_path="/p.onnx", device="cuda:0")
    sec = SecondaryRenderConfig(enabled=True, models=[])  # no device override
    derived = BallTrackingSecondaryDiscoveryProcessor._build_per_pass_config(
        homegrown, sec, "/m.onnx"
    )
    assert derived["device"] == "cuda:0"


def test_pass_output_naming():
    out = BallTrackingSecondaryDiscoveryProcessor._derive_pass_output(
        "/storage/group/sub/flash-heat-home-06-01-2024-raw.mp4", "decrypted"
    )
    assert out.endswith("flash-heat-home-06-01-2024_secondary_decrypted.mp4")


# ---------------------------------------------------------------------------
# Stage path-honoring (detect / track)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_detect_stage_writes_to_preset_detections_path(tmp_path):
    from video_grouper.ball_tracking.providers.homegrown.stages.detect import (
        DetectStage,
    )
    from video_grouper.ball_tracking.base import ProviderContext

    cfg = HomegrownProviderConfig(model_path="/m.onnx")
    stage = DetectStage(cfg)
    target = tmp_path / "secondary" / "x" / "detections.json"
    artifacts = {
        "input_path": str(tmp_path / "in.mp4"),
        "detections_path": str(target),
    }

    captured = {}

    def fake_run(video_path, output_json_path, *args, **kwargs):
        captured["output_json_path"] = output_json_path
        Path(output_json_path).write_text("[]")
        return 0

    ctx = ProviderContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)

    with patch(
        "video_grouper.ball_tracking.providers.homegrown.stages.detect."
        "_run_detection_from_path",
        side_effect=fake_run,
    ):
        result = await stage.run(artifacts, ctx)

    assert captured["output_json_path"] == str(target)
    assert result["detections_path"] == str(target)
    assert target.exists()


@pytest.mark.asyncio
async def test_track_stage_writes_to_preset_trajectory_path(tmp_path):
    from video_grouper.ball_tracking.providers.homegrown.stages.track import (
        TrackStage,
    )
    from video_grouper.ball_tracking.base import ProviderContext

    cfg = HomegrownProviderConfig(model_path="/m.onnx")
    stage = TrackStage(cfg)
    detections_src = tmp_path / "src_detections.json"
    detections_src.write_text("[]")
    target = tmp_path / "secondary" / "x" / "trajectory.json"
    artifacts = {
        "input_path": str(tmp_path / "in.mp4"),
        "detections_path": str(detections_src),
        "trajectory_path": str(target),
    }
    ctx = ProviderContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)
    result = await stage.run(artifacts, ctx)
    assert result["trajectory_path"] == str(target)
    assert target.exists()
