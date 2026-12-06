"""below_normal_priority: lowered for the block, restored by the last holder."""

import asyncio
import sys
import threading
from pathlib import Path

import pytest
from pydantic import BaseModel

from video_grouper.pipeline import register_step
from video_grouper.pipeline.base import PipelineStep, StepContext, StepSpec
from video_grouper.pipeline.runner import PipelineRunner
from video_grouper.utils import process_priority
from video_grouper.utils.process_priority import (
    BELOW_NORMAL_PRIORITY_CLASS,
    below_normal_priority,
)

NORMAL = 0x20


@pytest.fixture
def fake_priority(monkeypatch):
    """A process priority the test owns; every change is recorded."""
    state = {"value": NORMAL, "sets": []}

    def set_(value):
        state["sets"].append(value)
        state["value"] = value

    monkeypatch.setattr(process_priority, "SUPPORTED", True)
    monkeypatch.setattr(process_priority, "_get", lambda: state["value"])
    monkeypatch.setattr(process_priority, "_set", set_)
    monkeypatch.setattr(process_priority, "_holders", 0)
    monkeypatch.setattr(process_priority, "_restore_to", None)
    return state


def test_lowered_for_the_block_and_restored(fake_priority, caplog):
    caplog.set_level("INFO", logger=process_priority.__name__)
    with below_normal_priority("detect"):
        assert fake_priority["value"] == BELOW_NORMAL_PRIORITY_CLASS
    assert fake_priority["value"] == NORMAL
    assert fake_priority["sets"] == [BELOW_NORMAL_PRIORITY_CLASS, NORMAL]
    assert sum("below-normal" in r.message for r in caplog.records) == 1


def test_restored_after_an_exception(fake_priority):
    with pytest.raises(ValueError):
        with below_normal_priority("detect"):
            raise ValueError("step failed")
    assert fake_priority["value"] == NORMAL


@pytest.mark.asyncio
async def test_restored_after_a_cancellation(fake_priority):
    entered = asyncio.Event()

    async def step():
        with below_normal_priority("detect"):
            entered.set()
            await asyncio.sleep(60)

    task = asyncio.create_task(step())
    await entered.wait()
    assert fake_priority["value"] == BELOW_NORMAL_PRIORITY_CLASS
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert fake_priority["value"] == NORMAL


def test_overlapping_holders_restore_only_when_the_last_ends(fake_priority):
    first_in, second_in, first_out = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    seen = {}

    def first():
        with below_normal_priority("first"):
            first_in.set()
            second_in.wait(5)
        first_out.set()

    def second():
        first_in.wait(5)
        with below_normal_priority("second"):
            second_in.set()
            first_out.wait(5)
            seen["after_first_left"] = fake_priority["value"]

    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert seen["after_first_left"] == BELOW_NORMAL_PRIORITY_CLASS
    assert fake_priority["value"] == NORMAL
    assert fake_priority["sets"] == [BELOW_NORMAL_PRIORITY_CLASS, NORMAL]


def test_a_process_already_below_normal_is_left_alone(fake_priority):
    fake_priority["value"] = BELOW_NORMAL_PRIORITY_CLASS
    with below_normal_priority("detect"):
        pass
    assert fake_priority["sets"] == []


def test_unsupported_platform_changes_nothing(monkeypatch):
    def refuse(*args):
        raise AssertionError("no priority change off Windows")

    monkeypatch.setattr(process_priority, "SUPPORTED", False)
    monkeypatch.setattr(process_priority, "_get", refuse)
    monkeypatch.setattr(process_priority, "_set", refuse)
    with below_normal_priority("detect"):
        pass


@pytest.mark.skipif(sys.platform != "win32", reason="Windows priority classes")
def test_real_process_priority_round_trip():
    """The real Win32 calls: lowered inside, the original class back after."""
    before = process_priority._get()
    with below_normal_priority("detect"):
        assert process_priority._get() == BELOW_NORMAL_PRIORITY_CLASS
    assert process_priority._get() == before


class _Cfg(BaseModel):
    pass


_SEEN: dict = {}


class _PriorityProbe(PipelineStep):
    name = "t_priority_probe"
    config_model = _Cfg
    produces = ("output_path",)
    runtime = "service"

    async def run(self, manifest, ctx):
        _SEEN["during"] = process_priority._get()
        if _SEEN.get("fail"):
            raise RuntimeError("step failed")
        Path(manifest.get("output_path")).write_text("out")
        return True


register_step(_PriorityProbe.name, _PriorityProbe, _Cfg)


async def _run_pipeline(tmp_path, step_priority):
    ctx = StepContext(group_dir=tmp_path, team_name=None, storage_path=tmp_path)
    runner = PipelineRunner(
        [StepSpec(step_id="probe", type=_PriorityProbe.name, config={})],
        step_priority=step_priority,
    )
    return await runner.run(str(tmp_path / "game.mp4"), str(tmp_path / "out.mp4"), ctx)


@pytest.fixture(autouse=True)
def _reset_seen():
    _SEEN.clear()


@pytest.mark.asyncio
async def test_pipeline_below_normal_holds_only_while_the_step_runs(
    tmp_path, fake_priority
):
    result = await _run_pipeline(tmp_path, "below_normal")
    assert result.ok
    assert _SEEN["during"] == BELOW_NORMAL_PRIORITY_CLASS
    assert fake_priority["value"] == NORMAL


@pytest.mark.asyncio
async def test_pipeline_restores_priority_when_a_step_fails(tmp_path, fake_priority):
    _SEEN["fail"] = True
    result = await _run_pipeline(tmp_path, "below_normal")
    assert not result.ok
    assert _SEEN["during"] == BELOW_NORMAL_PRIORITY_CLASS
    assert fake_priority["value"] == NORMAL


@pytest.mark.asyncio
async def test_pipeline_default_priority_changes_nothing(tmp_path, fake_priority):
    result = await _run_pipeline(tmp_path, "normal")
    assert result.ok
    assert _SEEN["during"] == NORMAL
    assert fake_priority["sets"] == []


def test_step_priority_config_defaults_normal_and_saves_only_when_set(tmp_path):
    from pydantic import ValidationError

    from video_grouper.pipeline.config import PipelineConfig
    from video_grouper.utils.config import (
        Config,
        StorageConfig,
        load_config,
        save_config,
    )

    assert PipelineConfig().step_priority == "normal"
    assert PipelineConfig(step_priority="below_normal").step_priority == "below_normal"
    with pytest.raises(ValidationError):
        PipelineConfig(step_priority="idle")

    path = tmp_path / "config.ini"
    config = Config(storage=StorageConfig(path=str(tmp_path)))
    save_config(config, path)
    import configparser

    saved = configparser.ConfigParser()
    saved.read(path, encoding="utf-8")
    assert "step_priority" not in saved["PIPELINE"]
    config.pipeline.step_priority = "below_normal"
    save_config(config, path)
    saved.read(path, encoding="utf-8")
    assert saved["PIPELINE"]["step_priority"] == "below_normal"
    assert load_config(path).pipeline.step_priority == "below_normal"
