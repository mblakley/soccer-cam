"""What someone says about the field of a recording in Team Tech Tools."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from video_grouper.integrations.work import REPROCESS
from video_grouper.integrations.work.base import WorkItem
from video_grouper.integrations.work.fake import FakeWorkSource
from video_grouper.pipeline import field_setup
from video_grouper.pipeline.base import StepSpec
from video_grouper.pipeline.config import PipelineConfig, PipelineStepSpec
from video_grouper.pipeline.presets import get_preset
from video_grouper.pipeline.reprocess import (
    apply_overrides,
    make_video_again,
    read_reprocess_request,
)
from video_grouper.task_processors.device_link_processor import DeviceLinkProcessor
from video_grouper.task_processors.reprocess_request_processor import (
    ReprocessRequestProcessor,
)
from video_grouper.task_processors.tasks.ttt.reprocess_request_task import (
    ReprocessRequestTask,
)
from video_grouper.task_processors.ttt_poller import TTTPoller
from video_grouper.utils.config import Config, StorageConfig
from video_grouper.video_grouper_app import SoccerCamApp

GROUP = "2099.05.02-10.00.00"
SIZE = {"kind": "9v9", "length": 75, "width": 50, "unit": "yards", "remember": False}
IN_METERS = {"length": 68.58, "width": 45.72, "source": "given"}


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real files: this is about what is saved where."""
    yield


def _recording(storage: Path, status: str = "complete") -> Path:
    group = storage / GROUP
    group.mkdir()
    (group / "state.json").write_text(json.dumps({"status": status, "files": {}}))
    (group / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Hawks\nopponent_team_name = Falcons\n"
        "location = Home\nstart_time_offset = 00:00:00\n"
    )
    return group


def _status(group: Path) -> str:
    return json.loads((group / "state.json").read_text("utf-8"))["status"]


def _row(said: dict, **more) -> dict:
    return {
        "id": "ask",
        "kind": "field_setup",
        "status": "claimed",
        "recording_id": "rec",
        "requested_by": "someone",
        "phases": said,
        "cancel_requested": False,
    } | more


async def _take(storage: Path, said: dict, **more) -> FakeWorkSource:
    row = _row(said, **more)
    work = FakeWorkSource(
        claims={"ask": row},
        details={"ask": {"recording": {"id": "rec", "file_group": GROUP}}},
    )
    processor = ReprocessRequestProcessor(str(storage), MagicMock(), work)
    await processor.process_item(
        ReprocessRequestTask(ttt_id="ask", payload=row | {"status": "pending"})
    )
    return work


@pytest.mark.asyncio
async def test_a_size_is_kept_and_the_video_made_again(tmp_path):
    group = _recording(tmp_path)
    work = await _take(tmp_path, {"size": SIZE})
    assert len(work.called("complete")) == 1
    assert field_setup.read_answer(group)["field_size_m"] == IN_METERS
    assert field_setup.remembered_size(tmp_path, "hawks @ home") is None
    assert _status(group) == "pipeline_queued_reprocess"
    request = read_reprocess_request(group)
    assert request and request.replace_upload and request.requested_by == "ttt:someone"


@pytest.mark.asyncio
async def test_taken_again_after_a_lost_answer_it_starts_nothing_new(tmp_path):
    group = _recording(tmp_path)
    await _take(tmp_path, {"size": SIZE | {"remember": True}})
    first = read_reprocess_request(group)
    (group / "state.json").write_text(json.dumps({"status": "complete", "files": {}}))

    work = await _take(tmp_path, {"size": SIZE | {"remember": True}})

    assert len(work.called("complete")) == 1
    assert (_status(group), read_reprocess_request(group)) == ("complete", first)
    assert field_setup.remembered_size(tmp_path, "hawks @ home") == IN_METERS


@pytest.mark.parametrize(
    ("said", "status", "why"),
    [
        ({"size": {"length": 75, "unit": "meters", "width": 3}}, "complete", "Check"),
        ({"size": {"length": 75}}, "complete", "yards, feet or meters"),
        ({"size": {}}, "complete", "choose the kind"),
        ({"size": SIZE}, "archived", "can't be processed anymore"),
        ({"size": SIZE, "other": 1}, "complete", "newer version"),
        ({}, "complete", "newer version"),
    ],
)
@pytest.mark.asyncio
async def test_what_cannot_be_used_is_answered_in_words(tmp_path, said, status, why):
    group = _recording(tmp_path, status)
    work = await _take(tmp_path, said)
    (failed,) = work.called("fail")
    assert why in failed.args[0]
    assert work.called("complete") == []
    assert (_status(group), field_setup.read_answer(group)) == (status, {})


@pytest.mark.asyncio
async def test_a_canceled_one_changes_nothing(tmp_path):
    group = _recording(tmp_path)
    work = await _take(tmp_path, {"size": SIZE}, cancel_requested=True)
    assert len(work.called("cancelled")) == 1
    assert field_setup.read_answer(group) == {}


@pytest.mark.parametrize(
    ("kind", "handed_over"), [("field_setup", True), ("restart", False)]
)
@pytest.mark.asyncio
async def test_one_left_in_flight_is_handed_over_again(tmp_path, kind, handed_over):
    row = _row({"size": SIZE}, kind=kind)
    processor = SimpleNamespace(add_work=AsyncMock())
    poller = TTTPoller(
        storage_path=str(tmp_path),
        config=MagicMock(),
        ttt_client=None,
        work=FakeWorkSource(),
        reprocess_request_processor=processor,
    )
    poller._restart_in_flight = AsyncMock()  # type: ignore[method-assign]
    await poller._dispatch(WorkItem(REPROCESS, "ask", row, "claimed"))
    assert processor.add_work.await_count == int(handed_over)


@pytest.mark.asyncio
async def test_a_size_given_before_its_game_is_known_is_remembered_once_it_is(tmp_path):
    group = _recording(tmp_path, status="combined")
    info = (group / "match_info.ini").read_text()
    (group / "match_info.ini").unlink()
    await _take(tmp_path, {"size": SIZE | {"remember": True}})
    spec = StepSpec("ball_select", "ball_select", {"select_clip_framer": True})
    field_setup.with_answer(spec, group, tmp_path)
    assert field_setup.remembered_size(tmp_path, "hawks @ home") is None

    (group / "match_info.ini").write_text(info)
    field_setup.with_answer(spec, group, tmp_path)
    assert field_setup.remembered_size(tmp_path, "hawks @ home") == IN_METERS


def test_stopping_halfway_never_leaves_the_old_video_with_the_new_size(
    tmp_path, monkeypatch
):
    group = _recording(tmp_path)
    monkeypatch.setattr(field_setup, "save_answer", MagicMock(side_effect=OSError))
    with pytest.raises(OSError):
        field_setup.set_size(
            group, tmp_path, IN_METERS, remember=False, requested_by="test"
        )
    assert not field_setup.read_answer(group)
    assert _status(group) == "pipeline_queued_reprocess"


def test_a_new_size_does_not_search_for_the_ball_again(tmp_path):
    """Also in a game made steadier before, whose request would look for it again."""
    group = _recording(tmp_path)
    (group / "reprocess_request.json").write_text(
        json.dumps({"stabilization_strength": "heavy", "skip_detect": False})
    )
    specs = [StepSpec(*row) for row in get_preset("homegrown")]

    def reuses() -> bool:
        request = read_reprocess_request(group)
        assert request is not None
        steps, _ = apply_overrides(specs, request)
        (ball,) = [step for step in steps if step.type == "ball_detect"]
        return ball.config["reuse_raw_detections"]

    assert reuses() is False
    field_setup.set_size(
        group, tmp_path, IN_METERS, remember=False, requested_by="test"
    )
    assert reuses() is True
    make_video_again(group, requested_by="test")
    assert reuses() is False


@pytest.mark.parametrize(("preset", "can"), [("homegrown", True), ("autocam", False)])
def test_the_check_in_says_it_only_when_the_size_is_used(tmp_path, preset, can):
    rows = get_preset(preset)
    config = Config(storage=StorageConfig(path=str(tmp_path)))
    config.pipeline = PipelineConfig(
        enabled=True,
        steps=[row[0] for row in rows],
        step_specs={
            row[0]: PipelineStepSpec(step_id=row[0], type=row[1], config=row[2])
            for row in rows
        },
    )
    link = DeviceLinkProcessor.__new__(DeviceLinkProcessor)
    link.error_tracker = None
    assert link._health().can_set_field_size is None
    SoccerCamApp._take_field_answers(
        SimpleNamespace(config=config, device_link_processor=link)  # type: ignore[arg-type]
    )
    assert link._health().can_set_field_size is (can or None)
    assert link._health().can_set_field_outline is (can or None)
