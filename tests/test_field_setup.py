"""The size of the field: never waited for, given by a person at any time, and kept."""

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from video_grouper import pipeline
from video_grouper.inference.field_size import FORMATS, NO_SIZE_GIVEN
from video_grouper.models import MatchInfo
from video_grouper.pipeline import field_setup
from video_grouper.pipeline.base import PipelineStep, StepContext, StepSpec
from video_grouper.pipeline.config import PipelineConfig, PipelineStepSpec
from video_grouper.pipeline.field_setup import SizeError, size_from_form
from video_grouper.pipeline.presets import get_preset
from video_grouper.pipeline.reprocess import (
    invalidate_pipeline_from,
    make_video_again,
    read_reprocess_request,
)
from video_grouper.pipeline.runner import PipelineRunner
from video_grouper.pipeline.steps.clip_framer import (
    ClipFramerSettings,
    field_size_for_clip,
)
from video_grouper.task_processors.pipeline_processor import PipelineProcessor
from video_grouper.task_processors.tasks.pipeline.pipeline_task import PipelineTask
from video_grouper.utils.config import Config, StorageConfig, TTTConfig, save_config
from video_grouper.web.auth_server import create_app

LOCAL = "http://localhost:8765"
GROUP = "2026.10.03-09.41.00"
OTHER = "2026.10.10-09.41.00"
SIZE = {"length": 27.43, "width": 18.29, "source": "given"}
SELECT = StepSpec("ball_select", "ball_select", {})


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real files: this is about what is saved where."""
    yield


def _recording(
    storage: Path, name: str = GROUP, status: str = "trimmed", location: str = "Home"
) -> Path:
    group = storage / name
    group.mkdir()
    (group / "state.json").write_text(json.dumps({"status": status, "files": {}}))
    (group / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Hawks\nopponent_team_name = Falcons\n"
        f"location = {location}\nstart_time_offset = 00:00:00\n"
    )
    return group


def _reached(group: Path, **statuses: str) -> None:
    steps = [{"step_id": k, "type": k, "status": v} for k, v in statuses.items()]
    (group / "pipeline_state.json").write_text(
        json.dumps({"version": 1, "artifacts": {}, "steps": steps})
    )


def _client(storage: Path, preset: str = "homegrown", resume=None) -> TestClient:
    config = Config(storage=StorageConfig(path=str(storage)))
    config.setup.onboarding_completed = True
    rows = get_preset(preset)
    config.pipeline = PipelineConfig(
        enabled=True,
        steps=[row[0] for row in rows],
        step_specs={
            r[0]: PipelineStepSpec(step_id=r[0], type=r[1], config=r[2]) for r in rows
        },
    )
    save_config(config, storage / "config.ini")
    app = create_app(
        TTTConfig(),
        str(storage),
        config_path=storage / "config.ini",
        resume_recording=resume,
    )
    return TestClient(app, base_url=LOCAL, headers={"origin": LOCAL})


def _planned(group: Path, source: str = NO_SIZE_GIVEN) -> None:
    """The camera planner has run, and wrote down the size it used."""
    _reached(group, ball_select="complete")
    data = json.loads((group / "pipeline_state.json").read_text())
    folder = group / "game"
    folder.mkdir(exist_ok=True)
    data["artifacts"]["trajectory_path"] = str(folder / "trajectory.json")
    (group / "pipeline_state.json").write_text(json.dumps(data))
    (folder / field_setup.PLAN_FILENAME).write_text(
        json.dumps({"field_size_m": {"length": 95.0, "width": 60.0, "source": source}})
    )


def _status(group: Path) -> str:
    return json.loads((group / "state.json").read_text("utf-8"))["status"]


# ---- What someone types ---------------------------------------------------------


@pytest.mark.parametrize(
    ("unit", "typed", "length"),
    [("yards", "30", 27.43), ("feet", "90", 27.43), ("meters", "27,43", 27.43)],
)
def test_a_measured_field_in_any_unit(unit, typed, length):
    width = {"yards": "20", "feet": "60", "meters": "18.29"}[unit]
    size = size_from_form(typed, width, unit, "")
    assert size == {"length": length, "width": 18.29, "source": "given"}


def test_the_longer_side_is_the_length():
    assert size_from_form("20", "30", "yards", "") == SIZE


@pytest.mark.parametrize(
    ("kind", "width"), [("", 20.0), ("small", 20.0), ("11v11", 18.95)]
)
def test_one_known_side_gives_the_other_and_says_so(kind, width):
    size = size_from_form("30", "", "meters", kind)
    assert size is not None
    assert size["width"] == pytest.approx(width, abs=0.01)
    assert size["source"] == "given:one side"


def test_a_kind_alone_is_rough_and_a_small_pitch_stays_small():
    size = size_from_form("", "", "", "small")
    assert size is not None
    assert (size["length"], size["width"]) == FORMATS["small"].nominal
    assert size["length"] < FORMATS["7v7"].length[0]
    assert size["source"].startswith("prior:")
    assert field_setup.in_words(size).startswith("about 30 x 20 meters")


@pytest.mark.parametrize(
    ("length", "width", "unit", "kind"),
    [
        ("30", "20", "", ""),
        ("30", "20", "miles", ""),
        ("abc", "20", "yards", ""),
        ("-30", "20", "yards", ""),
        ("nan", "20", "yards", ""),
        ("inf", "20", "yards", ""),
        ("3000", "20", "yards", ""),
        ("30", "20", "feet", ""),
        ("", "", "", "5v5"),
    ],
)
def test_what_makes_no_sense_is_sent_back(length, width, unit, kind):
    with pytest.raises(SizeError):
        size_from_form(length, width, unit, kind)


def test_nothing_typed_is_no_answer():
    assert size_from_form(" ", "", "yards", "") is None


# ---- Using it again -------------------------------------------------------------


@pytest.mark.parametrize("place", ["Away", "", "Unknown", "FIELD UNSPECIFIED"])
def test_a_size_is_not_kept_for_a_place_without_a_name(place):
    assert field_setup.place_key("Hawks", place) is None


def test_a_remembered_size_is_copied_into_the_next_recording(tmp_path):
    first, second = _recording(tmp_path), _recording(tmp_path, OTHER)
    field_setup.save_answer(first, tmp_path, SIZE, remember=True)

    spec = field_setup.with_answer(SELECT, second, tmp_path)

    assert spec.config["select_field_size_m"] == SIZE
    # A new size for the place later doesn't change this one.
    field_setup.save_answer(first, tmp_path, {**SIZE, "length": 40.0}, remember=True)
    assert field_setup.with_answer(SELECT, second, tmp_path) == spec


def test_a_size_is_only_used_again_when_asked_and_at_the_same_place(tmp_path):
    first = _recording(tmp_path)
    second = _recording(tmp_path, OTHER)
    third = _recording(tmp_path, "2026.10.17-09.41.00", location="Elm Park")
    field_setup.save_answer(first, tmp_path, SIZE)
    assert field_setup.with_answer(SELECT, second, tmp_path) == SELECT
    field_setup.save_answer(first, tmp_path, SIZE, remember=True)
    assert field_setup.with_answer(SELECT, third, tmp_path) == SELECT


# ---- The camera planner ---------------------------------------------------------


def test_what_a_person_said_comes_before_the_outline_and_the_settings():
    said = ClipFramerSettings(
        select_field_size_m=SIZE, select_framer_field_format="11v11"
    )
    outline = {"field_size_m": {"length": 68.0, "width": 45.0, "source": "file"}}
    assert field_size_for_clip(outline, said).length_m == SIZE["length"]
    assert field_size_for_clip(outline, ClipFramerSettings()).length_m == 68.0


def test_without_a_size_the_plan_says_what_it_took():
    size = field_size_for_clip({}, ClipFramerSettings())
    assert size.length_m == FORMATS["11v11"].nominal[0]
    assert size.source == NO_SIZE_GIVEN and not size.measured


# ---- The pipeline never waits ---------------------------------------------------


class _Cfg(BaseModel):
    model_config = {"extra": "allow"}


RUNS: list[tuple[str, dict]] = []


class Search(PipelineStep):
    name = "t_search"
    config_model = _Cfg
    runtime = "service"

    async def run(self, manifest, ctx):
        RUNS.append(("search", {}))
        return True


class Planner(PipelineStep):
    during_plan = staticmethod(lambda: None)
    name = "t_planner"
    config_model = _Cfg
    produces = ("output_path",)
    runtime = "service"

    async def run(self, manifest, ctx):
        RUNS.append(("plan", self.config.model_dump()))
        Planner.during_plan()
        Path(manifest.get("output_path")).write_text("video")
        return True


@pytest.fixture
def steps(monkeypatch):
    """A search, and a planner under the real one's name."""
    monkeypatch.setattr(pipeline, "_STEP_REGISTRY", dict(pipeline._STEP_REGISTRY))
    pipeline.register_step("t_search", Search, _Cfg)
    pipeline.register_step("ball_select", Planner, _Cfg)
    monkeypatch.setattr(Planner, "during_plan", staticmethod(lambda: None))
    RUNS.clear()
    return Planner


async def _run(group: Path, notify=None):
    runner = PipelineRunner([StepSpec("search", "t_search", {}), SELECT])
    ctx = StepContext(
        group_dir=group, team_name=None, storage_path=group.parent, notify=notify
    )
    return await runner.run(str(group / "in.mp4"), str(group / "out.mp4"), ctx)


@pytest.mark.asyncio
async def test_a_game_is_finished_without_a_size_and_planned_again_with_one(
    tmp_path, steps
):
    group, notify = _recording(tmp_path), AsyncMock(return_value=True)
    assert (await _run(group, notify)).ok
    assert [name for name, _ in RUNS] == ["search", "plan"]
    assert "select_field_size_m" not in RUNS[-1][1]
    notify.assert_not_awaited()

    field_setup.save_answer(group, tmp_path, SIZE)
    (group / "state.json").write_text(json.dumps({"status": "complete", "files": {}}))
    assert make_video_again(group, requested_by="test")
    result = await _run(group)

    # The ball is not searched for again.
    assert result.ok and [name for name, _ in RUNS] == ["search", "plan", "plan"]
    assert RUNS[-1][1]["select_field_size_m"] == SIZE
    # The new video goes up in place of the one already there.
    request = read_reprocess_request(group)
    assert request and result.stabilization_request_id == request.request_id


@pytest.mark.asyncio
async def test_a_size_given_while_the_camera_is_planned_plans_again(tmp_path, steps):
    group = _recording(tmp_path)
    steps.during_plan = lambda: field_setup.save_answer(group, tmp_path, SIZE)

    result = await _run(group)
    assert (result.status, result.awaiting_runtime) == ("awaiting", "new_answer")

    steps.during_plan = lambda: None
    assert (await _run(group)).ok
    assert [name for name, _ in RUNS] == ["search", "plan", "plan"]
    assert RUNS[-1][1]["select_field_size_m"] == SIZE


def _uploaded(storage: Path, status: str) -> Path:
    group = _recording(storage, status=status)
    state = {"status": status, "files": {}, "uploaded_videos": {"processed": "old"}}
    (group / "state.json").write_text(json.dumps(state))
    return group


def _processor(storage: Path) -> PipelineProcessor:
    config = Config(storage=StorageConfig(path=str(storage)))
    return PipelineProcessor(str(storage), config)


def _task(group: Path) -> PipelineTask:
    return PipelineTask(group, str(group / "in.mp4"), str(group / "out.mp4"))


@pytest.mark.asyncio
async def test_the_new_video_still_replaces_the_old_one_after_a_cancel(tmp_path):
    group = _uploaded(tmp_path, "complete")
    (group / "reprocess_request.json").write_text(
        json.dumps({"stabilization_strength": "heavy", "request_id": "old"})
    )
    make_video_again(group, requested_by="test")
    asked = read_reprocess_request(group)

    await _processor(tmp_path)._mark_cancelled(_task(group))
    kept = read_reprocess_request(group)
    invalidate_pipeline_from(group, "ball_select", None, requested_by="test")
    again = read_reprocess_request(group)

    assert asked and kept and again and kept.stabilization_strength is None
    for request in (kept, again):
        assert request.replace_upload and request.request_id == asked.request_id

    # Once it has been replaced, an ordinary re-run is ordinary again.
    state = json.loads((group / "state.json").read_text())
    state["stabilization_publication"] = {
        "request_id": asked.request_id,
        "status": "published",
    }
    (group / "state.json").write_text(json.dumps(state))
    invalidate_pipeline_from(group, "ball_select", None, requested_by="test")
    request = read_reprocess_request(group)
    assert request and not request.replace_upload


@pytest.mark.asyncio
async def test_a_size_given_during_another_run_of_an_uploaded_game_is_used(tmp_path):
    group = _uploaded(tmp_path, "pipeline_queued_reprocess")
    assert make_video_again(group, requested_by="test") is False

    # The run that was under way ends: its video is not the one that was asked for.
    await _processor(tmp_path)._handle_successful_completion(_task(group))

    assert _status(group) == "pipeline_queued_reprocess"
    request = read_reprocess_request(group)
    assert request and request.replace_upload


def test_making_the_video_again_keeps_what_was_asked_before(tmp_path):
    group = _recording(tmp_path, status="complete")
    (group / "reprocess_request.json").write_text(
        json.dumps({"stabilization_strength": "strong", "request_id": "old"})
    )
    assert make_video_again(group, requested_by="test")
    request = read_reprocess_request(group)
    assert request and request.stabilization_strength == "strong"
    assert request.request_id != "old"


def test_a_request_for_steadier_video_keeps_that_the_upload_is_replaced(tmp_path):
    group = _uploaded(tmp_path, "pipeline_failed")
    make_video_again(group, requested_by="test")
    (group / "state.json").write_text(
        json.dumps({"status": "pipeline_failed", "files": {}})
    )
    with _client(tmp_path) as client:
        client.post(
            f"/recordings/{GROUP}/reprocess", data={"stabilization_strength": "heavy"}
        )
    request = read_reprocess_request(group)
    assert request and request.stabilization_strength == "heavy"
    assert request.replace_upload


@pytest.mark.parametrize(
    ("config", "used"),
    [
        ({}, True),
        ({"select_clip_framer": True, "select_model_path": "x"}, True),
        ({"select_clip_framer": False}, False),
        ({"select_model_path": "x"}, False),
    ],
)
def test_only_the_clip_framer_uses_a_size(config, used):
    assert field_setup.uses_size(StepSpec("s", "ball_select", config)) is used
    assert not field_setup.uses_size(StepSpec("s", "render", config))


# ---- The pages ------------------------------------------------------------------


@pytest.mark.parametrize(("preset", "asked"), [("homegrown", True), ("autocam", False)])
def test_the_form_asks_only_when_the_size_is_used(tmp_path, preset, asked):
    group = _recording(tmp_path, status="combined")
    (group / "match_info.ini").unlink()
    with _client(tmp_path, preset) as client:
        page = client.get(f"/recordings/{GROUP}/details").text
    assert ("How big is the field?" in page) is asked


def test_the_form_keeps_the_size_with_the_game(tmp_path):
    group, resume = _recording(tmp_path, status="combined"), AsyncMock()
    (group / "match_info.ini").unlink()
    form = {"my_team": "Hawks", "opponent": "Falcons", "location": "Home"}
    size = {"field_length": "30", "field_width": "20", "field_remember": "1"}
    with _client(tmp_path, resume=resume) as client:
        url = f"/recordings/{GROUP}/details"
        wrong = client.post(url, data=form | size)
        assert wrong.status_code == 422 and "Choose yards, feet or meters" in wrong.text
        assert 'value="30"' in wrong.text and not (group / "match_info.ini").exists()
        resume.assert_not_awaited()
        sent = client.post(
            url, data=form | size | {"field_unit": "yards"}, follow_redirects=False
        )
    assert sent.status_code == 303
    info = MatchInfo.from_file(str(group / "match_info.ini"))
    assert info and info.opponent_team_name == "Falcons"
    assert field_setup.read_answer(group) == {"field_size_m": SIZE}
    assert field_setup.remembered_size(tmp_path, "hawks @ home") == SIZE
    resume.assert_awaited_once()


def test_the_status_page_says_when_a_field_was_taken_as_full_size(tmp_path):
    group = _recording(tmp_path, status="complete")
    with _client(tmp_path) as client:
        assert "Field taken as full size." not in client.get("/").text
        _planned(group, source="given")
        assert "Field taken as full size." not in client.get("/").text
        _planned(group)
        page = client.get("/").text
        assert "Field taken as full size." in page and "Add the real size" in page

        # An outline someone confirmed is no answer to the size.
        setup = group / field_setup.SETUP_FILENAME
        setup.write_text(json.dumps({"outline_confirmed": [[1, 2]]}))
        assert "Field taken as full size." in client.get("/").text

        client.post(f"/recordings/{GROUP}/field", data={"field_kind": "11v11"})

        assert "Field taken as full size." not in client.get("/").text


def test_adding_the_size_to_a_finished_game_processes_it_again(tmp_path):
    group = _recording(tmp_path, status="complete")
    with _client(tmp_path) as client:
        page = client.get(f"/recordings/{GROUP}/field").text
        assert "Save and process again" in page
        empty = client.post(f"/recordings/{GROUP}/field", data={})
        assert empty.status_code == 422 and _status(group) == "complete"
        client.post(f"/recordings/{GROUP}/field", data={"field_kind": "small"})
    assert _status(group) == "pipeline_queued_reprocess"
    assert field_setup.read_answer(group)["field_size_m"]["length"] == 30.0


@pytest.mark.parametrize("status", ["complete", "pipeline_failed"])
def test_the_same_size_again_only_helps_a_game_that_failed(tmp_path, status):
    group = _recording(tmp_path, status=status)
    field_setup.save_answer(group, tmp_path, SIZE)
    url = f"/recordings/{GROUP}/field"
    same = {"field_length": "30", "field_width": "20", "field_unit": "yards"}
    with _client(tmp_path) as client:
        page = client.get(url).text
        for value in ('value="30"', 'value="20"', 'value="yards" selected'):
            assert value in page
        said = client.post(url, data=same | {"field_remember": "1"}).text
    finished = status == "complete"
    assert ("the same as before" in said) is finished
    assert (read_reprocess_request(group) is None) is finished
    assert _status(group) == (status if finished else "pipeline_queued_reprocess")
    assert field_setup.remembered_size(tmp_path, "hawks @ home") == SIZE


def test_the_size_cannot_change_once_the_recording_is_gone(tmp_path):
    group = _recording(tmp_path, status="archived")
    with _client(tmp_path) as client:
        sent = client.post(f"/recordings/{GROUP}/field", data={"field_kind": "small"})
        assert sent.status_code == 409
    assert field_setup.read_answer(group) == {}


def test_the_size_can_be_given_while_the_ball_is_searched_for(tmp_path):
    group = _recording(tmp_path)
    _reached(group, ball_detect="running")
    with _client(tmp_path) as client:
        client.post(f"/recordings/{GROUP}/field", data={"field_kind": "9v9"})
    assert field_setup.read_answer(group)["field_size_m"]["length"] == 68.6
    assert _status(group) == "trimmed"
