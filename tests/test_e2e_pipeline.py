"""The e2e run drives the built-in pipeline, headless, and never the public ntfy.sh.

These check the run's setup without running it (the run itself needs the camera
simulator, its clips and a GPU: tests/e2e/test_runner.py).
"""

import asyncio
import configparser
import json
import shutil
from pathlib import Path
from urllib.parse import urlparse

import pytest

from tests.e2e.e2e_pipeline import (
    BALL_MODEL_ENV,
    HOMEGROWN_STEPS,
    WITHOUT_BALL_MODEL,
    game_progress,
    games,
    plan_from_env,
    write_pipeline,
)
from video_grouper.utils.config import load_config
from video_grouper.utils.tray_presence import tray_runs_pipeline

CHECKED_IN = Path(__file__).parent / "e2e" / "e2e_test_config.ini"


# Real files: override conftest's autouse filesystem mock.
@pytest.fixture(autouse=True)
def mock_file_system():
    yield


def _checked_in() -> configparser.ConfigParser:
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(CHECKED_IN, encoding="utf-8")
    return parser


def test_the_e2e_config_never_points_at_a_public_ntfy_server():
    host = urlparse(_checked_in()["NTFY"]["server_url"]).hostname
    assert host in ("127.0.0.1", "localhost")


def test_the_e2e_config_runs_the_built_in_pipeline_without_autocam():
    parser = _checked_in()
    steps = [s.strip() for s in parser["PIPELINE"]["steps"].split(",")]
    assert steps == HOMEGROWN_STEPS
    assert not any(s.startswith("AUTOCAM") for s in parser.sections())


def test_without_a_ball_model_the_run_stops_after_phase_detect(tmp_path):
    assert plan_from_env({}).steps == WITHOUT_BALL_MODEL
    assert WITHOUT_BALL_MODEL[-1] == "phase_detect"
    missing = {BALL_MODEL_ENV: str(tmp_path / "absent.onnx")}
    assert plan_from_env(missing).ball_model is None


def test_with_a_ball_model_the_run_takes_every_step(tmp_path):
    model = tmp_path / "ball.onnx"
    model.write_bytes(b"")

    plan = plan_from_env({BALL_MODEL_ENV: str(model)})

    assert plan.steps == HOMEGROWN_STEPS and plan.ball_model == str(model)


@pytest.mark.parametrize("with_model", [False, True])
def test_the_run_s_config_loads_with_the_planned_steps_and_no_tray(
    tmp_path, with_model
):
    config_path = tmp_path / "config.ini"
    shutil.copy2(CHECKED_IN, config_path)
    model = tmp_path / "ball.onnx"
    model.write_bytes(b"")
    env = {BALL_MODEL_ENV: str(model)} if with_model else {}
    plan = plan_from_env(env)

    write_pipeline(config_path, plan, device="cpu")
    config = load_config(config_path)

    assert config.pipeline.steps == plan.steps
    specs = {s.step_id: s for s in config.pipeline.ordered_steps(None)}
    assert specs["field_detect"].config["device"] == "cpu"
    if with_model:
        assert specs["ball_detect"].config["model_path"] == str(model)
    # Nothing here needs the tray: the service runs every step.
    assert tray_runs_pipeline(config) is False


def _game(root: Path, name: str, status: str, steps: dict[str, str]) -> Path:
    group = root / name
    group.mkdir()
    (group / "state.json").write_text(json.dumps({"status": status}))
    (group / "pipeline_state.json").write_text(
        json.dumps({"steps": [{"step_id": k, "status": v} for k, v in steps.items()]})
    )
    return group


def test_a_game_s_progress_comes_from_its_own_files(tmp_path):
    done = dict.fromkeys(WITHOUT_BALL_MODEL, "complete") | {"stitch_correct": "skipped"}
    _game(tmp_path, "2026.01.01-10.00.00", "pipeline_complete", done)
    _game(
        tmp_path,
        "2026.01.01-12.00.00",
        "pipeline_failed",
        {"stitch_correct": "complete", "field_detect": "failed"},
    )
    (tmp_path / "youtube").mkdir()  # not a game

    first, second = games(tmp_path)

    assert first.finished(WITHOUT_BALL_MODEL) and not first.failed()
    assert not second.finished(WITHOUT_BALL_MODEL) and second.failed()
    running = game_progress(tmp_path / "2026.01.01-12.00.00")
    assert running.steps["field_detect"] == "failed"


def test_under_the_mock_ntfy_api_the_responder_never_subscribes_to_a_real_server(
    monkeypatch,
):
    from video_grouper.api_integrations.ntfy_response import NtfyResponseService

    monkeypatch.setenv("USE_MOCK_NTFY", "true")
    service = NtfyResponseService(topic="t", server_url="https://ntfy.sh")

    async def briefly():
        task = asyncio.create_task(service._subscribe_and_respond())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(briefly())

    assert not hasattr(service, "_real_ntfy_task")
