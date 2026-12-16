"""The e2e run drives the built-in pipeline, headless, and never the public ntfy.sh.

These check the run's setup without running it (the run itself needs the camera
simulator, its clips and a GPU: tests/e2e/test_runner.py).
"""

import asyncio
import configparser
import json
import shutil
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlparse

import pytest

from tests.e2e import e2e_pipeline
from tests.e2e.e2e_pipeline import (
    BALL_MODEL_ENV,
    HOMEGROWN_STEPS,
    PROFILE_ENV,
    MissingBallModel,
    game_progress,
    games,
    plan_from_env,
    write_pipeline,
)
from video_grouper.pipeline import create_step, register_steps  # noqa: F401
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
    assert not parser["PIPELINE.stitch_preflight"].getboolean("enabled")
    assert not any(s.startswith("AUTOCAM") for s in parser.sections())


def test_without_a_ball_model_a_full_pipeline_plan_is_unavailable(tmp_path):
    for env in ({}, {BALL_MODEL_ENV: str(tmp_path / "absent.onnx")}):
        with pytest.raises(MissingBallModel, match=BALL_MODEL_ENV):
            plan_from_env(env)


def test_no_model_skips_pytest_before_starting_the_service(tmp_path, monkeypatch):
    from tests.e2e import test_runner

    (tmp_path / "fixture.mp4").touch()
    monkeypatch.setattr(test_runner, "CLIPS_DIR", tmp_path)
    monkeypatch.delenv(BALL_MODEL_ENV, raising=False)
    monkeypatch.delenv(PROFILE_ENV, raising=False)

    with pytest.raises(pytest.skip.Exception, match=BALL_MODEL_ENV):
        asyncio.run(test_runner.TestE2EPipeline().test_complete_pipeline())
    assert asyncio.run(test_runner.main()) == 1


def test_with_a_ball_model_the_run_takes_every_step(tmp_path):
    model = tmp_path / "ball.onnx"
    model.write_bytes(b"")

    plan = plan_from_env({BALL_MODEL_ENV: str(model)})

    assert plan.steps == HOMEGROWN_STEPS and plan.ball_model == str(model)


def test_the_run_s_config_loads_with_the_planned_steps_and_no_tray(tmp_path):
    config_path = tmp_path / "config.ini"
    shutil.copy2(CHECKED_IN, config_path)
    model = tmp_path / "ball.onnx"
    model.write_bytes(b"")
    plan = plan_from_env({BALL_MODEL_ENV: str(model)})

    write_pipeline(config_path, plan, device="cpu")
    config = load_config(config_path)

    assert config.pipeline.steps == plan.steps
    specs = {s.step_id: s for s in config.pipeline.ordered_steps(None)}
    assert specs["field_detect"].config["device"] == "cpu"
    assert specs["ball_detect"].config["model_path"] == str(model)
    assert "shared_motion_strength" not in specs["ball_detect"].config
    assert not create_step(
        "stitch_preflight", specs["stitch_preflight"].config
    ).config.enabled
    # Nothing here needs the tray: the service runs every step.
    assert tray_runs_pipeline(config) is False


@pytest.fixture
def pinned_env(tmp_path, monkeypatch):
    env = {PROFILE_ENV: "pinned"}
    models = {}
    for key, (variable, _) in e2e_pipeline.PINNED_MODELS.items():
        model = tmp_path / f"{key}.onnx"
        payload = key.encode()
        model.write_bytes(payload)
        env[variable] = str(model)
        models[key] = (variable, sha256(payload).hexdigest())
    monkeypatch.setattr(e2e_pipeline, "PINNED_MODELS", models)
    return env


def test_pinned_config_drives_the_shared_homegrown_steps(tmp_path, pinned_env):
    config_path = tmp_path / "config.ini"
    shutil.copy2(CHECKED_IN, config_path)
    plan = plan_from_env(pinned_env)
    write_pipeline(config_path, plan, device="cpu")
    config = load_config(config_path)
    specs = config.pipeline.ordered_steps()
    index = HOMEGROWN_STEPS.index("ball_detect") + 1
    assert [spec.step_id for spec in specs] == [
        *HOMEGROWN_STEPS[:index],
        "motion_analysis",
        *HOMEGROWN_STEPS[index:],
    ]
    steps = {spec.step_id: create_step(spec.type, spec.config).config for spec in specs}
    detect = steps["ball_detect"]
    for key, (variable, _) in e2e_pipeline.PINNED_MODELS.items():
        assert getattr(detect, key) == str(Path(pinned_env[variable]).resolve())
    assert detect.device == steps["field_detect"].device == "cpu"
    assert steps["phase_detect"].model_path == detect.person_model_path
    assert detect.person_tiles and detect.observation_profile == "production"
    assert detect.shared_motion_strength == "standard"
    assert steps["motion_analysis"].stabilization_strength == "standard"
    assert steps["stitch_preflight"].enabled
    assert steps["ball_select"].select_clip_framer
    assert not steps["render"].render_experiment_projection


def test_pinned_profile_rejects_missing_and_different_models(pinned_env):
    person_env = e2e_pipeline.PINNED_MODELS["person_model_path"][0]
    model = pinned_env.pop(person_env)
    with pytest.raises(ValueError, match=f"requires {person_env}"):
        plan_from_env(pinned_env)
    pinned_env[person_env] = model
    Path(model).write_bytes(b"different model")
    with pytest.raises(ValueError, match=f"{person_env} differs"):
        plan_from_env(pinned_env)


def _game(root: Path, name: str, status: str, steps: dict[str, str]) -> Path:
    group = root / name
    group.mkdir()
    (group / "state.json").write_text(json.dumps({"status": status}))
    (group / "pipeline_state.json").write_text(
        json.dumps({"steps": [{"step_id": k, "status": v} for k, v in steps.items()]})
    )
    return group


def test_a_game_s_progress_comes_from_its_own_files(tmp_path):
    done = dict.fromkeys(HOMEGROWN_STEPS, "complete") | {"stitch_correct": "skipped"}
    _game(tmp_path, "2026.01.01-10.00.00", "pipeline_complete", done)
    _game(
        tmp_path,
        "2026.01.01-12.00.00",
        "pipeline_failed",
        {"stitch_correct": "complete", "field_detect": "failed"},
    )
    (tmp_path / "youtube").mkdir()  # not a game

    first, second = games(tmp_path)

    assert first.finished(HOMEGROWN_STEPS) and not first.failed()
    assert not second.finished(HOMEGROWN_STEPS) and second.failed()
    running = game_progress(tmp_path / "2026.01.01-12.00.00")
    assert running.steps["field_detect"] == "failed"


def test_pinned_run_requires_the_pipeline_artifacts(tmp_path):
    group = _game(tmp_path, "game", "pipeline_complete", {})
    with pytest.raises(ValueError, match="shared_render_motion_path"):
        game_progress(group).verify_pinned_artifacts()

    artifacts = {}
    for key in e2e_pipeline.PINNED_ARTIFACTS:
        path = group / f"{key}.json"
        path.write_text("{}", encoding="utf-8")
        artifacts[key] = str(path)
    (group / "pipeline_state.json").write_text(
        json.dumps({"artifacts": artifacts}), encoding="utf-8"
    )
    game_progress(group).verify_pinned_artifacts()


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
