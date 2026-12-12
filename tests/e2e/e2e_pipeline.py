"""The processing pipeline the e2e run drives: the built-in (homegrown) one.

No AutoCam and no tray: every built-in step runs in the service. The ball
detector is licensed, so the run uses one only when ``E2E_BALL_MODEL_PATH``
names a local plaintext .onnx (for local test use only: never copied or
published). Without one the run stops after phase_detect and says so; the
field model is the public one the step fetches itself.

Progress is read from each game's own files, not from log lines:
``pipeline_state.json`` (one record per step) and ``state.json`` (the group's
status).
"""

from __future__ import annotations

import configparser
import json
import os
from dataclasses import dataclass
from pathlib import Path

from video_grouper.pipeline.presets import get_preset

BALL_MODEL_ENV = "E2E_BALL_MODEL_PATH"
DEVICE_ENV = "E2E_DEVICE"

HOMEGROWN_STEPS = [step_id for step_id, _type, _cfg in get_preset("homegrown")]
#: The steps that need no licensed model.
WITHOUT_BALL_MODEL = HOMEGROWN_STEPS[: HOMEGROWN_STEPS.index("phase_detect") + 1]


@dataclass(frozen=True)
class PipelinePlan:
    steps: list[str]
    ball_model: str | None

    def describe(self) -> str:
        if self.ball_model:
            return f"all {len(self.steps)} built-in steps, ball model from {BALL_MODEL_ENV}"
        return (
            f"{', '.join(self.steps)} only: {BALL_MODEL_ENV} is not set to a model "
            "file, so the run stops after phase_detect (ball_detect needs a "
            "licensed or local model)"
        )


def plan_from_env(env: dict[str, str] | None = None) -> PipelinePlan:
    env = os.environ if env is None else env
    path = env.get(BALL_MODEL_ENV, "").strip()
    if path and Path(path).is_file():
        return PipelinePlan(steps=list(HOMEGROWN_STEPS), ball_model=path)
    return PipelinePlan(steps=list(WITHOUT_BALL_MODEL), ball_model=None)


def write_pipeline(
    config_path: str | Path, plan: PipelinePlan, device: str | None = None
) -> None:
    """Point the run's (temp) config at the plan's steps.

    Every step keeps its [PIPELINE.<step>] section; only the step list, the
    ball model and (when given) the inference device change.
    """
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str  # keep keys as written
    parser.read(config_path, encoding="utf-8")
    parser["PIPELINE"]["steps"] = ", ".join(plan.steps)
    if plan.ball_model:
        parser["PIPELINE.ball_detect"]["model_path"] = plan.ball_model
    if device:
        for step in ("field_detect", "ball_detect"):
            parser[f"PIPELINE.{step}"]["device"] = device
    with open(config_path, "w", encoding="utf-8") as f:
        parser.write(f)


@dataclass(frozen=True)
class GameProgress:
    """One game's pipeline, as its own files record it."""

    group_dir: Path
    status: str | None  # state.json
    steps: dict[str, str]  # step_id -> status, from pipeline_state.json

    def finished(self, expected: list[str]) -> bool:
        return self.status == "pipeline_complete" and all(
            self.steps.get(s) in ("complete", "skipped") for s in expected
        )

    def failed(self) -> bool:
        return self.status == "pipeline_failed" or "failed" in self.steps.values()


def game_progress(group_dir: Path) -> GameProgress:
    def load(name: str) -> dict:
        try:
            return json.loads((group_dir / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    manifest = load("pipeline_state.json")
    steps = {
        rec["step_id"]: rec.get("status", "")
        for rec in manifest.get("steps", [])
        if "step_id" in rec
    }
    return GameProgress(group_dir, load("state.json").get("status"), steps)


def games(data_path: Path) -> list[GameProgress]:
    """Every game directory (one with a state.json), oldest first."""
    if not data_path.exists():
        return []
    return [
        game_progress(d)
        for d in sorted(data_path.iterdir())
        if d.is_dir() and (d / "state.json").exists()
    ]
