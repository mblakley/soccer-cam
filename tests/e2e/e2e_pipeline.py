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
from dataclasses import dataclass, field
from hashlib import file_digest
from pathlib import Path

from video_grouper.pipeline.presets import get_preset

BALL_MODEL_ENV = "E2E_BALL_MODEL_PATH"
DEVICE_ENV = "E2E_DEVICE"
PROFILE_ENV = "E2E_HOMEGROWN_PROFILE"
PINNED_MODELS = {
    "model_path": (
        BALL_MODEL_ENV,
        "0207b0c170c69efb44c5a5179f52cf92db1bb3f7cc86777b816c4f0dadf8ce30",
    ),
    "person_model_path": (
        "E2E_PERSON_MODEL_PATH",
        "c97bed9ce96ca34d43ae097c6c1594ff36f3b10da5d26b3a8a9b1df6372397df",
    ),
    "near_model_path": (
        "E2E_NEAR_MODEL_PATH",
        "31640cd52deb2bf396c3a2520a2a35500f3c1c067b388ca07a308271d85ad8bb",
    ),
}

PINNED_ARTIFACTS = (
    "shared_render_motion_path",
    "render_motion_path",
    "stitch_preflight_report_path",
    "clip_framer_camera_path",
    "render_stitch_receipt_path",
)

HOMEGROWN_STEPS = [step_id for step_id, _type, _cfg in get_preset("homegrown")]
#: The steps that need no licensed model.
WITHOUT_BALL_MODEL = HOMEGROWN_STEPS[: HOMEGROWN_STEPS.index("phase_detect") + 1]


@dataclass(frozen=True)
class PipelinePlan:
    steps: list[str]
    ball_model: str | None
    pinned_models: dict[str, str] | None = None

    def describe(self) -> str:
        if self.pinned_models is not None:
            return (
                "pinned Homegrown models, Standard stabilization and stitch preflight"
            )
        if self.ball_model:
            return f"all {len(self.steps)} built-in steps, ball model from {BALL_MODEL_ENV}"
        return (
            f"{', '.join(self.steps)} only: {BALL_MODEL_ENV} is not set to a model "
            "file, so the run stops after phase_detect (ball_detect needs a "
            "licensed or local model)"
        )


def plan_from_env(env: dict[str, str] | None = None) -> PipelinePlan:
    env = os.environ if env is None else env
    profile = env.get(PROFILE_ENV, "").strip()
    if profile == "pinned":
        models = {}
        for key, (variable, expected) in PINNED_MODELS.items():
            model = Path(env.get(variable, "").strip()).resolve()
            if not model.is_file():
                raise ValueError(f"The pinned Homegrown profile requires {variable}")
            with model.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(
                        f"{variable} differs from the pinned model SHA-256"
                    )
            models[key] = str(model)
        steps = list(HOMEGROWN_STEPS)
        steps.insert(steps.index("ball_detect") + 1, "motion_analysis")
        return PipelinePlan(steps, models["model_path"], pinned_models=models)
    if profile:
        raise ValueError(f"{PROFILE_ENV} must be unset or pinned")
    path = env.get(BALL_MODEL_ENV, "").strip()
    if path and Path(path).is_file():
        return PipelinePlan(steps=list(HOMEGROWN_STEPS), ball_model=path)
    return PipelinePlan(steps=list(WITHOUT_BALL_MODEL), ball_model=None)


def write_pipeline(
    config_path: str | Path, plan: PipelinePlan, device: str | None = None
) -> None:
    """Point the run's (temp) config at the plan's steps.

    The regular profile sets only the steps, local model and inference device.
    The pinned profile also enables the shared framer, motion and stitch stages.
    """
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str  # keep keys as written
    parser.read(config_path, encoding="utf-8")
    parser["PIPELINE"]["steps"] = ", ".join(plan.steps)
    if plan.pinned_models is not None:
        detector = parser["PIPELINE.ball_detect"]
        detector.update(plan.pinned_models)
        detector["person_tiles"] = "true"
        detector["observation_profile"] = "production"
        detector["shared_motion_strength"] = "standard"
        parser["PIPELINE.motion_analysis"] = {
            "type": "motion_analysis",
            "stabilization_strength": "standard",
        }
        parser["PIPELINE.stitch_preflight"]["enabled"] = "true"
        parser["PIPELINE.ball_select"]["select_clip_framer"] = "true"
        parser["PIPELINE.render"]["render_experiment_projection"] = "false"
    elif plan.ball_model:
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
    artifacts: dict[str, str] = field(default_factory=dict)

    def finished(self, expected: list[str]) -> bool:
        return self.status == "pipeline_complete" and all(
            self.steps.get(s) in ("complete", "skipped") for s in expected
        )

    def failed(self) -> bool:
        return self.status == "pipeline_failed" or "failed" in self.steps.values()

    def verify_pinned_artifacts(self) -> None:
        missing = [
            key
            for key in PINNED_ARTIFACTS
            if not Path(self.artifacts.get(key, "")).is_file()
        ]
        if missing:
            raise ValueError(
                f"{self.group_dir.name}: missing pinned Homegrown artifacts: {', '.join(missing)}"
            )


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
    return GameProgress(
        group_dir,
        load("state.json").get("status"),
        steps,
        manifest.get("artifacts", {}),
    )


def games(data_path: Path) -> list[GameProgress]:
    """Every game directory (one with a state.json), oldest first."""
    if not data_path.exists():
        return []
    return [
        game_progress(d)
        for d in sorted(data_path.iterdir())
        if d.is_dir() and (d / "state.json").exists()
    ]
