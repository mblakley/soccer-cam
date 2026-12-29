"""The one question about ball tracking: homegrown, AutoCam or none.

Setup asks it and Settings changes it. Both read and write it here, as the
``[PIPELINE]`` steps the rest of the app already runs, so there is no second
setting that could disagree with them.
"""

import os
import stat
from collections.abc import Callable
from pathlib import Path

from video_grouper.pipeline.config import PipelineConfig, PipelineStepSpec
from video_grouper.pipeline.presets import apply_preset
from video_grouper.utils.config import Config

HOMEGROWN = "homegrown"
AUTOCAM = "autocam"
NONE = "none"
#: Steps someone configured by hand that are neither of the above.
CUSTOM = "custom"

#: (value, name, what it means), in the order they are offered.
CHOICES = (
    (
        HOMEGROWN,
        "Built in (free)",
        "Soccer-Cam follows the ball right on this computer. No account needed.",
    ),
    (
        AUTOCAM,
        "AutoCam",
        "Uses the AutoCam app you installed on this Windows computer, with your "
        "own license.",
    ),
    (NONE, "None", "Only the full-field video."),
)

#: AutoCam drives a desktop app; elsewhere the service refuses to start with it.
ON_WINDOWS = os.name == "nt"
_AUTOCAM_STEP_TYPES = ("autocam", "autocam_cli")
_AUTOCAM_PROGRAMS = ("AutocamGUI.exe", "GUI.exe")


def offered(current: str = "") -> list[tuple[str, str, str]]:
    """The answers to show: AutoCam only where it can run, or is already chosen."""
    return [c for c in CHOICES if ON_WINDOWS or c[0] != AUTOCAM or current == AUTOCAM]


def current_choice(pipeline: PipelineConfig) -> str:
    """Which answer the configured steps amount to."""
    if not pipeline.is_active():
        return NONE
    types = {spec.type for spec in pipeline.ordered_steps()}
    if types & set(_AUTOCAM_STEP_TYPES):
        return AUTOCAM
    return HOMEGROWN if "ball_detect" in types else CUSTOM


def find_autocam() -> str:
    """The AutoCam program in its usual install folders, or "".

    The service runs as another Windows account, so every user's folder is
    looked at (it may not list what is in them, but can tell what is there).
    """
    folders = [
        os.path.join(os.environ.get("PROGRAMFILES", r"C:\Program Files"), "Autocam")
    ]
    users = Path(os.environ.get("PUBLIC", r"C:\Users\Public")).parent
    try:
        names = sorted(os.listdir(users))
    except OSError:
        names = []
    folders += [str(users / n / "AppData/Local/Programs/Autocam") for n in names]
    for folder in folders:
        for program in _AUTOCAM_PROGRAMS:
            path = os.path.join(folder, program)
            if _is_there(path):
                return path
    return ""


def _is_there(path: str) -> bool:
    """Whether the file exists. In another user's folder Windows refuses to say
    more about a file that is there, and says so of one that is not."""
    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except PermissionError:
        return True
    except (OSError, ValueError):
        return False


def autocam_problem(executable: str | None) -> str:
    """Why AutoCam cannot be used, for the person choosing it. "" when it can."""
    if not ON_WINDOWS:
        return "AutoCam runs only on Windows. Choose another option."
    path = (executable or "").strip()
    if not path:
        return (
            "AutoCam isn't installed on this computer. Install it, or enter where "
            "it is, or choose another option."
        )
    if not _is_there(path):
        return (
            f"AutoCam isn't installed at {path}. Install it, or correct the path, "
            "or choose another option."
        )
    return ""


def _active_specs(pipeline: PipelineConfig) -> list[PipelineStepSpec]:
    return [pipeline.step_specs[s] for s in pipeline.steps if s in pipeline.step_specs]


def configured_autocam(config: Config) -> str:
    """Where the configured AutoCam step finds AutoCam, or "".

    The step's own path wins, as it does when the step runs; older installs
    have the path only there. ``[AUTOCAM]`` is the fallback.
    """
    pipeline = config.pipeline
    for spec in (*_active_specs(pipeline), *pipeline.step_specs.values()):
        if spec.type in _AUTOCAM_STEP_TYPES:
            path = str(spec.config.get("executable") or "").strip()
            if path:
                return path
    return (config.autocam.executable or "").strip()


def set_choice(config: Config, choice: str, *, autocam_path: str = "") -> None:
    """Point ``config``'s pipeline at ``choice``.

    ``autocam_path`` is a path to use from now on; without it the AutoCam step
    keeps its own. Step settings are kept when switching away, and the step list
    is remembered, so switching back runs the same steps in the same order.
    """
    pipeline = config.pipeline
    if choice == NONE:
        pipeline.enabled = False
        return
    if choice == CUSTOM:
        return

    active_types = {spec.type for spec in _active_specs(pipeline)}
    if choice == HOMEGROWN:
        if "ball_detect" not in active_types:
            _switch_steps(pipeline, ("ball_detect",), _homegrown_steps)
    elif choice == AUTOCAM:
        if not active_types & set(_AUTOCAM_STEP_TYPES):
            _switch_steps(pipeline, _AUTOCAM_STEP_TYPES, _autocam_steps)
        if autocam_path:
            config.autocam.executable = autocam_path
            for spec in _active_specs(pipeline):
                if spec.type in _AUTOCAM_STEP_TYPES:
                    spec.config["executable"] = autocam_path
    else:
        raise ValueError(f"unknown tracking choice: {choice!r}")
    pipeline.enabled = True


def _switch_steps(
    pipeline: PipelineConfig,
    types: tuple[str, ...],
    first_steps: Callable[[PipelineConfig], list[str]],
) -> None:
    """Run the remembered step list if it has a step of one of ``types``, else
    ``first_steps``; remember the list it replaces."""
    remembered = [s for s in pipeline.previous_steps if s in pipeline.step_specs]
    if not any(pipeline.step_specs[s].type in types for s in remembered):
        remembered = first_steps(pipeline)
    pipeline.previous_steps, pipeline.steps = pipeline.steps, remembered


def _autocam_steps(pipeline: PipelineConfig) -> list[str]:
    pipeline.step_specs.setdefault(
        "autocam", PipelineStepSpec(step_id="autocam", type="autocam")
    )
    return ["autocam"]


def _homegrown_steps(pipeline: PipelineConfig) -> list[str]:
    """The homegrown preset's steps, with the settings already in the file."""
    by_type: dict[str, PipelineStepSpec] = {}
    for spec in pipeline.step_specs.values():
        by_type.setdefault(spec.type, spec)
    steps: list[str] = []
    for spec in apply_preset(HOMEGROWN).step_specs.values():
        spec = by_type.get(spec.type, spec)
        pipeline.step_specs[spec.step_id] = spec
        steps.append(spec.step_id)
        if spec.type == "ball_detect" and "motion_analysis" in by_type:
            # Reads what ball_detect measured; the render uses it to stabilize.
            steps.append(by_type["motion_analysis"].step_id)
    return steps
