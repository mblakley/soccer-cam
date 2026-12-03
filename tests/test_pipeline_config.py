"""Tests for [PIPELINE] config load/save round-trip + legacy migration."""

from __future__ import annotations

import textwrap

from video_grouper.pipeline.config import (
    PipelineConfig,
    migrate_ball_tracking_to_pipeline,
)
from video_grouper.utils.config import load_config, save_config
from video_grouper.utils.config_migrations import migrate_config_file

_REQUIRED_SECTIONS = """\
[STORAGE]
path = /data
[RECORDING]
[PROCESSING]
[LOGGING]
[APP]
[TEAMSNAP]
[PLAYMETRICS]
[NTFY]
[YOUTUBE]
"""

_PIPELINE_INI = """\
[PIPELINE]
enabled = true
gpu_concurrency = 2
steps = stitch, ball_detect, track, render

[PIPELINE.stitch]
type = stitch_correct
stitch_profile_path = /calib/flash.json

[PIPELINE.ball_detect]
type = ball_detect
model_path = /m/model.onnx
detect_confidence = 0.5

[PIPELINE.track]
type = track
track_kalman_gate = 300

[PIPELINE.render]
type = render
render_output_width = 1920
"""


def _write(tmp_path, text, name="config.ini"):
    p = tmp_path / name
    p.write_text(textwrap.dedent(text), encoding="utf-8")
    return p


def _load_legacy(path):
    """Load a pre-pipeline config the way the app now does.

    [BALL_TRACKING] -> [PIPELINE] used to be folded in by load_config on every
    single load. It is schema migration v1 now: applied once at startup and
    written back to disk. These tests therefore migrate first, which also
    proves the migration does exactly what the old shim did.
    """
    migrate_config_file(path)
    return load_config(path)


def test_load_pipeline_section(tmp_path):
    cfg = load_config(_write(tmp_path, _REQUIRED_SECTIONS + _PIPELINE_INI))
    pc = cfg.pipeline
    assert pc.enabled is True
    assert pc.gpu_concurrency == 2

    ordered = pc.ordered_steps()
    assert [s.step_id for s in ordered] == ["stitch", "ball_detect", "track", "render"]
    assert [s.type for s in ordered] == [
        "stitch_correct",
        "ball_detect",
        "track",
        "render",
    ]
    assert ordered[0].config["stitch_profile_path"] == "/calib/flash.json"
    assert ordered[1].config["model_path"] == "/m/model.onnx"
    assert ordered[1].config["detect_confidence"] == "0.5"  # raw until create_step


def test_pipeline_round_trips(tmp_path):
    cfg = load_config(_write(tmp_path, _REQUIRED_SECTIONS + _PIPELINE_INI))
    out_path = tmp_path / "saved.ini"
    save_config(cfg, out_path)
    reloaded = load_config(out_path)

    assert reloaded.pipeline.enabled is True
    assert reloaded.pipeline.gpu_concurrency == 2
    assert reloaded.pipeline.steps == ["stitch", "ball_detect", "track", "render"]
    orig = {s.step_id: (s.type, s.config) for s in cfg.pipeline.ordered_steps()}
    back = {s.step_id: (s.type, s.config) for s in reloaded.pipeline.ordered_steps()}
    assert orig == back


def test_missing_pipeline_defaults_to_disabled(tmp_path):
    cfg = load_config(_write(tmp_path, _REQUIRED_SECTIONS))
    assert cfg.pipeline.enabled is False
    assert cfg.pipeline.ordered_steps() == []
    # round-trips a default [PIPELINE] without error
    out_path = tmp_path / "saved.ini"
    save_config(cfg, out_path)
    assert load_config(out_path).pipeline.enabled is False


def test_per_team_section_no_longer_defines_anything(tmp_path):
    ini = _REQUIRED_SECTIONS + _PIPELINE_INI + "\n[PIPELINE.PER_TEAM]\nflash = stitch\n"
    cfg = load_config(_write(tmp_path, ini))
    # [PIPELINE.PER_TEAM] never worked: ordered_steps ignored its team
    # argument and the team name was always None. Migration v2 moves it to
    # [TEAM.<key>] pipeline, so the old section defines nothing.
    assert not hasattr(cfg.pipeline, "per_team")
    out_path = tmp_path / "saved.ini"
    save_config(cfg, out_path)
    assert not hasattr(load_config(out_path).pipeline, "per_team")


def test_migrate_autocam():
    out = migrate_ball_tracking_to_pipeline(
        {
            "provider": "autocam_gui",
            "enabled": "true",
            "AUTOCAM_GUI": {"executable": "C:/once/GUI.exe"},
        }
    )
    assert out["steps"] == ["autocam"]
    assert out["step_specs"]["autocam"]["type"] == "autocam"
    assert out["step_specs"]["autocam"]["config"]["executable"] == "C:/once/GUI.exe"
    # migrated dict validates as a PipelineConfig
    pc = PipelineConfig.model_validate(out)
    assert [s.type for s in pc.ordered_steps()] == ["autocam"]


def test_migrate_homegrown_splits_fields_per_step():
    out = migrate_ball_tracking_to_pipeline(
        {
            "provider": "homegrown",
            "enabled": "true",
            "HOMEGROWN": {
                "stages": "stitch_correct, detect, track, render",
                "stitch_profile_path": "/p.json",
                "model_key": "video.ball",
                "detect_confidence": "0.45",
                "track_kalman_gate": "200",
                "render_output_width": "1920",
            },
        }
    )
    assert out["steps"] == [
        "stitch_correct",
        "ball_detect",
        "ball_select",
        "plan_camera",
        "render",
    ]
    specs = out["step_specs"]
    assert specs["stitch_correct"]["config"] == {"stitch_profile_path": "/p.json"}
    # detect gets only detect fields, not track/render fields
    assert specs["ball_detect"]["config"] == {
        "model_key": "video.ball",
        "detect_confidence": "0.45",
    }
    # legacy Kalman-gate tunables have no analogue in the selection stack
    assert specs["ball_select"]["config"] == {}
    assert specs["plan_camera"]["config"] == {}
    assert specs["render"]["config"] == {"render_output_width": "1920"}
    pc = PipelineConfig.model_validate(out)
    assert [s.type for s in pc.ordered_steps()] == [
        "stitch_correct",
        "ball_detect",
        "ball_select",
        "plan_camera",
        "render",
    ]


def test_migrate_unknown_provider_returns_none():
    assert migrate_ball_tracking_to_pipeline({"provider": "something_else"}) is None
    assert migrate_ball_tracking_to_pipeline({}) is None
    assert migrate_ball_tracking_to_pipeline(None) is None


_MISSING_TYPE = """\
[PIPELINE]
enabled = true
steps = ball_detect, bad

[PIPELINE.ball_detect]
type = ball_detect
model_path = /m.onnx

[PIPELINE.bad]
model_path = /x.onnx
"""


def test_missing_type_section_skipped_not_fatal(tmp_path):
    # A [PIPELINE.<id>] without `type` must not brick the whole config load.
    cfg = load_config(_write(tmp_path, _REQUIRED_SECTIONS + _MISSING_TYPE))
    assert cfg.storage.path == "/data"  # rest of config still loaded
    assert [s.step_id for s in cfg.pipeline.ordered_steps()] == ["ball_detect"]


_PER_TEAM_AS_STEP = """\
[PIPELINE]
enabled = true
steps = PER_TEAM

[PIPELINE.PER_TEAM]
flash = autocam
"""


def test_per_team_is_reserved_not_a_step(tmp_path):
    cfg = load_config(_write(tmp_path, _REQUIRED_SECTIONS + _PER_TEAM_AS_STEP))
    assert not hasattr(cfg.pipeline, "per_team")
    assert cfg.pipeline.ordered_steps() == []  # PER_TEAM never becomes a step


_UNDEFINED_STEP = """\
[PIPELINE]
enabled = true
steps = ball_detect, ghost

[PIPELINE.ball_detect]
type = ball_detect
model_path = /m.onnx
"""


def test_undefined_step_id_skipped(tmp_path):
    cfg = load_config(_write(tmp_path, _REQUIRED_SECTIONS + _UNDEFINED_STEP))
    assert [s.step_id for s in cfg.pipeline.ordered_steps()] == ["ball_detect"]


_EMPTY_STEP_CONFIG = """\
[PIPELINE]
enabled = true
steps = track

[PIPELINE.track]
type = track
"""


def test_step_with_no_config_round_trips(tmp_path):
    cfg = load_config(_write(tmp_path, _REQUIRED_SECTIONS + _EMPTY_STEP_CONFIG))
    assert cfg.pipeline.ordered_steps()[0].config == {}
    out_path = tmp_path / "saved.ini"
    save_config(cfg, out_path)
    reloaded = load_config(out_path)
    assert reloaded.pipeline.ordered_steps()[0].type == "track"
    assert reloaded.pipeline.ordered_steps()[0].config == {}


def test_migrate_drops_legacy_per_team_and_carries_disabled():
    out = migrate_ball_tracking_to_pipeline(
        {
            "provider": "autocam_gui",
            "enabled": "false",
            "AUTOCAM_GUI": {"executable": "g.exe"},
            "PER_TEAM": {"flash": "homegrown"},  # stale provider name
        }
    )
    assert "PER_TEAM" not in out
    pc = PipelineConfig.model_validate(out)
    assert pc.enabled is False
    assert not hasattr(pc, "per_team")


_BALL_TRACKING_LEGACY = """\
[BALL_TRACKING]
enabled = true
provider = autocam_gui

[BALL_TRACKING.AUTOCAM_GUI]
executable = once.exe
"""


def test_explicit_pipeline_wins_over_legacy_ball_tracking(tmp_path):
    # When BOTH [BALL_TRACKING] and an explicit [PIPELINE] are present, the
    # pipeline wins and the legacy [BALL_TRACKING] section is dropped (it is no
    # longer a Config field). Migration only fires when [PIPELINE] is absent.
    ini = _REQUIRED_SECTIONS + _BALL_TRACKING_LEGACY + _PIPELINE_INI
    cfg = load_config(_write(tmp_path, ini))
    assert not hasattr(cfg, "ball_tracking")
    assert cfg.pipeline.enabled is True

    out_path = tmp_path / "saved.ini"
    save_config(cfg, out_path)
    reloaded = load_config(out_path)
    assert not hasattr(reloaded, "ball_tracking")
    assert [s.type for s in reloaded.pipeline.ordered_steps()] == [
        "stitch_correct",
        "ball_detect",
        "track",
        "render",
    ]


_BALL_TRACKING_HOMEGROWN_ONLY = """\
[BALL_TRACKING]
enabled = true
provider = homegrown

[BALL_TRACKING.HOMEGROWN]
stages = stitch_correct, detect, track, render
stitch_profile_path = /calib/flash.json
detect_confidence = 0.45
track_kalman_gate = 200
render_output_width = 1920
"""


def test_load_migrates_ball_tracking_when_no_pipeline_section(tmp_path):
    # A pre-pipeline install (only [BALL_TRACKING], no [PIPELINE]) must
    # auto-adopt the config-driven pipeline at load time.
    cfg = _load_legacy(
        _write(tmp_path, _REQUIRED_SECTIONS + _BALL_TRACKING_HOMEGROWN_ONLY)
    )
    pc = cfg.pipeline
    assert pc.enabled is True
    assert pc.is_active() is True
    ordered = pc.ordered_steps()
    assert [s.type for s in ordered] == [
        "stitch_correct",
        "ball_detect",
        "ball_select",
        "plan_camera",
        "render",
    ]
    # per-step fields split correctly through migration.
    by_id = {s.step_id: s for s in ordered}
    assert by_id["stitch_correct"].config["stitch_profile_path"] == "/calib/flash.json"
    assert by_id["ball_detect"].config["detect_confidence"] == "0.45"
    # The legacy [BALL_TRACKING] section is no longer a Config field — it is
    # consumed by migration and dropped before model_validate.
    assert not hasattr(cfg, "ball_tracking")


_BALL_TRACKING_AUTOCAM_ONLY = """\
[BALL_TRACKING]
enabled = true
provider = autocam_gui

[BALL_TRACKING.AUTOCAM_GUI]
executable = C:/once/GUI.exe
"""


def test_load_migrates_autocam_gui_when_no_pipeline_section(tmp_path):
    cfg = _load_legacy(
        _write(tmp_path, _REQUIRED_SECTIONS + _BALL_TRACKING_AUTOCAM_ONLY)
    )
    assert cfg.pipeline.is_active() is True
    ordered = cfg.pipeline.ordered_steps()
    assert [s.type for s in ordered] == ["autocam"]
    assert ordered[0].config["executable"] == "C:/once/GUI.exe"


def test_load_does_not_migrate_when_pipeline_section_present(tmp_path):
    # An explicit [PIPELINE] section — even one with steps — must win and the
    # BALL_TRACKING dict must NOT be migrated on top of it.
    ini = _REQUIRED_SECTIONS + _BALL_TRACKING_HOMEGROWN_ONLY + _PIPELINE_INI
    cfg = load_config(_write(tmp_path, ini))
    # PIPELINE steps come from the explicit [PIPELINE.*] sections, in that order.
    assert [s.step_id for s in cfg.pipeline.ordered_steps()] == [
        "stitch",
        "ball_detect",
        "track",
        "render",
    ]


def test_load_no_ball_tracking_no_pipeline_stays_disabled(tmp_path):
    # No [BALL_TRACKING] and no [PIPELINE] -> nothing to migrate.
    cfg = load_config(_write(tmp_path, _REQUIRED_SECTIONS))
    assert cfg.pipeline.is_active() is False
    assert cfg.pipeline.ordered_steps() == []


_AUTOCAM_SECTION = """\
[AUTOCAM]
executable = C:/once/AutocamGUI.exe
license_key = KEY-FROM-CONFIG-SCREEN
"""


def test_autocam_section_feeds_the_autocam_step(tmp_path):
    """[AUTOCAM] is the operator-facing home for installation settings.

    It exists because the /config editor only renders scalar fields of
    top-level sections — pipeline step specs are nested and never appear.
    The values have to reach the step that actually runs AutoCam.
    """
    cfg = _load_legacy(
        _write(
            tmp_path,
            _REQUIRED_SECTIONS + _AUTOCAM_SECTION + _BALL_TRACKING_AUTOCAM_ONLY,
        )
    )
    step = cfg.pipeline.ordered_steps()[0]
    assert step.type == "autocam"
    assert step.config["license_key"] == "KEY-FROM-CONFIG-SCREEN"


def test_step_spec_value_wins_over_autocam_section(tmp_path):
    """A step that names its own executable keeps it — the section only
    fills gaps, so an explicit per-step choice is never overwritten."""
    ini = (
        _REQUIRED_SECTIONS
        + _AUTOCAM_SECTION
        + textwrap.dedent(
            """\
        [PIPELINE]
        enabled = true
        steps = autocam
        [PIPELINE.autocam]
        type = autocam
        executable = D:/other/AutocamGUI.exe
        """
        )
    )
    step = load_config(_write(tmp_path, ini)).pipeline.ordered_steps()[0]
    assert step.config["executable"] == "D:/other/AutocamGUI.exe"
    # ...but the licence key it didn't specify still comes through.
    assert step.config["license_key"] == "KEY-FROM-CONFIG-SCREEN"


def test_no_autocam_section_changes_nothing(tmp_path):
    cfg = _load_legacy(
        _write(tmp_path, _REQUIRED_SECTIONS + _BALL_TRACKING_AUTOCAM_ONLY)
    )
    assert "license_key" not in cfg.pipeline.ordered_steps()[0].config


def test_autocam_section_survives_save_round_trip(tmp_path):
    path = _write(tmp_path, _REQUIRED_SECTIONS + _AUTOCAM_SECTION)
    cfg = load_config(path)
    assert cfg.autocam.license_key == "KEY-FROM-CONFIG-SCREEN"
    save_config(cfg, path)
    assert load_config(path).autocam.license_key == "KEY-FROM-CONFIG-SCREEN"


def test_empty_public_model_url_survives_load_and_save(tmp_path):
    """`public_model_url =` in config.ini turns the public model off. The empty
    value must reach the step through load and a save/reload, not fall back to
    the step's default URL."""
    import video_grouper.pipeline.register_steps  # noqa: F401
    from video_grouper.pipeline import create_step

    ini = _REQUIRED_SECTIONS + textwrap.dedent(
        """\
        [PIPELINE]
        enabled = true
        steps = field_detect, ball_detect

        [PIPELINE.field_detect]
        type = field_detect
        public_model_url =

        [PIPELINE.ball_detect]
        type = ball_detect
        public_model_url =
        """
    )
    cfg = load_config(_write(tmp_path, ini))
    out_path = tmp_path / "saved.ini"
    save_config(cfg, out_path)
    for loaded in (cfg, load_config(out_path)):
        for spec in loaded.pipeline.ordered_steps():
            assert spec.config["public_model_url"] == ""
            assert create_step(spec.type, spec.config).config.public_model_url == ""
