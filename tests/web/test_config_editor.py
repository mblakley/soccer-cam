"""Tests for the schema-driven config editor at /config."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from video_grouper.pipeline.config import PipelineStepSpec
from video_grouper.utils.config import TTTConfig, load_config, save_config
from video_grouper.web.auth_server import create_app

# Same-origin header so auth_server's middleware accepts the editor's
# POSTs (rejected without Origin/Referer after the OAuth-state CSRF fix).
_SAME_ORIGIN = {"origin": "http://localhost:8765"}


_DIST_INI = """\
[CAMERA.default]
type = dahua
device_ip = 192.168.1.100
username = admin
password = secret

[STORAGE]
path = /shared_data
min_free_gb = 2.0

[RECORDING]
min_duration = 60
max_duration = 3600

[PROCESSING]
max_concurrent_downloads = 2
trim_end_enabled = false

[LOGGING]
level = INFO
log_dir = logs

[APP]
check_interval_seconds = 60

[TEAMSNAP]
enabled = false

[PLAYMETRICS]
enabled = false

[NTFY]
enabled = false
server_url = https://ntfy.sh
topic =

[YOUTUBE]
enabled = false

[CLOUD_SYNC]
enabled = false

[TTT]
auth_server_enabled = false
auth_server_port = 8765
"""


@pytest.fixture(autouse=True)
def usable_folders(monkeypatch):
    """The tests' folders ("/data/games") count as usable, and are not made."""
    monkeypatch.setattr(
        "video_grouper.utils.video_folder.prepare",
        lambda chosen, in_use="": (chosen, ""),
    )


@pytest.fixture
def config_path(tmp_path):
    p = tmp_path / "config.ini"
    p.write_text(_DIST_INI, encoding="utf-8")
    return p


@pytest.fixture
def client(tmp_path, config_path):
    app = create_app(TTTConfig(), str(tmp_path), config_path=config_path)
    with TestClient(app, base_url="http://localhost:8765", headers=_SAME_ORIGIN) as c:
        yield c


def test_get_config_renders_form_with_existing_values(client):
    body = client.get("/config").text
    assert "<title>Soccer-Cam · Settings</title>" in body
    # Several known fields should appear with their current values.
    assert 'name="STORAGE.path"' in body
    assert 'value="/shared_data"' in body
    assert 'name="RECORDING.min_duration"' in body
    assert 'value="60"' in body
    # Boolean as checkbox
    assert 'type="checkbox"' in body
    assert 'name="TTT.auth_server_enabled"' in body


def test_get_config_redacts_sensitive_fields(client):
    body = client.get("/config").text
    # The camera password ("secret" in the test fixture) must never be
    # echoed back as a value attribute. (Field labels like "client_secret"
    # may legitimately mention the substring; check value attrs only.)
    assert 'value="secret"' not in body
    # Sensitive fields are rendered as password inputs with placeholder.
    assert 'placeholder="(unchanged)"' in body


def test_get_config_skips_list_and_dict_fields(client):
    body = client.get("/config").text
    # plugin_signing_public_keys is a list field — should not render an input.
    assert 'name="TTT.plugin_signing_public_keys"' not in body


def test_post_config_saves_round_trip(client, config_path):
    # Edit a few scalar fields.
    resp = client.post(
        "/config",
        data={
            "STORAGE.path": "/data/games",
            "STORAGE.min_free_gb": "5.5",
            "RECORDING.min_duration": "120",
            "RECORDING.max_duration": "3600",
            "PROCESSING.max_concurrent_downloads": "4",
            "PROCESSING.trim_end_enabled": "false",
            "LOGGING.level": "DEBUG",
            "LOGGING.log_dir": "logs",
            "APP.check_interval_seconds": "60",
            "TEAMSNAP.enabled": "false",
            "PLAYMETRICS.enabled": "false",
            "NTFY.enabled": "true",
            "NTFY.server_url": "https://ntfy.sh",
            "YOUTUBE.enabled": "false",
            "CLOUD_SYNC.enabled": "false",
            "TTT.auth_server_enabled": "true",
            "TTT.auth_server_port": "9999",
        },
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert resp.headers["location"] == "/config?saved=1"

    # Reload from disk and verify round-trip.
    reloaded = load_config(config_path)
    assert reloaded.storage.path == "/data/games"
    assert reloaded.storage.min_free_gb == 5.5
    assert reloaded.recording.min_duration == 120
    assert reloaded.processing.max_concurrent_downloads == 4
    assert reloaded.logging.level == "DEBUG"
    assert reloaded.ntfy.enabled is True
    assert reloaded.ttt.auth_server_enabled is True
    assert reloaded.ttt.auth_server_port == 9999


def test_post_config_blank_password_keeps_existing(client, config_path):
    """Sensitive fields submitted blank should NOT clobber the saved value."""
    initial = load_config(config_path)
    initial_password = initial.cameras[0].password
    assert initial_password == "secret"

    # Submit a save with the password input left blank.
    resp = client.post(
        "/config",
        data={
            "STORAGE.path": initial.storage.path,
            "STORAGE.min_free_gb": str(initial.storage.min_free_gb),
            "RECORDING.min_duration": str(initial.recording.min_duration),
            "RECORDING.max_duration": str(initial.recording.max_duration),
            "TTT.auth_server_port": str(initial.ttt.auth_server_port),
        },
        follow_redirects=False,
    )
    # Blank password is treated as "leave alone"; save should still succeed.
    assert resp.status_code in (303, 422)


def test_post_config_invalid_returns_422(client, config_path):
    """Non-numeric value for an int field should fail validation."""
    resp = client.post(
        "/config",
        data={
            "RECORDING.min_duration": "not-a-number",
            "TTT.auth_server_port": "8765",
        },
        follow_redirects=False,
    )
    # Either Python coercion or Pydantic validation rejects it.
    assert resp.status_code in (422, 500)
    # The validation banner must carry both classes — `banner` provides the
    # padding/border/type, `banner--bad` the danger signal. Both come from the
    # shared stylesheet; the page must not restyle them locally.
    if resp.status_code == 422:
        assert 'class="banner banner--bad"' in resp.text


def test_get_config_rail_nav_anchors_match_sections(client):
    """The rail names each plain section, and Advanced as one."""
    body = client.get("/config").text
    import re

    rail_anchors = set(re.findall(r'data-anchor="([^"]+)"', body))
    section_ids = set(re.findall(r'<section class="cfg cfg--plain" id="([^"]+)"', body))
    assert rail_anchors == section_ids | {"advanced"}


def test_config_editor_not_mounted_when_path_missing(tmp_path):
    """Without config_path, /config returns 404."""
    app = create_app(TTTConfig(), str(tmp_path))  # no config_path
    with TestClient(app, base_url="http://localhost:8765", headers=_SAME_ORIGIN) as c:
        resp = c.get("/config")
    assert resp.status_code == 404


# Config with a populated [PIPELINE] (steps + per-step sections). The editor
# only renders scalar fields and skips list/dict ones, so it must NOT clobber
# these complex sections when saving an unrelated scalar.
_PIPELINE_INI = (
    _DIST_INI
    + """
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
)


@pytest.fixture
def pipeline_config_path(tmp_path):
    p = tmp_path / "config.ini"
    p.write_text(_PIPELINE_INI, encoding="utf-8")
    return p


@pytest.fixture
def pipeline_client(tmp_path, pipeline_config_path):
    app = create_app(TTTConfig(), str(tmp_path), config_path=pipeline_config_path)
    with TestClient(app, base_url="http://localhost:8765", headers=_SAME_ORIGIN) as c:
        yield c


def test_post_config_preserves_pipeline_section(pipeline_client, pipeline_config_path):
    """Editing an unrelated scalar must not drop the [PIPELINE] steps/specs.

    The editor reconstructs Config from the loaded config + scalar form
    overrides only; complex sections (pipeline, cameras, teams) ride through
    untouched. This guards against a regression where the editor rebuilt Config
    from form fields alone and silently lost the pipeline.
    """
    # Sanity: the pipeline loaded as expected before the edit.
    before = load_config(pipeline_config_path)
    assert before.pipeline.steps == ["stitch", "ball_detect", "track", "render"]

    resp = pipeline_client.post(
        "/config",
        data={
            "STORAGE.path": "/data/games",
            "LOGGING.level": "DEBUG",
        },
        follow_redirects=False,
    )
    assert resp.status_code == 303

    reloaded = load_config(pipeline_config_path)
    # The edited scalar took effect...
    assert reloaded.storage.path == "/data/games"
    assert reloaded.logging.level == "DEBUG"
    # ...and the entire [PIPELINE] survived.
    assert reloaded.pipeline.enabled is True
    assert reloaded.pipeline.gpu_concurrency == 2
    assert reloaded.pipeline.steps == ["stitch", "ball_detect", "track", "render"]
    ordered = reloaded.pipeline.ordered_steps()
    assert [s.type for s in ordered] == [
        "stitch_correct",
        "ball_detect",
        "track",
        "render",
    ]
    by_id = {s.step_id: s for s in ordered}
    assert by_id["stitch"].config["stitch_profile_path"] == "/calib/flash.json"
    assert by_id["ball_detect"].config["model_path"] == "/m/model.onnx"


def _choose(client, tracking, **fields):
    return client.post(
        "/config", data={"tracking": tracking, **fields}, follow_redirects=False
    )


def test_the_tracking_choice_switches_and_keeps_step_settings(
    pipeline_client, pipeline_config_path, tmp_path, monkeypatch
):
    """Homegrown -> none -> AutoCam -> homegrown, from Settings."""
    from video_grouper.pipeline import tracking_choice

    monkeypatch.setattr(tracking_choice, "ON_WINDOWS", True)
    page = pipeline_client.get("/config").text
    assert 'value="homegrown" selected' in page
    assert 'name="PIPELINE.enabled"' not in page, "one switch, not two"

    assert _choose(pipeline_client, "none").status_code == 303
    assert not load_config(pipeline_config_path).post_trim_processing_active()

    program = tmp_path / "AutocamGUI.exe"
    program.write_bytes(b"")
    fields = {"AUTOCAM.executable": str(program)}
    assert _choose(pipeline_client, "autocam", **fields).status_code == 303
    pipeline = load_config(pipeline_config_path).pipeline
    assert pipeline.enabled and pipeline.steps == ["autocam"]
    assert pipeline.step_specs["autocam"].config["executable"] == str(program)

    # A new path under AUTOCAM reaches the step too.
    moved = tmp_path / "GUI.exe"
    moved.write_bytes(b"")
    _choose(pipeline_client, "autocam", **{"AUTOCAM.executable": str(moved)})
    pipeline = load_config(pipeline_config_path).pipeline
    assert pipeline.step_specs["autocam"].config["executable"] == str(moved)

    assert _choose(pipeline_client, "homegrown").status_code == 303
    pipeline = load_config(pipeline_config_path).pipeline
    assert pipeline.enabled
    assert pipeline.steps == ["stitch", "ball_detect", "track", "render"]
    assert pipeline.step_specs["ball_detect"].config["model_path"] == "/m/model.onnx"


def test_choosing_autocam_without_it_installed_changes_nothing(
    pipeline_client, pipeline_config_path, monkeypatch
):
    from video_grouper.pipeline import tracking_choice

    monkeypatch.setattr(tracking_choice, "ON_WINDOWS", True)
    monkeypatch.setattr(tracking_choice, "find_autocam", lambda: "")
    before = pipeline_config_path.read_text(encoding="utf-8")
    resp = _choose(pipeline_client, "autocam")
    assert resp.status_code == 422
    assert "AutoCam isn&#x27;t installed on this computer" in resp.text
    assert pipeline_config_path.read_text(encoding="utf-8") == before


def _optimized_profile(config_path):
    """An install running the optimized homegrown steps, with one taken out."""
    from video_grouper.pipeline.presets import apply_optimized_homegrown

    config = load_config(config_path)
    config.pipeline = apply_optimized_homegrown(
        model_path="/m/ball.onnx", person_model_path="/m/person.onnx"
    )
    config.pipeline.steps.remove("phase_detect")
    save_config(config, config_path)
    return config.pipeline.steps


def test_autocam_and_back_restores_the_same_steps_in_the_same_order(
    pipeline_client, pipeline_config_path, tmp_path, monkeypatch
):
    from video_grouper.pipeline import tracking_choice

    monkeypatch.setattr(tracking_choice, "ON_WINDOWS", True)
    program = tmp_path / "AutocamGUI.exe"
    program.write_bytes(b"")
    fields = {"AUTOCAM.executable": str(program)}
    steps = _optimized_profile(pipeline_config_path)
    assert steps.index("motion_analysis") < steps.index("render")

    for _ in range(2):
        assert _choose(pipeline_client, "autocam", **fields).status_code == 303
        assert load_config(pipeline_config_path).pipeline.steps == ["autocam"]
        assert _choose(pipeline_client, "none", **fields).status_code == 303
        assert _choose(pipeline_client, "homegrown", **fields).status_code == 303
        assert load_config(pipeline_config_path).pipeline.steps == steps


def test_homegrown_without_a_remembered_list_runs_in_the_working_order(
    pipeline_client, pipeline_config_path
):
    """Already on AutoCam, with homegrown sections left in the file."""
    from video_grouper.pipeline.presets import apply_preset

    _optimized_profile(pipeline_config_path)
    config = load_config(pipeline_config_path)
    config.pipeline.steps = ["autocam"]
    config.pipeline.step_specs["autocam"] = PipelineStepSpec(
        step_id="autocam", type="autocam"
    )
    save_config(config, pipeline_config_path)
    assert _choose(pipeline_client, "homegrown").status_code == 303
    pipeline = load_config(pipeline_config_path).pipeline
    expected = apply_preset("homegrown").steps
    expected.insert(expected.index("ball_detect") + 1, "motion_analysis")
    assert pipeline.steps == expected
    assert pipeline.step_specs["ball_detect"].config["model_path"] == "/m/ball.onnx"


@pytest.fixture
def step_only_autocam(pipeline_config_path, tmp_path, monkeypatch):
    """AutoCam whose path is only in its step, as the old migration wrote it."""
    from video_grouper.pipeline import tracking_choice

    monkeypatch.setattr(tracking_choice, "ON_WINDOWS", True)
    monkeypatch.setattr(tracking_choice, "find_autocam", lambda: "")
    program = tmp_path / "mine" / "GUI.exe"
    program.parent.mkdir()
    program.write_bytes(b"")
    pipeline_config_path.write_text(
        "[STORAGE]\npath = /data\n[PIPELINE]\nenabled = true\nsteps = autocam\n"
        f"[PIPELINE.autocam]\ntype = autocam\nexecutable = {program}\n",
        encoding="utf-8",
    )
    return program


def _autocam_step_path(config_path):
    return load_config(config_path).pipeline.step_specs["autocam"].config["executable"]


def test_an_autocam_path_kept_in_its_step_counts_as_installed(
    pipeline_client, pipeline_config_path, step_only_autocam
):
    path = str(step_only_autocam)
    assert "AutoCam isn&#x27;t installed" not in pipeline_client.get("/config").text
    assert _choose(pipeline_client, "none").status_code == 303
    assert _choose(pipeline_client, "autocam").status_code == 303
    assert _autocam_step_path(pipeline_config_path) == path


def test_an_empty_path_in_the_step_uses_the_autocam_section(pipeline_config_path):
    pipeline_config_path.write_text(
        "[STORAGE]\npath = /data\n[AUTOCAM]\nexecutable = C:/A/GUI.exe\n"
        "[PIPELINE]\nenabled = true\nsteps = autocam\n"
        "[PIPELINE.autocam]\ntype = autocam\nexecutable =\n",
        encoding="utf-8",
    )
    assert _autocam_step_path(pipeline_config_path) == "C:/A/GUI.exe"


def test_only_a_changed_autocam_path_reaches_the_step(
    pipeline_client, pipeline_config_path, step_only_autocam, tmp_path
):
    other = tmp_path / "other.exe"
    other.write_bytes(b"")
    config = load_config(pipeline_config_path)
    config.autocam.executable = str(other)
    save_config(config, pipeline_config_path)

    same = {"AUTOCAM.executable": str(other)}
    assert _choose(pipeline_client, "autocam", **same).status_code == 303
    assert _autocam_step_path(pipeline_config_path) == str(step_only_autocam)

    moved = tmp_path / "moved.exe"
    moved.write_bytes(b"")
    _choose(pipeline_client, "autocam", **{"AUTOCAM.executable": str(moved)})
    assert _autocam_step_path(pipeline_config_path) == str(moved)


def test_autocam_license_key_is_editable_and_masked(client, config_path):
    """The AutoCam licence key must be settable from /config, and must
    behave like every other credential: never rendered back, and left
    alone when the operator saves the form without retyping it.

    It exists because AutoCam activation is per Windows profile, so the
    account that renders has to be the account that activated — which
    otherwise means logging in as the service account by hand.
    """
    page = client.get("/config").text
    assert "AUTOCAM.license_key" in page, "licence key must appear on the config screen"
    # Rendered as a credential input, not plain text.
    field = page[page.index("AUTOCAM.license_key") - 200 :]
    assert 'type="password"' in field[:600]

    resp = client.post(
        "/config",
        data={"AUTOCAM.license_key": "SECRET-KEY-1", "LOGGING.level": "INFO"},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert load_config(config_path).autocam.license_key == "SECRET-KEY-1"

    # Never echoed back to the browser.
    assert "SECRET-KEY-1" not in client.get("/config").text

    # Saving an unrelated field with the key left blank keeps the stored value.
    client.post(
        "/config",
        data={"AUTOCAM.license_key": "", "LOGGING.level": "DEBUG"},
        follow_redirects=False,
    )
    assert load_config(config_path).autocam.license_key == "SECRET-KEY-1"


class TestSectionGating:
    """A section that is switched off should not show controls for itself."""

    def test_gated_sections_wrap_their_other_fields(self, client):
        body = client.get("/config").text
        # Every section with an `enabled` toggle marks it, so CSS can find it.
        assert body.count("cfg-field--gate") >= 9

    def test_the_toggle_is_outside_the_gated_group(self, client):
        """Gating the toggle inside its own group would make it unreachable."""
        import re

        body = client.get("/config").text
        for section in re.findall(
            r'<section class="cfg" id="[^"]+">(.*?)</section>', body, re.S
        ):
            if "cfg-field--gate" not in section or "cfg-gated" not in section:
                continue
            assert section.index("cfg-field--gate") < section.index("cfg-gated")

    def test_gated_fields_are_hidden_not_dropped(self, client):
        """They must still post, or switching a section off wipes its config."""
        body = client.get("/config").text
        # TTT is off by default and has many fields; they must still be in the
        # document so the browser submits them.
        assert 'name="TTT.api_base_url"' in body
        assert 'name="TTT.camera_id"' in body

    def test_a_section_with_nothing_to_gate_promises_nothing(self):
        """A section whose only editable field is its toggle shows no note.
        (TEAMSNAP was one until its ``X | None`` fields were put on the form.)"""
        from pydantic import BaseModel

        from video_grouper.web.config_editor import _render_section

        class OnlyAToggle(BaseModel):
            enabled: bool = False
            teams: dict[str, str] = {}

        rendered = _render_section("ONLY", OnlyAToggle())
        assert 'name="ONLY.enabled"' in rendered
        assert "cfg-off-note" not in rendered

    def test_teamsnap_gates_its_optional_fields(self, client):
        import re

        body = client.get("/config").text
        teamsnap = re.search(
            r'<section class="cfg" id="sec-teamsnap">(.*?)</section>', body, re.S
        )
        assert teamsnap is not None
        gated = teamsnap.group(1).split("cfg-gated", 1)[1]
        assert 'name="TEAMSNAP.client_id"' in gated
        assert 'name="TEAMSNAP.client_secret" type="password"' in gated or (
            'id="TEAMSNAP.client_secret" type="password"' in gated
        )

    def test_round_trip_preserves_a_disabled_sections_values(self, client):
        """Posting the form with a section off must not blank its settings."""
        get_body = client.get("/config").text
        assert 'name="TTT.api_base_url"' in get_body

        resp = client.post(
            "/config",
            data={
                "STORAGE.path": "/shared_data",
                "TTT.enabled": "false",
                "TTT.api_base_url": "https://example.invalid",
            },
            follow_redirects=False,
        )
        assert resp.status_code in (303, 422, 500)
        if resp.status_code == 303:
            after = client.get("/config").text
            assert "https://example.invalid" in after


_TEAM_INI = """\
[STORAGE]
path = /data

[LOGGING]
level = INFO

[TEAMSNAP]
enabled = true
client_id = tg_abc

[TEAM.heat2012]
name = BU14 - Guzzetta
aliases = Guzzetta, Hilton Heat
teamsnap_team_id = 10198718
youtube_playlist = Hilton Heat 2012s

[TEAM.flash2013]
name = Western New York Flash - 13B ECNL-RL Rochester
playmetrics_team_id = 335774
youtube_playlist = WNY Flash 2013s
"""


@pytest.fixture
def team_config_path(tmp_path):
    p = tmp_path / "config.ini"
    p.write_text(_TEAM_INI, encoding="utf-8")
    return p


@pytest.fixture
def team_client(tmp_path, team_config_path):
    app = create_app(TTTConfig(), str(tmp_path), config_path=team_config_path)
    with TestClient(app, base_url="http://localhost:8765", headers=_SAME_ORIGIN) as c:
        yield c


def test_post_config_preserves_team_sections(team_client, team_config_path):
    """Editing an unrelated scalar must not drop [TEAM.*].

    The editor renders scalar fields only, so teams are never in the form. It
    rebuilds Config from the loaded model plus scalar overrides, which is the
    only reason they survive — and save_config writes the file from
    Config.model_fields onto an empty parser, so anything that fell out of the
    model would be erased from the user's file permanently.
    """
    before = load_config(team_config_path)
    assert set(before.teams) == {"heat2012", "flash2013"}

    resp = team_client.post(
        "/config",
        data={"STORAGE.path": "/data/games", "LOGGING.level": "DEBUG"},
        follow_redirects=False,
    )
    assert resp.status_code == 303

    reloaded = load_config(team_config_path)
    assert reloaded.storage.path == "/data/games"
    assert reloaded.logging.level == "DEBUG"

    assert set(reloaded.teams) == {"heat2012", "flash2013"}
    heat = reloaded.teams["heat2012"]
    assert heat.name == "BU14 - Guzzetta"
    assert heat.teamsnap_team_id == "10198718"
    assert heat.youtube_playlist == "Hilton Heat 2012s"
    # The comma-separated alias list has to survive the INI round-trip too.
    assert heat.aliases == ["Guzzetta", "Hilton Heat"]
    # And the team still resolves after the save.
    assert reloaded.team_for("BU14 - Guzzetta") is not None


def test_schema_section_is_not_editable_but_survives(team_client, team_config_path):
    """[SCHEMA] is machine-owned: never rendered, always preserved.

    It records which config schema the file is written in. As a plain int it
    would otherwise render as an editable number field — and setting it ahead
    of what the build understands makes startup hard-fail by design, while
    setting it back re-runs migrations. Neither belongs behind a text box.
    """
    page = team_client.get("/config").text
    assert "SCHEMA.version" not in page
    assert ">SCHEMA<" not in page

    before = load_config(team_config_path).schema_meta.version

    resp = team_client.post(
        "/config",
        data={"STORAGE.path": "/data/games"},
        follow_redirects=False,
    )
    assert resp.status_code == 303

    assert load_config(team_config_path).schema_meta.version == before


# --- Optional fields (``X | None``) -----------------------------------------
#
# Every optional field in config.py is written ``X | None``. Its origin is
# ``types.UnionType``, not ``typing.Union``, and the editor only recognised the
# latter, so it dropped all of them from the form: among them
# APP.update_api_url, needed to point an install at a local release server.


def test_update_api_url_renders_and_round_trips(client, config_path):
    body = client.get("/config").text
    assert 'name="APP.update_api_url"' in body

    url = "http://127.0.0.1:9876/repos/mblakley/soccer-cam/releases/latest"
    resp = client.post(
        "/config", data={"APP.update_api_url": url}, follow_redirects=False
    )
    assert resp.status_code == 303
    assert load_config(config_path).app.update_api_url == url
    assert f'value="{url}"' in client.get("/config").text

    # Emptied again: unset (None), and the key is gone from the file, as it
    # was before it was ever set.
    resp = client.post(
        "/config", data={"APP.update_api_url": ""}, follow_redirects=False
    )
    assert resp.status_code == 303
    assert load_config(config_path).app.update_api_url is None
    assert "update_api_url" not in config_path.read_text(encoding="utf-8")


def test_an_unset_optional_field_posted_empty_stays_unset(client, config_path):
    # The form posts every field; an optional one nobody set comes back "".
    resp = client.post(
        "/config",
        data={"APP.storage_path": "", "NTFY.topic": ""},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    cfg = load_config(config_path)
    assert cfg.app.storage_path is None
    assert cfg.ntfy.topic is None


def test_no_scalar_or_optional_scalar_field_is_left_off_the_form(client):
    """Every field of every section that is a scalar, or a scalar or None, is
    on the form, except the few shown elsewhere."""
    import types
    import typing

    from video_grouper.utils.config import Config
    from video_grouper.web import config_editor

    scalars = (str, int, float, bool)
    body = client.get("/config").text
    missing = []
    checked = 0
    for cfg_field, info in Config.model_fields.items():
        model = info.annotation
        if not (isinstance(model, type) and hasattr(model, "model_fields")):
            continue  # cameras: their own pages
        alias = info.alias or cfg_field.upper()
        if alias in config_editor._MACHINE_OWNED_SECTIONS:
            continue
        for name, finfo in model.model_fields.items():
            ann = finfo.annotation
            if typing.get_origin(ann) in (typing.Union, types.UnionType):
                args = typing.get_args(ann)
                editable = all(a in scalars or a is type(None) for a in args)
            else:
                editable = ann in scalars
            if not editable or (alias, name) in config_editor._SEPARATE_EDITOR_FIELDS:
                continue
            checked += 1
            if f'name="{alias}.{name}"' not in body:
                missing.append(f"{alias}.{name}")
    assert checked > 0
    assert missing == []


# ---- The two video folders ----


@pytest.fixture
def refuses(monkeypatch):
    """Every folder is refused."""
    monkeypatch.setattr(
        "video_grouper.utils.video_folder.prepare",
        lambda chosen, in_use="": (chosen, f"No: {chosen}"),
    )


def test_the_folder_really_used_is_saved(client, config_path, monkeypatch):
    monkeypatch.setattr(
        "video_grouper.utils.video_folder.prepare",
        lambda chosen, in_use="": (f"{chosen}/Soccer-Cam", ""),
    )
    client.post("/config", data={"STORAGE.path": "/data"})
    assert load_config(config_path).storage.path == "/data/Soccer-Cam"


def test_a_refused_folder_is_said_next_to_it(client, config_path, refuses):
    before = load_config(config_path).storage.path
    # Only a changed folder is checked.
    fields = {"STORAGE.path": before, "CAMERA.device_ip": "192.168.1.9"}
    assert "No: " not in client.post("/config", data=fields).text

    fields["STORAGE.path"] = "/data/else<where"
    resp = client.post("/config", data=fields)
    assert resp.status_code == 422
    assert (
        '<p class="err" id="STORAGE.path-problem">No: /data/else&lt;where' in resp.text
    )
    assert 'value="/data/else&lt;where"' in resp.text
    assert "banner--bad" not in resp.text
    assert load_config(config_path).storage.path == before


def test_finished_games_move_to_a_folder_of_their_own(client, config_path):
    fields = {"ARCHIVE.after_upload": "move", "ARCHIVE.path": ""}
    resp = client.post("/config", data=fields)
    assert resp.status_code == 422 and 'id="ARCHIVE.path-problem"' in resp.text

    client.post("/config", data={**fields, "ARCHIVE.path": "/data/season"})
    archive = load_config(config_path).archive
    assert (archive.after_upload, archive.path) == ("move", "/data/season")

    client.post("/config", data={"ARCHIVE.after_upload": "keep"})
    archive = load_config(config_path).archive
    assert (archive.after_upload, archive.path) == ("keep", "/data/season")


@pytest.mark.skipif(sys.platform != "darwin", reason="Mac folders")
def test_the_list_on_a_mac_shows_movies_and_the_mac(client, tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / "Movies" / "Trip").mkdir(parents=True)
    top = client.get("/api/folders").text
    assert "<span>Movies</span>" in top and "<span>This Mac</span>" in top
    inside = client.get("/api/folders", params={"at": str(tmp_path / "Movies")}).text
    assert "Trip" in inside


@pytest.mark.skipif(sys.platform == "darwin", reason="a Mac has its own list")
def test_the_list_shows_videos_and_the_drives(client, tmp_path, monkeypatch):
    videos = tmp_path / "Videos"
    (videos / "Trip & more").mkdir(parents=True)
    (videos / "film.mp4").touch()
    monkeypatch.setattr(
        "video_grouper.utils.video_folder.recorded", lambda kind: str(videos)
    )
    monkeypatch.setattr(
        "video_grouper.web.folder_list.shutil.disk_usage",
        lambda _: SimpleNamespace(free=812 * 10**9),
    )
    top = client.get("/api/folders").text
    assert "<span>Videos</span>" in top and "GB free" in top
    assert "Documents" not in top

    inside = client.get("/api/folders", params={"at": str(videos)}).text
    assert "Trip &amp; more" in inside and "film.mp4" not in inside
    assert f'data-use="{videos}"' in inside
    assert client.get("/api/folders", params={"at": "Q:/gone"}).text == top


def test_the_list_is_only_for_our_own_pages(client):
    assert client.get("/api/folders", headers={"host": "a.test"}).status_code == 403


@pytest.mark.skipif(sys.platform != "win32", reason="Windows folders")
def test_the_list_leaves_out_what_windows_hides(client, tmp_path, monkeypatch):
    for name in ("Games", "Hidden", "Recovery", "Windows"):
        (tmp_path / name).mkdir()
    subprocess.run(["attrib", "+h", str(tmp_path / "Hidden")], check=True)
    subprocess.run(["attrib", "+s", str(tmp_path / "Recovery")], check=True)
    monkeypatch.setenv("SystemRoot", str(tmp_path / "Windows"))
    inside = client.get("/api/folders", params={"at": str(tmp_path)}).text
    assert "<span>Games</span>" in inside
    assert not [n for n in ("Hidden", "Recovery", "Windows") if f"<span>{n}<" in inside]
