"""Tests for the onboarding wizard at /setup/*."""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from video_grouper.api_integrations.ttt_api import (
    TTTApiClient,
    resolve_api_base_url,
    saved_session_path,
)
from video_grouper.utils.config import (
    TTTConfig,
    create_default_config,
    load_config,
    save_config,
)
from video_grouper.web.auth_server import create_app
from video_grouper.web.setup.state import cookie_name, discard

# Same-origin Origin header so auth_server's middleware accepts the
# wizard's POSTs (host_and_origin_check rejects state-changing requests
# with no Origin/Referer).
_SAME_ORIGIN = {"origin": "http://localhost:8765"}


@pytest.fixture(autouse=True)
def usable_folders(monkeypatch):
    """The tests' folders ("/data/games") count as usable, and are not made."""
    monkeypatch.setattr(
        "video_grouper.utils.video_folder.prepare",
        lambda chosen, in_use="": (chosen, ""),
    )


@pytest.fixture(autouse=True)
def cameras_answer(monkeypatch):
    """No test asks the real network: a Dahua answers at .50, a Reolink elsewhere."""
    from video_grouper.cameras import discovery

    async def identify(ip, username, password):
        make = "dahua" if ip.endswith(".50") else "reolink"
        return make, discovery.DiscoveredCamera(
            ip=ip,
            name="",
            model="",
            mac="",
            firmware="",
            serial="",
            manufacturer=make.title(),
        )

    async def yes(address):
        return True

    monkeypatch.setattr(discovery, "identify_camera", identify)
    monkeypatch.setattr(discovery, "anything_answers", yes)


@pytest.fixture
def config_path(tmp_path):
    # Wizard is the path users hit when there's no config yet, so the
    # fixture intentionally doesn't create one upfront.
    return tmp_path / "config.ini"


@pytest.fixture
def client(tmp_path, config_path):
    app = create_app(TTTConfig(), str(tmp_path), config_path=config_path)
    with TestClient(app, base_url="http://localhost:8765", headers=_SAME_ORIGIN) as c:
        yield c


def _write_test_sign_in(storage, *, refresh=True, endpoint=""):
    api_base_url = resolve_api_base_url(endpoint)
    token = saved_session_path(storage, api_base_url)
    token.parent.mkdir(parents=True)
    token.write_text(
        json.dumps(
            {
                "api_base_url": api_base_url,
                "access_token": "test.e30.test",
                "expires_at": 1,
                "refresh_token": "test-refresh" if refresh else "",
            }
        ),
        encoding="utf-8",
    )


def test_setup_and_settings_save_only_a_managed_recording_team(
    client, config_path, tmp_path, monkeypatch
):
    _write_test_sign_in(tmp_path)
    monkeypatch.setattr(
        TTTApiClient,
        "get_team_assignments",
        lambda _: [
            {"team_id": "team-1", "team_name": "First Team"},
            {"team_id": "team-2", "team_name": "Selected & Team"},
        ],
    )
    client.get("/setup/welcome")
    client.post("/setup/storage", data={"storage_path": str(tmp_path)})
    client.post("/setup/camera/skip")
    page = client.get("/setup/ttt")
    assert 'value="team-1" selected' not in page.text
    assert 'value="team-2">Selected &amp; Team' in page.text
    blocked = client.post("/setup/ttt", data={"team_id": "different-team"})
    assert blocked.status_code == 422
    response = client.post(
        "/setup/ttt", data={"team_id": "team-2"}, follow_redirects=False
    )
    assert response.headers["location"] == "/setup/youtube"
    assert "Selected &amp; Team" in client.get("/setup/summary").text
    assert client.post("/setup/finish", follow_redirects=False).status_code == 303
    assert load_config(config_path).ttt.team_id == "team-2"

    settings = client.get("/config")
    assert 'href="/setup/ttt/team">Recording team' in settings.text
    assert 'name="TTT.team_id"' not in settings.text
    assert 'value="team-2" selected' in client.get("/setup/ttt/team").text
    rejected = client.post("/setup/ttt/team", data={"team_id": "different-team"})
    assert rejected.status_code == 422
    assert load_config(config_path).ttt.team_id == "team-2"
    response = client.post(
        "/setup/ttt/team", data={"team_id": "team-1"}, follow_redirects=False
    )
    assert response.headers["location"] == "/config?saved=1"
    assert load_config(config_path).ttt.team_id == "team-1"

    shared_path = "/setup/ttt/shared-teams"
    assert "Share this camera across teams" in client.get("/setup/ttt/team").text
    for rejected in (["team-1", "team-1"], ["team-2", "unmanaged"]):
        response = client.post(shared_path, data={"team_ids": rejected})
        assert response.status_code == 422
        assert load_config(config_path).ttt.shared_team_ids == []
    shared = client.post(
        shared_path,
        data={"team_ids": ["team-2", "team-1"]},
        follow_redirects=False,
    )
    assert shared.status_code == 303
    assert load_config(config_path).ttt.shared_team_ids == ["team-2", "team-1"]
    assert 'value="team-2" checked' in client.get("/setup/ttt/team").text
    single = client.post(
        "/setup/ttt/team",
        data={"team_id": "team-1"},
        follow_redirects=False,
    )
    assert single.status_code == 303
    assert load_config(config_path).ttt.shared_team_ids == []

    config = load_config(config_path)
    config.ttt.api_base_url = "https://other-team-tech-tools.example.invalid"
    save_config(config, config_path)
    during_reload = client.post("/setup/ttt/team", data={"team_id": "team-2"})
    assert during_reload.status_code == 409
    assert load_config(config_path).ttt.team_id == "team-1"


def test_wizard_sign_in_replaces_expired_session_in_the_chosen_storage(
    client, tmp_path, monkeypatch
):
    service_area = tmp_path
    chosen_area = tmp_path / "chosen"
    _write_test_sign_in(chosen_area, refresh=False)
    api_url = resolve_api_base_url("")
    service_session = saved_session_path(service_area, api_url)
    chosen_session = saved_session_path(chosen_area, api_url)
    requests = []

    def complete_sign_in(api, code, verifier, redirect_uri):
        requests.append(code)
        # The endpoint-bound token file written by the client being tested.
        api._store_auth_response(
            {
                "access_token": "test.e30.test",
                "refresh_token": "new-refresh",
                "expires_in": 3600,
            }
        )

    monkeypatch.setattr(TTTApiClient, "complete_sign_in", complete_sign_in)
    monkeypatch.setattr(
        TTTApiClient,
        "get_team_assignments",
        lambda _: [{"team_id": "team-1", "team_name": "Authorized Team"}],
    )
    claims = []
    monkeypatch.setattr(
        TTTApiClient, "register_as_camera_manager", lambda _: claims.append(1) or []
    )
    client.get("/setup/welcome")
    client.post("/setup/storage", data={"storage_path": str(chosen_area)})
    client.post("/setup/camera/skip")
    auth = client.get("/login?return_to=/setup/ttt", follow_redirects=False)
    state = parse_qs(urlparse(auth.headers["location"]).query)["state"][0]
    callback = client.get("/ttt/callback", params={"state": state, "code": "test-code"})
    assert callback.status_code == 200
    assert requests == ["test-code"]
    assert claims == [1]
    assert json.loads(chosen_session.read_text())["refresh_token"] == "new-refresh"
    assert not service_session.is_file()
    assert "Authorized Team" in client.get("/setup/ttt").text


def test_archived_team_is_only_offered_while_this_camera_uses_it(
    client, config_path, tmp_path, monkeypatch
):
    _write_test_sign_in(tmp_path)
    archived = {"team-1": False}
    monkeypatch.setattr(
        TTTApiClient,
        "get_team_assignments",
        lambda _: [
            {"team_id": "team-1", "team_name": "Used", "archived": archived["team-1"]},
            {"team_id": "team-2", "team_name": "Last Year", "archived": True},
            # A server that doesn't say so.
            {"team_id": "team-3", "team_name": "This Year"},
        ],
    )
    client.get("/setup/welcome")
    client.post("/setup/storage", data={"storage_path": str(tmp_path)})
    client.post("/setup/camera/skip")
    page = client.get("/setup/ttt").text
    assert "Used" in page and "This Year" in page
    assert "Last Year" not in page
    assert client.post("/setup/ttt", data={"team_id": "team-2"}).status_code == 422
    client.post("/setup/ttt", data={"team_id": "team-1"})
    archived["team-1"] = True
    # Archived after it was chosen: setup still finishes, and Settings keeps it.
    client.post("/setup/finish", follow_redirects=False)
    assert load_config(config_path).ttt.team_id == "team-1"
    page = client.get("/setup/ttt/team").text
    assert 'value="team-1" selected' in page
    assert "Last Year" not in page
    # Setup run again starts from the saved team.
    client.get("/setup/welcome")
    assert 'value="team-1" selected' in client.get("/setup/ttt").text
    shared = client.post(
        "/setup/ttt/shared-teams", data={"team_ids": ["team-2", "team-3"]}
    )
    assert shared.status_code == 422

    client.post("/setup/ttt/team", data={"team_id": "team-3"})
    assert load_config(config_path).ttt.team_id == "team-3"
    assert "Used" not in client.get("/setup/ttt/team").text


def test_wizard_claims_camera_manager_when_sign_in_claim_failed(
    client, tmp_path, monkeypatch
):
    """Review (2026-12-04): the claim at sign-in failed (TTT briefly down), so the
    account has no managed teams yet. The team page claims and lists again."""
    _write_test_sign_in(tmp_path)
    claimed = []

    def assignments(_):
        return (
            [{"team_id": "team-1", "team_name": "Authorized Team"}] if claimed else []
        )

    monkeypatch.setattr(TTTApiClient, "get_team_assignments", assignments)
    monkeypatch.setattr(
        TTTApiClient, "register_as_camera_manager", lambda _: claimed.append(1) or []
    )
    client.get("/setup/welcome")
    client.post("/setup/storage", data={"storage_path": str(tmp_path)})
    client.post("/setup/camera/skip")
    page = client.get("/setup/ttt").text
    assert claimed
    assert "Authorized Team" in page


@pytest.mark.parametrize(
    "changed_folder, service_signed_in, chosen_refresh, signed_in",
    [
        pytest.param(False, True, None, True, id="signed-in"),
        pytest.param(False, False, None, False, id="skipped"),
        pytest.param(True, True, None, True, id="carry-sign-in"),
        pytest.param(True, True, False, False, id="chosen-sign-in-expired"),
        pytest.param(True, False, True, True, id="chosen-already-signed-in"),
    ],
)
def test_finish_seeds_tracking_from_chosen_storage(
    client,
    config_path,
    tmp_path,
    changed_folder,
    service_signed_in,
    chosen_refresh,
    signed_in,
):
    from video_grouper.pipeline.presets import apply_preset

    chosen = tmp_path / "chosen" if changed_folder else tmp_path
    if service_signed_in:
        _write_test_sign_in(tmp_path)
    if chosen_refresh is not None:
        _write_test_sign_in(chosen, refresh=chosen_refresh)

    client.get("/setup/welcome")
    client.post(
        "/setup/storage", data={"storage_path": str(chosen)}, follow_redirects=False
    )
    client.post("/setup/camera/skip", follow_redirects=False)
    summary = client.get("/setup/summary")
    assert "Built in. Your videos follow the ball." in summary.text
    response = client.post("/setup/finish", follow_redirects=False)
    assert response.status_code == 303
    saved = load_config(config_path)
    pipeline = saved.pipeline
    assert pipeline.enabled is True, "tracking needs no sign-in"
    assert saved.ttt.enabled is signed_in
    assert pipeline.steps == apply_preset("homegrown").steps
    assert all("model_path" not in spec.config for spec in pipeline.step_specs.values())
    if changed_folder and service_signed_in and chosen_refresh is None:
        # Moved, not copied: TTT rotates refresh tokens, so two copies would sign
        # one of them out (review 2026-12-04).
        api_url = resolve_api_base_url("")
        assert saved_session_path(chosen, api_url).is_file()
        assert not saved_session_path(tmp_path, api_url).is_file()


@pytest.mark.parametrize("onboarding_completed", [False, True])
def test_finish_preserves_existing_choices_but_enables_ttt_for_initial_tracking(
    config_path, tmp_path, onboarding_completed
):
    from video_grouper.integrations import build_integrations
    from video_grouper.utils.config import create_default_config, save_config

    existing = create_default_config(config_path, str(tmp_path))
    existing.setup.onboarding_completed = onboarding_completed
    existing.ttt.api_base_url = "https://ttt.example.invalid"
    save_config(existing, config_path)
    _write_test_sign_in(tmp_path, endpoint=existing.ttt.api_base_url)

    app = create_app(existing.ttt, str(tmp_path), config_path=config_path)
    with TestClient(
        app, base_url="http://localhost:8765", headers=_SAME_ORIGIN
    ) as client:
        client.get("/setup/welcome")
        client.post("/setup/storage", data={"storage_path": str(tmp_path)})
        client.post("/setup/camera/skip", follow_redirects=False)
        summary = client.get("/setup/summary")
        response = client.post("/setup/finish", follow_redirects=False)

    assert response.status_code == 303
    saved = load_config(config_path)
    assert saved.ttt.api_base_url == existing.ttt.api_base_url
    providers = build_integrations(saved, saved.storage.path)
    if onboarding_completed:
        assert response.headers["location"] == "/config?saved=1"
        assert "Setup will keep your current video processing settings." in summary.text
        assert saved.pipeline == existing.pipeline
        assert saved.ttt == existing.ttt
        assert providers.entitlements.name == "none"
        assert providers.recordings.name == "none"
    else:
        assert response.headers["location"] == "/setup/getting-started"
        assert "Built in. Your videos follow the ball." in summary.text
        assert saved.pipeline.enabled
        assert saved.ttt.enabled
        assert providers.entitlements.name == "ttt"
        assert providers.recordings.name == "ttt"


def _finish_with(client, storage, **tracking):
    client.get("/setup/welcome")
    client.post("/setup/storage", data={"storage_path": str(storage)})
    client.post("/setup/camera/skip")
    answer = client.post("/setup/tracking", data=tracking, follow_redirects=False)
    client.post("/setup/finish")
    return answer


@pytest.mark.parametrize("signed_in", [False, True])
@pytest.mark.parametrize("choice", ["homegrown", "autocam", "none"])
def test_each_tracking_choice_is_what_the_pipeline_runs(
    client, config_path, tmp_path, monkeypatch, choice, signed_in
):
    from video_grouper.pipeline import tracking_choice

    monkeypatch.setattr(tracking_choice, "ON_WINDOWS", True)
    if signed_in:
        _write_test_sign_in(tmp_path)
    program = tmp_path / "AutocamGUI.exe"
    program.write_bytes(b"")
    answer = _finish_with(client, tmp_path, tracking=choice, autocam_path=str(program))
    assert answer.headers["location"] == "/setup/ttt"
    saved = load_config(config_path)
    assert saved.ttt.enabled is signed_in
    steps = [spec.type for spec in saved.pipeline.ordered_steps()]
    if choice == "none":
        assert not saved.post_trim_processing_active()
    elif choice == "autocam":
        assert saved.pipeline.enabled and steps == ["autocam"]
        spec = saved.pipeline.step_specs["autocam"]
        assert spec.config["executable"] == str(program)
    else:
        assert saved.pipeline.enabled and "ball_detect" in steps


def test_autocam_that_is_not_installed_is_said_plainly(
    client, config_path, tmp_path, monkeypatch
):
    from video_grouper.pipeline import tracking_choice

    monkeypatch.setattr(tracking_choice, "ON_WINDOWS", True)
    monkeypatch.setattr(tracking_choice, "find_autocam", lambda: "")
    answer = _finish_with(client, tmp_path, tracking="autocam", autocam_path="")
    assert answer.status_code == 422
    assert "AutoCam isn&#x27;t installed on this computer" in answer.text
    assert 'value="autocam" checked' in answer.text
    # Not accepted, so a first setup keeps the default.
    saved = load_config(config_path)
    assert "ball_detect" in saved.pipeline.steps


def test_autocam_is_refused_where_the_service_could_not_start_with_it(
    client, config_path, tmp_path, monkeypatch
):
    from video_grouper.pipeline import tracking_choice

    monkeypatch.setattr(tracking_choice, "ON_WINDOWS", False)
    program = tmp_path / "AutocamGUI.exe"
    program.write_bytes(b"")
    answer = _finish_with(
        client, tmp_path, tracking="autocam", autocam_path=str(program)
    )
    assert answer.status_code == 422
    assert "AutoCam runs only on Windows" in answer.text
    assert "autocam" not in load_config(config_path).pipeline.steps


def test_setup_again_keeps_an_autocam_path_that_is_only_in_its_step(
    client, config_path, tmp_path, monkeypatch
):
    from video_grouper.pipeline import tracking_choice

    monkeypatch.setattr(tracking_choice, "ON_WINDOWS", True)
    monkeypatch.setattr(tracking_choice, "find_autocam", lambda: r"C:\found\GUI.exe")
    program = tmp_path / "GUI.exe"
    program.write_bytes(b"")
    config_path.write_text(
        f"[STORAGE]\npath = {tmp_path}\n[SETUP]\nonboarding_completed = true\n"
        "[PIPELINE]\nenabled = true\nsteps = autocam\n"
        f"[PIPELINE.autocam]\ntype = autocam\nexecutable = {program}\n",
        encoding="utf-8",
    )
    client.get("/setup/welcome")
    page = client.get("/setup/tracking").text
    assert f'value="{program}"' in page and "AutoCam is installed" in page
    answer = _finish_with(
        client, tmp_path, tracking="autocam", autocam_path=str(program)
    )
    assert answer.headers["location"] == "/setup/ttt"
    saved = load_config(config_path)
    step = saved.pipeline.step_specs["autocam"]
    assert step.config["executable"] == str(program)
    assert not saved.autocam.executable, "nothing changed, so nothing is written"


def test_a_finished_setup_offers_the_choice_it_already_has(
    client, config_path, tmp_path
):
    _finish_with(client, tmp_path, tracking="none")
    client.cookies.clear()
    assert 'value="none" checked' in client.get("/setup/tracking").text


def test_setup_root_redirects_to_welcome(client):
    resp = client.get("/setup/", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/setup/welcome"


def test_welcome_renders_and_sets_cookie(client):
    resp = client.get("/setup/welcome")
    assert resp.status_code == 200
    assert "Welcome to Soccer-Cam" in resp.text
    # Wizard cookie set so subsequent steps share state.
    assert "soccer_cam_wizard" in resp.headers.get("set-cookie", "")


def test_full_flow_persists_config(client, config_path):
    # Welcome → primes the cookie.
    client.get("/setup/welcome")

    # Storage step
    resp = client.post(
        "/setup/storage",
        data={"storage_path": "/data/games"},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert resp.headers["location"] == "/setup/camera"

    # Camera step
    resp = client.post(
        "/setup/camera",
        data={
            "camera_type": "dahua",
            "camera_name": "default",
            "camera_ip": "192.168.1.50",
            "camera_username": "admin",
            "camera_password": "hunter2",
        },
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert resp.headers["location"] == "/setup/tracking"

    # Ball tracking: homegrown is already picked, and needs no account.
    resp = client.get("/setup/tracking")
    assert resp.status_code == 200
    assert 'value="homegrown" checked' in resp.text
    resp = client.post(
        "/setup/tracking", data={"tracking": "homegrown"}, follow_redirects=False
    )
    assert resp.headers["location"] == "/setup/ttt"

    # Team Tech Tools step — optional; it renders and offers a way past it.
    resp = client.get("/setup/ttt")
    assert resp.status_code == 200
    assert 'href="/setup/youtube"' in resp.text

    # YouTube step — skip without configuring (this fast path is the
    # one users will hit if they don't have GCP credentials handy yet;
    # they can always come back via the dashboard's YouTube section).
    resp = client.post("/setup/youtube/skip", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/setup/summary"

    # Summary renders the entered values
    resp = client.get("/setup/summary")
    assert resp.status_code == 200
    assert "/data/games" in resp.text
    assert "192.168.1.50" in resp.text

    # Finishing first setup saves config and offers the first recording guide.
    resp = client.post("/setup/finish", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/setup/getting-started"

    # The wizard cookie was cleared on finish.
    cookie_header = resp.headers.get("set-cookie", "")
    assert "soccer_cam_wizard" in cookie_header
    assert ("Max-Age=0" in cookie_header) or ("expires=" in cookie_header.lower())

    # Config file was written and round-trips through load_config.
    assert config_path.exists()
    cfg = load_config(config_path)
    assert cfg.storage.path == "/data/games"
    assert len(cfg.cameras) == 1
    cam = cfg.cameras[0]
    assert cam.type == "dahua"
    assert cam.device_ip == "192.168.1.50"
    assert cam.username == "admin"
    assert cam.password == "hunter2"
    # Wizard must mark onboarding complete; otherwise dashboards keep
    # bouncing the user back to /setup forever.
    assert cfg.setup.onboarding_completed is True

    guide = client.get(resp.headers["location"])
    assert guide.status_code == 200
    assert "Try your camera before game day" in guide.text
    assert 'href="/#games"' in guide.text
    assert "connect YouTube" in guide.text
    for step in ("disconnect", "record", "reconnect", "watch"):
        artwork = f"/static/first-recording/{step}.webp"
        assert artwork in guide.text
        image = client.get(artwork)
        assert image.status_code == 200
        assert image.headers["content-type"] == "image/webp"

    welcome = client.get("/setup/welcome")
    assert 'href="/setup/getting-started"' in welcome.text


def test_summary_redirects_when_state_incomplete(client):
    """Hitting /setup/summary directly without filling storage+camera
    bounces back to /setup/welcome instead of crashing or 500ing."""
    # No prior state: summary should redirect to welcome.
    resp = client.get("/setup/summary", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/setup/welcome"


def test_finish_rejects_incomplete_state(client):
    """Finish with no state -> 400, not a half-written config.ini."""
    client.cookies.clear()
    resp = client.post("/setup/finish", follow_redirects=False)
    assert resp.status_code == 400


def test_setup_not_mounted_without_config_path(tmp_path):
    """Without a config_path, /setup/* is 404 (same gating as /config)."""
    app = create_app(TTTConfig(), str(tmp_path))
    with TestClient(app, base_url="http://localhost:8765", headers=_SAME_ORIGIN) as c:
        resp = c.get("/setup/welcome")
    assert resp.status_code == 404


# ── Re-running the wizard must not reset what it never asks about ──────


class _State:
    """The six things the wizard collects."""

    storage_path = "/shared_data"
    camera_type = "reolink"
    camera_name = "field"
    camera_ip = "192.168.86.24"
    camera_username = "admin"
    camera_password = "pw"
    camera_skipped = False
    is_complete = True


def _configured() -> object:
    """A Config that looks like an install someone has actually set up."""
    from video_grouper.utils.config import Config
    from video_grouper.web.setup.router import _build_config

    base = _build_config(_State())
    data = base.model_dump(by_alias=True)
    # Things the wizard never asks about.
    data["NTFY"]["enabled"] = True
    data["NTFY"]["server_url"] = "https://ntfy.example.invalid"
    data["TTT"]["enabled"] = True
    data["YOUTUBE"]["privacy_status"] = "public"
    data["YOUTUBE"]["processed_playlist"] = {
        "name_format": "Flash 2013 highlights",
        "description": "Season highlights",
        "privacy_status": "unlisted",
    }
    data["STORAGE"]["min_free_gb"] = 42.0
    data["PROCESSING"]["max_concurrent_downloads"] = 7
    return Config.model_validate(data, by_alias=True, by_name=True)


def test_rerunning_setup_keeps_integrations_it_never_asks_about():
    """The wizard collects six values; it must not reset everything else."""
    from video_grouper.web.setup.router import _build_config

    merged = _build_config(_State(), _configured())

    assert merged.ntfy.enabled is True
    assert merged.ntfy.server_url == "https://ntfy.example.invalid"
    assert merged.ttt.enabled is True
    assert merged.processing.max_concurrent_downloads == 7


def test_rerunning_setup_keeps_the_parts_of_sections_it_only_touches():
    """STORAGE.path and YOUTUBE.enabled are written; their siblings are not."""
    from video_grouper.web.setup.router import _build_config

    merged = _build_config(_State(), _configured())

    assert merged.storage.path == "/shared_data"
    assert merged.storage.min_free_gb == 42.0, "replacing the section reset this"
    assert merged.youtube.privacy_status == "public"
    assert merged.youtube.processed_playlist is not None
    assert merged.youtube.processed_playlist.name_format == "Flash 2013 highlights"


def test_a_second_camera_survives_rerunning_setup():
    """The wizard configures one camera; it must not delete the others."""
    from video_grouper.utils.config import CameraConfig, Config
    from video_grouper.web.setup.router import _build_config

    data = _configured().model_dump(by_alias=True)
    data["cameras"].append(
        CameraConfig(
            name="end-line",
            type="dahua",
            device_ip="192.168.86.60",
            username="admin",
            password="pw",
        ).model_dump()
    )
    existing = Config.model_validate(data, by_alias=True, by_name=True)

    merged = _build_config(_State(), existing)
    names = sorted(c.name for c in merged.cameras)
    assert names == ["end-line", "field"]


def test_rerunning_setup_updates_the_camera_rather_than_duplicating_it():
    """Same name, new address -- one entry, not two."""
    from video_grouper.web.setup.router import _build_config

    class Moved(_State):
        camera_ip = "192.168.86.99"

    merged = _build_config(Moved(), _configured())
    field = [c for c in merged.cameras if c.name == "field"]
    assert len(field) == 1
    assert field[0].device_ip == "192.168.86.99"


def test_a_configured_pipeline_is_not_reseeded():
    """Re-running setup must not throw away a pipeline the user wired up."""
    from video_grouper.web.setup.router import _build_config

    existing = _configured()
    before = existing.pipeline.model_dump()
    before_steps = list(before.get("steps") or [])
    assert before_steps, "fixture should carry a seeded pipeline"

    merged = _build_config(_State(), existing)
    assert merged.pipeline.model_dump().get("steps") == before_steps


def test_a_fresh_install_still_gets_a_full_config():
    """With nothing on disk the wizard still produces every section."""
    from video_grouper.web.setup.router import _build_config

    fresh = _build_config(_State(), None)
    assert fresh.setup.onboarding_completed is True
    assert fresh.storage.path == "/shared_data"
    assert [c.name for c in fresh.cameras] == ["field"]
    assert fresh.pipeline.model_dump().get("steps"), "fresh install gets a scaffold"


def test_finishing_the_wizard_on_a_configured_install_merges_the_file(
    client, config_path, tmp_path
):
    """End to end through the route, against a real config.ini on disk.

    Walks storage -> camera -> finish with a config already written, then
    re-reads the file. This is the path that actually persists, so it is the
    one that has to be proved: before merging, this reset NTFY and TTT.
    """
    from video_grouper.utils.config import save_config
    from video_grouper.web.setup.router import _build_config

    # An install someone has already configured.
    class _S:
        storage_path = str(tmp_path / "data")
        camera_type = "dahua"
        camera_name = "field"
        camera_ip = "192.168.1.10"
        camera_username = "admin"
        camera_password = "pw"
        camera_skipped = False
        is_complete = True

    existing = _build_config(_S())
    existing.ntfy.enabled = True
    existing.ntfy.server_url = "https://ntfy.example.invalid"
    existing.ttt.enabled = True
    existing.storage.min_free_gb = 42.0
    existing.pipeline.step_specs["ball_detect"].config["model_path"] = "custom.onnx"
    save_config(existing, config_path)
    before_pipeline = load_config(config_path).pipeline
    _write_test_sign_in(tmp_path)

    # Now re-run the wizard, pointing the camera somewhere new.
    client.get("/setup/welcome")
    client.post("/setup/storage", data={"storage_path": str(tmp_path / "data")})
    client.post(
        "/setup/camera",
        data={
            "camera_type": "reolink",
            "camera_name": "field",
            "camera_ip": "192.168.86.24",
            "camera_username": "admin",
            "camera_password": "newpw",
        },
    )
    assert (
        "Setup will keep your current video processing settings."
        in client.get("/setup/summary").text
    )
    resp = client.post("/setup/finish", follow_redirects=False)
    assert resp.status_code == 303, resp.text

    after = load_config(config_path)
    assert after.pipeline == before_pipeline
    # The wizard's own answers landed.
    assert after.setup.onboarding_completed is True
    assert [c.device_ip for c in after.cameras] == ["192.168.86.24"]
    assert after.cameras[0].type == "reolink"
    # And nothing it never asked about was reset.
    assert after.ntfy.enabled is True
    assert after.ntfy.server_url == "https://ntfy.example.invalid"
    assert after.ttt.enabled is True
    assert after.storage.min_free_gb == 42.0


# ── The camera step can be skipped (Mark, 2026-11-28) ──────────────────
#
# Connecting the camera is part of normal onboarding, but a person may not
# have it to hand. Skipping writes no camera; one is added later from the
# dashboard's "Add a camera" link, which re-enters the wizard at its camera
# step.


def _walk_to_camera(client, storage_path: str) -> None:
    client.get("/setup/welcome")
    client.post("/setup/storage", data={"storage_path": storage_path})


def test_the_camera_step_offers_a_skip(client):
    _walk_to_camera(client, "/data/games")
    resp = client.get("/setup/camera")
    assert resp.status_code == 200
    # The button submits its own (empty) form, so the camera form's required
    # fields neither block nor ride along with a skip.
    assert 'form="camera-skip-form"' in resp.text
    assert (
        '<form method="post" action="/setup/camera/skip" id="camera-skip-form">'
        in resp.text
    )


def test_skipping_the_camera_finishes_with_no_camera(client, config_path):
    _walk_to_camera(client, "/data/games")

    resp = client.post("/setup/camera/skip", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/setup/tracking"

    client.post("/setup/youtube/skip")
    resp = client.get("/setup/summary", follow_redirects=False)
    assert resp.status_code == 200, "a skipped camera still completes the wizard"
    assert "Skipped" in resp.text

    resp = client.post("/setup/finish", follow_redirects=False)
    assert resp.status_code == 303
    cfg = load_config(config_path)
    assert cfg.cameras == []
    assert cfg.setup.onboarding_completed is True
    assert cfg.storage.path == "/data/games"


def test_entering_a_camera_after_skipping_it_saves_the_camera(client, config_path):
    _walk_to_camera(client, "/data/games")
    client.post("/setup/camera/skip")
    # Back to the camera step, and this time fill it in.
    client.post(
        "/setup/camera",
        data={
            "camera_type": "reolink",
            "camera_name": "field",
            "camera_ip": "192.168.86.24",
            "camera_username": "admin",
            "camera_password": "pw",
        },
    )
    client.post("/setup/youtube/skip")
    summary = client.get("/setup/summary").text
    assert "192.168.86.24" in summary
    client.post("/setup/finish")
    assert [c.device_ip for c in load_config(config_path).cameras] == ["192.168.86.24"]


def test_skipping_on_a_rerun_keeps_the_configured_camera():
    """Skip means 'no change to cameras', not 'remove them'."""
    from video_grouper.web.setup.router import _build_config

    class Skipped(_State):
        camera_skipped = True
        camera_ip = ""

    merged = _build_config(Skipped(), _configured())
    assert [(c.name, c.device_ip) for c in merged.cameras] == [
        ("field", "192.168.86.24")
    ]


def test_adding_a_camera_later_keeps_the_configured_storage(
    client, config_path, tmp_path
):
    """The dashboard's 'Add a camera' link enters the wizard at /setup/camera
    with a fresh wizard state. Finishing must not replace the configured
    storage path with the storage step's default, nor bounce the person back
    to the start."""
    _walk_to_camera(client, str(tmp_path / "videos"))
    client.post("/setup/camera/skip")
    client.post("/setup/youtube/skip")
    client.post("/setup/finish")
    assert load_config(config_path).cameras == []

    client.cookies.clear()  # a later visit, from the dashboard
    client.get("/setup/camera")
    client.post(
        "/setup/camera",
        data={
            "camera_type": "dahua",
            "camera_name": "default",
            "camera_ip": "192.168.1.50",
            "camera_username": "admin",
            "camera_password": "pw",
        },
    )
    client.post("/setup/youtube/skip")
    resp = client.post("/setup/finish", follow_redirects=False)
    assert resp.status_code == 303, resp.text

    after = load_config(config_path)
    assert after.storage.path == str(tmp_path / "videos")
    assert [c.device_ip for c in after.cameras] == ["192.168.1.50"]


def _camera_name_field(page: str) -> str:
    import re

    m = re.search(r'id="camera-name" type="text" value="([^"]*)"', page)
    assert m, "camera name field not rendered"
    return m.group(1)


def test_add_a_camera_adds_rather_than_replacing_a_configured_one(
    client, config_path, tmp_path
):
    """The dashboard shows "Add a camera" whenever the service reports no
    camera -- every camera disabled, the service not restarted yet, or no
    status. Keeping the pre-filled name must not overwrite a configured
    camera that happens to carry it (the wizard's default is "default")."""
    from video_grouper.utils.config import save_config
    from video_grouper.web.setup.router import _build_config

    class _Configured(_State):
        storage_path = str(tmp_path / "videos")
        camera_name = "default"
        camera_type = "dahua"
        camera_ip = "10.0.0.5"
        camera_password = "old"

    existing = _build_config(_Configured())
    existing.cameras[0].enabled = False
    save_config(existing, config_path)

    page = client.get("/setup/camera?add=1").text
    name = _camera_name_field(page)
    assert name != "default"
    client.post(
        "/setup/camera",
        data={
            "camera_type": "reolink",
            "camera_name": name,
            "camera_ip": "10.0.0.9",
            "camera_username": "admin",
            "camera_password": "new",
        },
    )
    client.post("/setup/youtube/skip")
    resp = client.post("/setup/finish", follow_redirects=False)
    assert resp.status_code == 303, resp.text

    cams = {c.name: c for c in load_config(config_path).cameras}
    assert name == "Camera 2"
    assert set(cams) == {"default", "camera2"}
    old = cams["default"]
    assert (old.type, old.device_ip, old.password, old.enabled) == (
        "dahua",
        "10.0.0.5",
        "old",
        False,
    )
    assert cams["camera2"].device_ip == "10.0.0.9"


def _finished_install(tmp_path, config_path, *, connected=True, uploads=False):
    """A finished setup, as someone left it."""
    from video_grouper.utils.config import save_config
    from video_grouper.web.setup.router import _build_config

    class _Finished(_State):
        storage_path = str(tmp_path)

    config = _build_config(_Finished())
    config.youtube.enabled = uploads
    if connected:
        _connect_youtube(tmp_path)
    save_config(config, config_path)
    return config


def _connect_youtube(tmp_path):
    token = tmp_path / "youtube" / "token.json"
    token.parent.mkdir(exist_ok=True)
    token.write_text("{}", encoding="utf-8")


def _enter_new_camera(client, name):
    client.post(
        "/setup/camera",
        data={
            "camera_type": "reolink",
            "camera_name": name,
            "camera_ip": "10.0.0.9",
            "camera_username": "admin",
            "camera_password": "new",
            "anyway": "true",
        },
    )


@pytest.fixture
def youtube_ready(monkeypatch):
    """A YouTube sign-in, once there is one, has its upload allowance."""
    monkeypatch.setattr(
        "video_grouper.web.youtube_connect.youtube_connection",
        lambda storage: {
            "available": True,
            "connected": (Path(storage) / "youtube" / "token.json").exists(),
            "quota_project": "p",
        },
    )


def test_adding_a_camera_leaves_uploads_turned_off(
    client, config_path, tmp_path, youtube_ready
):
    _finished_install(tmp_path, config_path)
    _enter_new_camera(
        client, _camera_name_field(client.get("/setup/camera?add=1").text)
    )

    summary = client.get("/setup/summary").text
    assert "Connected, but uploads are off" in summary
    assert "uploads your finished games" not in summary
    assert client.post("/setup/finish", follow_redirects=False).status_code == 303

    after = load_config(config_path)
    assert len(after.cameras) == 2
    assert after.youtube.enabled is False


@pytest.mark.parametrize("connected", [True, False])
def test_adding_a_camera_leaves_uploads_turned_on(
    client, config_path, tmp_path, connected
):
    """Also when the YouTube sign-in is gone for now."""
    _finished_install(tmp_path, config_path, connected=connected, uploads=True)
    _enter_new_camera(
        client, _camera_name_field(client.get("/setup/camera?add=1").text)
    )
    client.post("/setup/finish")
    assert load_config(config_path).youtube.enabled is True


def test_connecting_youtube_in_setup_later_turns_uploads_on(
    client, config_path, tmp_path, youtube_ready
):
    _finished_install(tmp_path, config_path, connected=False)
    client.get("/setup/youtube")
    client.post("/setup/camera/skip")
    _connect_youtube(tmp_path)  # Google's answer came in
    assert "Finished games upload automatically" in client.get("/setup/summary").text
    client.post("/setup/finish")
    assert load_config(config_path).youtube.enabled is True


def test_setting_up_a_known_camera_again_keeps_what_setup_does_not_ask(
    client, config_path, tmp_path
):
    from video_grouper.utils.config import save_config

    config = _finished_install(tmp_path, config_path)
    camera = config.cameras[0]
    camera.channel, camera.http_port, camera.baichuan_port = 1, 8080, 9001
    camera.download_protocol, camera.record_sound = "baichuan", False
    save_config(config, config_path)

    client.get("/setup/camera")
    _enter_new_camera(client, "field")
    client.post("/setup/finish")

    (after,) = load_config(config_path).cameras
    assert (after.device_ip, after.password) == ("10.0.0.9", "new")
    assert (after.channel, after.http_port, after.baichuan_port) == (1, 8080, 9001)
    assert (after.download_protocol, after.record_sound) == ("baichuan", False)


@pytest.mark.parametrize(
    ("picked", "shared"), [("team-1", ["team-1", "team-2"]), ("team-2", [])]
)
def test_going_on_with_the_same_team_keeps_the_shared_teams(picked, shared):
    from video_grouper.web.setup.router import _build_config

    class Picked(_State):
        ttt_team_id = picked

    existing = _configured()
    existing.ttt.team_id = "team-1"
    existing.ttt.shared_team_ids = ["team-1", "team-2"]
    merged = _build_config(Picked(), existing)
    assert merged.ttt.team_id == picked
    assert merged.ttt.shared_team_ids == shared


def test_the_dashboard_link_opens_the_camera_step_to_add(tmp_path):
    from video_grouper.web.auth_server import _render_cameras_section

    assert 'href="/setup/camera?add=1"' in _render_cameras_section({"cameras": []})


def test_the_status_page_names_the_line_up_page_as_the_page_does():
    from video_grouper.web.auth_server import _render_cameras_section

    section = _render_cameras_section({"cameras": [{"name": "field"}]})
    assert 'href="/stitch">Line up the picture</a>' in section
    assert "If the camera was bumped or mounted again." in section


def test_testing_a_camera_ends_its_session(client, monkeypatch):
    """The camera holds only a few API sessions, an abandoned one for an hour:
    the setup "Test" must log out whatever the result."""
    from video_grouper.cameras import discovery
    from video_grouper.cameras.reolink import ReolinkCamera

    async def answers(address):
        return True

    monkeypatch.setattr(discovery, "anything_answers", answers)
    calls: list[str] = []

    async def available(self):
        calls.append("check")
        return True

    async def close(self):
        calls.append("close")

    monkeypatch.setattr(ReolinkCamera, "check_availability", available)
    monkeypatch.setattr(ReolinkCamera, "close", close)
    resp = client.post(
        "/setup/camera/test",
        data={
            "camera_type": "reolink",
            "camera_ip": "192.168.1.50",
            "camera_username": "admin",
            "camera_password": "pw",
        },
    )
    assert resp.json()["ok"] is True
    assert calls == ["check", "close"]


# ── Camera settings step: setup configures a Reolink through its API ──


def _results(statuses):
    from video_grouper.cameras.reolink_setup import GroupResult

    net_values = {
        "type": "Static",
        "ip": "192.168.1.60",
        "mask": "255.255.255.0",
        "gateway": "192.168.1.1",
        "dns1": "192.168.1.1",
        "mac": "ec:71:db:00:00:01",
    }
    return [
        GroupResult(
            g,
            statuses.get(g, "would apply"),
            f"{g} summary",
            before={"mac": "ec:71:db:00:00:01"} if g == "network" else {},
            after=net_values if g == "network" else {},
            detail="camera refused: code 1, rspCode -4"
            if statuses.get(g) == "refused"
            else "",
        )
        for g in ("encoder", "sound", "recording", "time", "image", "network")
    ]


@pytest.fixture
def fake_reolink(monkeypatch):
    """configure_reolink and the camera's identity, without a camera."""
    import video_grouper.cameras.reolink_setup as setup
    from video_grouper.cameras.reolink import ReolinkCamera

    calls: list[dict] = []
    plan = {"statuses": {}}

    async def configure(camera, *, apply, groups=setup.GROUP_ORDER, firmware=None):
        calls.append(
            {
                "apply": apply,
                "groups": tuple(groups),
                "ip": camera.device_ip,
                "sound": camera.config.record_sound,
            }
        )
        statuses = plan["statuses"] if not apply else dict.fromkeys(groups, "applied")
        return [r for r in _results(statuses) if r.group in groups]

    async def info(self):
        return {"serial_number": "SN-777"}

    async def close(self):
        return None

    monkeypatch.setattr(setup, "configure_reolink", configure)
    monkeypatch.setattr(ReolinkCamera, "get_device_info", info)
    monkeypatch.setattr(ReolinkCamera, "close", close)
    return calls, plan


def _to_camera_step(client, camera_type="reolink", name="field"):
    client.get("/setup/welcome")
    client.post("/setup/storage", data={"storage_path": "/data/games"})
    return client.post(
        "/setup/camera",
        data={
            "camera_type": camera_type,
            "camera_name": name,
            "camera_ip": "192.168.1.50" if camera_type == "dahua" else "192.168.1.60",
            "camera_username": "admin",
            "camera_password": "pw",
        },
        follow_redirects=False,
    )


def test_a_reolink_goes_on_to_the_camera_settings_step(client):
    resp = _to_camera_step(client)
    assert resp.headers["location"] == "/setup/camera/configure"


def test_a_dahua_skips_the_camera_settings_step(client):
    resp = _to_camera_step(client, camera_type="dahua")
    assert resp.headers["location"] == "/setup/tracking"


def test_the_plan_shows_each_group_and_writes_nothing(client, fake_reolink):
    calls, _ = fake_reolink
    _to_camera_step(client)
    page = client.get("/setup/camera/configure").text
    assert calls == [
        {
            "apply": False,
            "groups": ("encoder", "sound", "recording", "time", "image", "network"),
            "ip": "192.168.1.60",
            "sound": True,
        }
    ]
    for label in ("Video quality", "Recording", "Clock", "Picture", "Network address"):
        assert label in page
    assert "Will set" in page
    assert ">Apply</button>" in page
    # the address to be fixed is shown for confirmation
    for value in ("192.168.1.60", "255.255.255.0", "192.168.1.1"):
        assert value in page
    assert 'name="image" value="1" checked' in page
    assert 'name="image_offered" value="1"' in page
    # the address change is an opt-in, off unless ticked
    assert 'name="network" value="1">' in page
    assert 'name="network" value="1" checked' not in page
    assert "Optional" in page and "reserve this address" in page


def test_applying_reports_each_group_and_feeds_the_summary(
    client, fake_reolink, config_path
):
    calls, _ = fake_reolink
    _to_camera_step(client)
    client.get("/setup/camera/configure")
    page = client.post("/setup/camera/configure", data={"image": "1"}).text
    applied = [c for c in calls if c["apply"]][-1]
    assert "image" in applied["groups"]
    assert page.count(">Done<") == 5
    # the address is left as the router gives it unless the owner ticked it
    assert "network" not in applied["groups"]
    # still read (not written), to report what the camera has
    assert (calls[-1]["apply"], calls[-1]["groups"]) == (False, ("network",))
    assert "Left as is" in page and "soccer-cam finds the camera again" in page
    assert 'href="/setup/tracking">Continue' in page

    summary = client.get("/setup/summary").text
    assert "Camera settings" in summary and "Video quality: done" in summary

    client.post("/setup/youtube/skip")
    client.post("/setup/finish")
    cam = load_config(config_path).cameras[0]
    assert (cam.serial, cam.mac) == ("SN-777", "ec:71:db:00:00:01")


def test_leaving_the_picture_profile_unticked_skips_that_group(client, fake_reolink):
    calls, _ = fake_reolink
    _to_camera_step(client)
    client.get("/setup/camera/configure")
    client.post("/setup/camera/configure", data={"image_offered": "1"})
    assert "image" not in [c for c in calls if c["apply"]][-1]["groups"]


def test_a_refusal_shows_the_cameras_reason_and_offers_to_try_again(
    client, fake_reolink, monkeypatch
):
    import video_grouper.cameras.reolink_setup as setup

    _to_camera_step(client)

    async def configure(camera, *, apply, groups=setup.GROUP_ORDER, firmware=None):
        statuses = {"encoder": "refused"} if apply else {}
        return [r for r in _results(statuses) if r.group in groups]

    monkeypatch.setattr(setup, "configure_reolink", configure)
    page = client.post("/setup/camera/configure", data={"image": "1"}).text
    assert "Refused" in page and "rspCode -4" in page
    assert 'href="/setup/camera/configure">Try again' in page


def test_an_unreachable_camera_can_be_retried_or_left_for_later(client, fake_reolink):
    _, plan = fake_reolink
    plan["statuses"] = dict.fromkeys(
        ("encoder", "sound", "recording", "time", "image", "network"), "unreachable"
    )
    _to_camera_step(client)
    page = client.get("/setup/camera/configure").text
    assert "Could not reach the camera" in page
    assert 'href="/setup/camera/configure">Try again' in page
    assert 'href="/setup/tracking">Continue' in page
    assert ">Apply</button>" not in page


def test_a_camera_setup_already_knows_is_updated_not_added(
    client, fake_reolink, config_path
):
    from video_grouper.utils.config import (
        CameraConfig,
        Config,
        StorageConfig,
        save_config,
    )

    save_config(
        Config(
            storage=StorageConfig(path="/data/games"),
            cameras=[
                CameraConfig(
                    name="field",
                    type="reolink",
                    device_ip="192.168.1.20",
                    username="admin",
                    password="pw",
                    serial="SN-777",
                    record_sound=False,
                )
            ],
        ),
        config_path,
    )
    _to_camera_step(client, name="camera2")  # e.g. from the dashboard's "Add a camera"
    page = client.get("/setup/camera/configure").text
    assert "This camera is already added as" in page and "field" in page
    client.post("/setup/camera/configure", data={"image": "1"})
    assert fake_reolink[0][-1]["sound"] is False  # as chosen for it
    client.post("/setup/youtube/skip")
    client.post("/setup/finish")
    cams = load_config(config_path).cameras
    assert cams[0].record_sound is False
    assert [(c.name, c.device_ip) for c in cams] == [("field", "192.168.1.60")]


def test_the_owner_can_opt_in_to_a_fixed_address(client, fake_reolink):
    calls, _ = fake_reolink
    _to_camera_step(client)
    client.get("/setup/camera/configure")
    client.post("/setup/camera/configure", data={"image": "1", "network": "1"})
    assert "network" in calls[-1]["groups"]


def test_a_camera_that_is_already_set_up_needs_no_apply(client, fake_reolink):
    _, plan = fake_reolink
    plan["statuses"] = dict.fromkeys(
        ("encoder", "sound", "recording", "time", "image", "network"), "already set"
    )
    _to_camera_step(client)
    page = client.get("/setup/camera/configure").text
    assert "Your camera is ready for games" in page
    assert ">Apply</button>" not in page and ">Skip</a>" not in page
    assert 'href="/setup/tracking">Continue' in page
    assert "Video quality: already set" in client.get("/setup/summary").text


@pytest.mark.parametrize(
    ("skipped", "ready"), [("encoder", False), ("recording", True)]
)
def test_a_postponed_setting_is_not_ready(client, fake_reolink, skipped, ready):
    """Quality waits while the camera records. Recording is only ever left to a
    camera that switches it by itself."""
    _, plan = fake_reolink
    plan["statuses"] = dict.fromkeys(
        ("encoder", "sound", "recording", "time", "image", "network"), "already set"
    ) | {skipped: "skipped"}
    _to_camera_step(client)
    page = client.get("/setup/camera/configure").text
    assert ("Your camera is ready for games" in page) is ready


def test_a_ready_camera_can_still_get_a_fixed_address(client, fake_reolink):
    calls, plan = fake_reolink
    plan["statuses"] = dict.fromkeys(
        ("encoder", "sound", "recording", "time", "image"), "already set"
    ) | {"network": "would apply"}
    _to_camera_step(client)
    page = client.get("/setup/camera/configure").text
    assert "Your camera is ready for games" in page
    assert 'name="network" value="1">' in page
    assert ">Fix the address</button>" in page and ">Apply</button>" not in page
    client.post("/setup/camera/configure", data={"network": "1"})
    assert "network" in calls[-1]["groups"]


def test_the_technical_values_are_folded_away(client, fake_reolink):
    _to_camera_step(client)
    page = client.get("/setup/camera/configure").text
    for group in ("encoder", "recording", "time", "image"):
        assert f"<summary>Details</summary><p>{group} summary</p>" in page
    assert "The best quality your camera offers." in page


def test_a_camera_that_stops_answering_at_apply_shows_the_banner(
    client, fake_reolink, monkeypatch
):
    import video_grouper.cameras.reolink_setup as setup

    _to_camera_step(client)

    async def configure(camera, *, apply, groups=setup.GROUP_ORDER, firmware=None):
        statuses = dict.fromkeys(setup.GROUP_ORDER, "unreachable")
        return [r for r in _results(statuses) if r.group in groups]

    monkeypatch.setattr(setup, "configure_reolink", configure)
    page = client.post("/setup/camera/configure", data={"image": "1"}).text
    assert "Could not reach the camera" in page
    assert "Left as is" not in page


def test_an_address_that_is_already_fixed_is_reported_as_it_is(client, fake_reolink):
    _, plan = fake_reolink
    plan["statuses"] = {"network": "already set"}
    _to_camera_step(client)
    client.get("/setup/camera/configure")
    page = client.post("/setup/camera/configure", data={"image": "1"}).text
    assert "Already set" in page
    assert "keeps the address your router gives it" not in page


def test_a_picture_already_set_still_gets_its_card_after_apply(client, fake_reolink):
    """No tick box is offered for a picture that is already set; Apply must
    still read it back and show it (found running the wizard on a camera)."""
    calls, plan = fake_reolink
    plan["statuses"] = {"image": "already set"}
    _to_camera_step(client)
    page = client.get("/setup/camera/configure").text
    assert 'name="image_offered"' not in page
    page = client.post("/setup/camera/configure", data={}).text
    assert "image" in [c for c in calls if c["apply"]][-1]["groups"]
    assert "Picture" in page


def test_a_folder_the_service_cannot_use_is_refused(client, monkeypatch):
    monkeypatch.setattr(
        "video_grouper.utils.video_folder.prepare",
        lambda chosen, in_use="": (chosen, f"No: {chosen}"),
    )
    client.get("/setup/welcome")
    resp = client.post("/setup/storage", data={"storage_path": r"E:\Games & more"})
    assert resp.status_code == 422
    assert "No: E:" in resp.text and "Games &amp; more" in resp.text


def test_a_folder_chosen_in_settings_is_the_one_setup_shows(client, config_path):
    """Also after the restart of the service that follows, and until the step is
    answered with another."""
    client.get("/setup/welcome")
    client.post("/setup/storage", data={"storage_path": str(config_path.parent)})
    chosen = str(config_path.parent / "chosen in settings")
    create_default_config(config_path, chosen)
    assert chosen in client.get("/setup/storage").text
    discard(client.cookies.get(cookie_name()))
    assert chosen in client.get("/setup/storage").text
    client.cookies.clear()
    other = str(config_path.parent / "typed")
    answer = client.post(
        "/setup/storage", data={"storage_path": other}, follow_redirects=False
    )
    assert answer.headers["location"] == "/setup/camera"
    assert other in client.get("/setup/storage").text


@pytest.mark.skipif(os.name != "nt", reason="the installer is Windows'")
def test_setup_starts_with_the_folder_chosen_in_the_installer(client, monkeypatch):
    monkeypatch.setattr(
        "video_grouper.utils.video_folder.recorded", lambda kind: r"E:\Soccer-Cam"
    )
    assert r"E:\Soccer-Cam" in client.get("/setup/storage").text


# ── The Test connection button, and the password it uses ──


@pytest.fixture
def camera_at(monkeypatch):
    """A camera at every address that takes the password "right". ``tried``
    holds what each address was sent."""
    from video_grouper.cameras import discovery

    tried: list[tuple[str, str, str]] = []

    async def identify(ip, username, password):
        tried.append((ip, username, password))
        if password != "right":
            return None
        return "reolink", discovery.DiscoveredCamera(
            ip=ip,
            name="field",
            model="Reolink Duo 3 PoE",
            mac="",
            firmware="",
            serial="",
            manufacturer="Reolink",
        )

    async def yes(address):
        return True

    monkeypatch.setattr(discovery, "identify_camera", identify)
    monkeypatch.setattr(discovery, "anything_answers", yes)
    monkeypatch.setattr(discovery, "is_a_camera", yes)
    return tried


def _press_test(client, ip="192.168.1.60", username="admin", password=""):
    resp = client.post(
        "/setup/camera/identify",
        data={
            "camera_ip": ip,
            "camera_username": username,
            "camera_password": password,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["message"]  # never a bare cross
    return resp.json()


def _enter_camera(
    client, ip="192.168.1.60", username="admin", password="right", **more
):
    client.get("/setup/welcome")
    client.post("/setup/storage", data={"storage_path": "/data/games"})
    return client.post(
        "/setup/camera",
        data={
            "camera_type": "dahua",
            "camera_name": "field",
            "camera_ip": ip,
            "camera_username": username,
            "camera_password": password,
            **more,
        },
        follow_redirects=False,
    )


def test_a_connected_camera_is_named_once(client, camera_at):
    result = _press_test(client, password="right")
    assert result["ok"] and result["camera_type"] == "reolink"
    assert result["message"] == "Connected to Reolink Duo 3 PoE (field)"


def test_testing_without_a_password_asks_for_it(client, camera_at):
    result = _press_test(client)
    assert result == {"ok": False, "message": "Enter the camera's password first."}
    assert camera_at == []


def test_testing_without_an_address_asks_for_it(client, camera_at):
    assert "address" in _press_test(client, ip="", password="right")["message"]
    assert camera_at == []


def test_a_failure_nobody_foresaw_still_has_words(client, camera_at, monkeypatch):
    from video_grouper.cameras import discovery

    async def broken(*_):
        raise RuntimeError

    monkeypatch.setattr(discovery, "identify_camera", broken)
    result = _press_test(client, password="right")
    assert not result["ok"] and "192.168.1.60" in result["message"]


def test_the_page_has_words_for_an_answer_without_any(client):
    page = client.get("/setup/camera").text
    assert "Couldn't finish the test. Try again." in page


def test_going_back_keeps_the_password_and_never_shows_it(client, camera_at):
    _enter_camera(client)
    page = client.get("/setup/camera").text
    assert "Password saved. Leave blank to keep it." in page
    assert "right" not in page.split('id="camera-password"')[1].split(">")[0]
    assert _press_test(client)["ok"]
    resp = _enter_camera(client, password="")
    assert resp.headers["location"] == "/setup/camera/configure"
    assert _press_test(client)["ok"]
    assert camera_at == [("192.168.1.60", "admin", "right")] * 4


@pytest.mark.parametrize("make", ["dahua", "reolink"])
def test_next_stops_at_an_address_where_nothing_answers(client, monkeypatch, make):
    from video_grouper.cameras import discovery

    async def no(address):
        return False

    monkeypatch.setattr(discovery, "anything_answers", no)
    resp = _enter_camera(client, camera_type=make)
    assert resp.status_code == 422
    assert "No response from 192.168.1.60." in resp.text
    assert "Continue anyway" in resp.text
    assert 'value="192.168.1.60"' in resp.text  # what was typed stays
    # It needs no password again, and goes on without asking the camera.
    resp = _enter_camera(client, camera_type=make, password="", anyway="1")
    assert resp.headers["location"] == "/setup/tracking"
    assert f"{make.title()} camera at" in client.get("/setup/summary").text


def test_next_stops_at_a_wrong_password(client, camera_at):
    resp = _enter_camera(client, password="wrong")
    assert resp.status_code == 422
    assert "The camera rejected the sign-in." in resp.text
    assert "wrong" not in resp.text.split('id="camera-password"')[1].split(">")[0]


def test_next_uses_the_make_the_camera_says_it_is(client, camera_at):
    resp = _enter_camera(client, camera_type="dahua")
    assert resp.headers["location"] == "/setup/camera/configure"
    assert "Continue anyway" not in client.get("/setup/camera").text


@pytest.mark.parametrize(
    "changed", [{"ip": "192.168.1.99"}, {"username": "other"}], ids=["address", "user"]
)
def test_a_kept_password_is_never_sent_to_another_device(client, camera_at, changed):
    _enter_camera(client)
    assert "password first" in _press_test(client, **changed)["message"]
    resp = _enter_camera(client, password="", **changed)
    assert resp.status_code == 422
    assert "Enter the camera&#x27;s password first." in resp.text
    assert next(iter(changed.values())) in resp.text  # what was typed stays
    assert "Password saved" not in resp.text
    # A second try with the same new details is no way round it.
    assert "password first" in _press_test(client, **changed)["message"]
    assert _enter_camera(client, password="", **changed).status_code == 422
    assert camera_at == [("192.168.1.60", "admin", "right")]  # only the first camera


def test_the_result_is_logged_without_the_password(client, camera_at, caplog):
    with caplog.at_level("INFO"):
        _press_test(client, password="right")
        _press_test(client, password="wrong-secret")
    said = [
        r.getMessage() for r in caplog.records if "onnection test" in r.getMessage()
    ]
    assert len(said) == 2
    assert "Connected to" in said[0] and "rejected the sign-in" in said[1]
    assert "right" not in caplog.text and "wrong-secret" not in caplog.text


# ── What setup says ──


def test_setup_speaks_plainly(client, config_path):
    welcome = client.get("/setup/welcome").text
    assert "Choose where videos are saved and connect your camera." in welcome
    storage = client.get("/setup/storage").text
    assert "Games can take tens of GB." in storage and " GB free." in storage
    camera = client.get("/setup/camera").text
    assert "The password you set in the camera&#x27;s own app" in camera
    assert "Team games are Unlisted" in client.get("/setup/youtube").text
    tracking = client.get("/setup/tracking").text
    assert "Built in (free)" in tracking and "Homegrown" not in tracking
    for page in (welcome, storage, camera, tracking):
        assert "config.ini" not in page


def test_the_review_says_what_happens_next(client):
    _to_camera_step(client)
    page = client.get("/setup/summary").text
    assert "Reolink camera at <code>192.168.1.60</code>" in page
    assert "config.ini" not in page and "/config</a>" not in page
    assert "After you save, Soccer-Cam looks for new recordings" in page


@pytest.mark.parametrize(
    ("connection", "says"),
    [
        ({"connected": True, "quota_project": "p"}, "Finished games upload"),
        ({"connected": True, "quota_project": None}, "Uploads won&rsquo;t start"),
        ({"connected": False, "quota_project": None}, "Not set up"),
    ],
)
def test_the_review_tells_the_true_youtube_state(client, monkeypatch, connection, says):
    monkeypatch.setattr(
        "video_grouper.web.youtube_connect.youtube_connection",
        lambda storage: {"available": True, **connection},
    )
    _to_camera_step(client)
    page = client.get("/setup/summary").text
    assert says in page.split("<dt>YouTube</dt>")[1].split("</dd>")[0]
