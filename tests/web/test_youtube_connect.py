"""Tests for Connect YouTube (publisher client) + quota-project web flow."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
from urllib.parse import parse_qs, urlparse

import pytest
import requests
from fastapi.testclient import TestClient

from video_grouper.api_integrations.ttt_api import saved_session_path
from video_grouper.utils import youtube_upload
from video_grouper.utils.config import TTTConfig
from video_grouper.utils.storage_move import move_ttt_session
from video_grouper.utils.youtube_quota_project import write_quota_project
from video_grouper.web import youtube_connect
from video_grouper.web.auth_server import (
    _render_youtube_section,
    create_app,
)

PUBLISHER_ID = "publisher.apps.googleusercontent.com"
_SAME_ORIGIN = {"origin": "http://localhost:8765"}


def _jwt(claims: dict) -> str:
    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"e30.{body}.sig"


@pytest.fixture(autouse=True)
def _reset():
    youtube_connect.reset_state()
    yield
    youtube_connect.reset_state()


@pytest.fixture
def publisher(monkeypatch):
    installed = youtube_upload.EMBEDDED_CLIENT_CONFIG["installed"]
    monkeypatch.setitem(installed, "client_id", PUBLISHER_ID)
    monkeypatch.setitem(installed, "client_secret", "publisher-secret")


@pytest.fixture
def no_publisher(monkeypatch):
    installed = youtube_upload.EMBEDDED_CLIENT_CONFIG["installed"]
    monkeypatch.setitem(installed, "client_id", "")
    monkeypatch.setitem(installed, "client_secret", "")


@pytest.fixture
def client(tmp_path):
    app = create_app(TTTConfig(), str(tmp_path), config_path=tmp_path / "config.ini")
    with TestClient(app, base_url="http://localhost:8765", headers=_SAME_ORIGIN) as c:
        yield c


def _write_publisher_token(storage, client_id=PUBLISHER_ID):
    yt = storage / "youtube"
    yt.mkdir(parents=True, exist_ok=True)
    (yt / "token.json").write_text(
        json.dumps(
            {
                "token": "at",
                "refresh_token": "rt",
                "token_uri": "https://oauth2.googleapis.com/token",
                "client_id": client_id,
                "client_secret": "s",
                "scopes": youtube_upload.PUBLISHER_SCOPES,
                "expiry": "2999-01-01T00:00:00Z",
            }
        )
    )


class _FakeFlow:
    """Stands in for InstalledAppFlow on the callback leg."""

    ALL = (
        "openid https://www.googleapis.com/auth/userinfo.email "
        "https://www.googleapis.com/auth/youtube.upload "
        "https://www.googleapis.com/auth/youtube.readonly "
        "https://www.googleapis.com/auth/youtube "
        "https://www.googleapis.com/auth/cloudplatformprojects "
        "https://www.googleapis.com/auth/service.management"
    )

    def __init__(self, email, scope=ALL):
        self.oauth2session = type("S", (), {"token": {"scope": scope}})()
        self.credentials = type(
            "C",
            (),
            {
                "id_token": _jwt({"email": email}),
                "to_json": lambda self: json.dumps(
                    {"client_id": PUBLISHER_ID, "refresh_token": "rt"}
                ),
            },
        )()

    def fetch_token(self, code):
        assert code == "the-code"


# ---------------------------------------------------------------- availability


def test_connect_without_publisher_client_explains(client, no_publisher):
    resp = client.get("/auth/youtube/connect", follow_redirects=False)
    assert resp.status_code == 404
    assert "your own Google Cloud client" in resp.text


def test_dashboard_without_publisher_shows_only_byo(tmp_path, no_publisher):
    html = _render_youtube_section(tmp_path)
    assert "/auth/youtube/connect" not in html
    assert "client_secret.json" in html


# ---------------------------------------------------------------- consent 1


def test_connect_redirects_with_account_chooser(client, publisher):
    resp = client.get(
        "/auth/youtube/connect?return_to=/setup/youtube", follow_redirects=False
    )
    assert resp.status_code == 302
    q = parse_qs(urlparse(resp.headers["location"]).query)
    assert q["client_id"] == [PUBLISHER_ID]
    assert q["prompt"] == ["select_account consent"]
    assert q["access_type"] == ["offline"]
    asked = q["scope"][0].split()
    assert "https://www.googleapis.com/auth/youtube" in asked
    assert "https://www.googleapis.com/auth/userinfo.email" in asked
    assert not any("youtube.upload" in scope for scope in asked)
    assert q["redirect_uri"] == ["http://localhost:8765/auth/youtube/connect/callback"]


def test_connect_callback_saves_token_then_asks_for_quota(
    client, publisher, tmp_path, monkeypatch
):
    resp = client.get(
        "/auth/youtube/connect?return_to=/setup/youtube", follow_redirects=False
    )
    state = parse_qs(urlparse(resp.headers["location"]).query)["state"][0]
    monkeypatch.setattr(
        youtube_upload, "make_publisher_flow", lambda *a, **k: _FakeFlow("a@x.com")
    )
    resp = client.get(
        f"/auth/youtube/connect/callback?code=the-code&state={state}",
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert resp.headers["location"] == "/auth/youtube/quota?return_to=/setup/youtube"
    assert (tmp_path / "youtube" / "token.json").exists()


def test_reconnecting_same_account_keeps_project(
    client, publisher, tmp_path, monkeypatch
):
    write_quota_project(tmp_path / "youtube", "soccer-cam-keep0001", "a@x.com")
    resp = client.get("/auth/youtube/connect", follow_redirects=False)
    state = parse_qs(urlparse(resp.headers["location"]).query)["state"][0]
    monkeypatch.setattr(
        youtube_upload, "make_publisher_flow", lambda *a, **k: _FakeFlow("a@x.com")
    )
    resp = client.get(
        f"/auth/youtube/connect/callback?code=the-code&state={state}",
        follow_redirects=False,
    )
    assert resp.headers["location"] == "/"
    assert (tmp_path / "youtube" / "quota_project.json").exists()


def test_connecting_different_account_drops_old_project(
    client, publisher, tmp_path, monkeypatch
):
    write_quota_project(tmp_path / "youtube", "soccer-cam-old00001", "a@x.com")
    resp = client.get("/auth/youtube/connect", follow_redirects=False)
    state = parse_qs(urlparse(resp.headers["location"]).query)["state"][0]
    monkeypatch.setattr(
        youtube_upload, "make_publisher_flow", lambda *a, **k: _FakeFlow("b@x.com")
    )
    resp = client.get(
        f"/auth/youtube/connect/callback?code=the-code&state={state}",
        follow_redirects=False,
    )
    assert resp.headers["location"].startswith("/auth/youtube/quota")
    assert not (tmp_path / "youtube" / "quota_project.json").exists()


def test_connect_callback_rejects_unknown_state(client, publisher):
    resp = client.get("/auth/youtube/connect/callback?code=c&state=forged")
    assert resp.status_code == 400


def test_return_to_cannot_leave_the_server(client, publisher):
    resp = client.get(
        "/auth/youtube/connect?return_to=//evil.example", follow_redirects=False
    )
    state = parse_qs(urlparse(resp.headers["location"]).query)["state"][0]
    assert youtube_connect._states[state]["return_to"] == "/"


# ---------------------------------------------------------------- consent 2


def test_quota_start_is_online_only_with_login_hint(
    client, publisher, tmp_path, monkeypatch
):
    _write_publisher_token(tmp_path)
    monkeypatch.setattr(youtube_connect, "_account_email", lambda creds: "a@x.com")
    resp = client.get("/auth/youtube/quota/start", follow_redirects=False)
    assert resp.status_code == 302
    q = parse_qs(urlparse(resp.headers["location"]).query)
    assert q["access_type"] == ["online"]  # no refresh token for Cloud scopes
    assert q["login_hint"] == ["a@x.com"]
    assert "cloudplatformprojects" in q["scope"][0]
    assert "service.management" in q["scope"][0]
    assert "cloud-platform" not in q["scope"][0]


def test_quota_start_without_youtube_goes_to_connect(client, publisher):
    resp = client.get("/auth/youtube/quota/start", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"].startswith("/auth/youtube/connect")


def test_quota_callback_refuses_a_different_account(
    client, publisher, tmp_path, monkeypatch
):
    _write_publisher_token(tmp_path)
    monkeypatch.setattr(youtube_connect, "_account_email", lambda creds: "a@x.com")
    resp = client.get("/auth/youtube/quota/start", follow_redirects=False)
    state = parse_qs(urlparse(resp.headers["location"]).query)["state"][0]
    monkeypatch.setattr(
        youtube_upload, "make_publisher_flow", lambda *a, **k: _FakeFlow("b@x.com")
    )
    resp = client.get(f"/auth/youtube/quota/callback?code=the-code&state={state}")
    assert resp.status_code == 400
    assert "different Google account" in resp.text
    assert youtube_connect._job["provisioner"] is None


def test_quota_callback_starts_provisioner(client, publisher, tmp_path, monkeypatch):
    _write_publisher_token(tmp_path)
    monkeypatch.setattr(youtube_connect, "_account_email", lambda creds: "a@x.com")
    resp = client.get("/auth/youtube/quota/start", follow_redirects=False)
    state = parse_qs(urlparse(resp.headers["location"]).query)["state"][0]
    monkeypatch.setattr(
        youtube_upload, "make_publisher_flow", lambda *a, **k: _FakeFlow("a@x.com")
    )
    started = []

    class _Prov:
        def __init__(self, setup, yt, on_ready):
            self.on_ready = on_ready
            self.status = {"phase": "creating", "done": False, "message": "m"}

        def start(self):
            started.append(self)
            self.on_ready("soccer-cam-new00001", True)
            self.status = {"phase": "ready", "done": True, "message": "ok"}

    monkeypatch.setattr(
        "video_grouper.utils.youtube_quota_project.QuotaProjectProvisioner", _Prov
    )
    resp = client.get(
        f"/auth/youtube/quota/callback?code=the-code&state={state}",
        follow_redirects=False,
    )
    assert resp.status_code == 303 and started
    saved = json.loads((tmp_path / "youtube" / "quota_project.json").read_text())
    assert saved == {**saved, "project_id": "soccer-cam-new00001", "account": "a@x.com"}
    assert client.get("/auth/youtube/quota/status").json()["phase"] == "ready"


# ---------------------------------------------------------------- pages


def test_dashboard_offers_connect_with_byo_behind_disclosure(tmp_path, publisher):
    html = _render_youtube_section(tmp_path)
    assert 'href="/auth/youtube/connect"' in html
    assert "Use my own Google Cloud client" in html


def test_dashboard_flags_missing_quota_project(tmp_path, publisher):
    _write_publisher_token(tmp_path)
    html = _render_youtube_section(tmp_path)
    assert "start until this is done." in html
    assert "/auth/youtube/quota" in html


def test_dashboard_shows_quota_project(tmp_path, publisher):
    _write_publisher_token(tmp_path)
    write_quota_project(tmp_path / "youtube", "soccer-cam-abc12345", "a@x.com")
    html = _render_youtube_section(tmp_path)
    assert "soccer-cam-abc12345" in html and "a@x.com" in html


def test_status_page_keeps_youtube_connection_optional(tmp_path, publisher):
    app = create_app(TTTConfig(), str(tmp_path))
    with TestClient(app, base_url="http://localhost:8765") as client:
        resp = client.get("/", follow_redirects=False)
    assert resp.status_code == 200
    assert 'href="/auth/youtube/connect"' in resp.text


def test_quota_page_explains_before_asking(client, publisher, tmp_path):
    _write_publisher_token(tmp_path)
    resp = client.get("/auth/youtube/quota")
    assert "One last step: set up your free upload allowance." in resp.text
    assert "never saves it" in resp.text


# A stand-in for the page: just the elements the status script touches. The
# script runs one poll; the stubbed setTimeout stops it there.
_PAGE_HARNESS = """
const els = {};
const make = () => ({hidden: true, textContent: '', className: '', href: 'NEXT'});
let movedTo = null;
global.window = {location: {replace: (url) => { movedTo = url; }}};
global.document = {getElementById: (id) => (els[id] = els[id] || make())};
global.setTimeout = () => {};
global.fetch = async () => ({json: async () => (STATUS)});
SCRIPT
setImmediate(() => console.log(JSON.stringify({...els, movedTo})));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node runs the page script")
@pytest.mark.parametrize(
    ("phase", "done", "has_channel", "terms", "buttons", "retry", "moves_on"),
    [
        ("needs_terms", False, None, True, False, False, False),
        ("ready", True, True, False, True, False, True),
        ("ready", True, False, False, True, False, False),
        ("failed", True, None, False, True, True, False),
    ],
)
def test_quota_status_script_shows_the_right_controls(
    phase, done, has_channel, terms, buttons, retry, moves_on
):
    status = json.dumps(
        {"phase": phase, "done": done, "message": "m", "has_channel": has_channel}
    )
    script = _PAGE_HARNESS.replace("STATUS", status).replace(
        "SCRIPT", youtube_connect._STATUS_JS
    )
    result = subprocess.run(
        ["node", "-"], input=script, capture_output=True, text=True, check=True
    )
    els = json.loads(result.stdout)
    assert els["quota-status"]["textContent"] == "m"
    assert (not els["quota-terms"]["hidden"]) is terms
    assert (not els["quota-done"]["hidden"]) is buttons
    visible_retry = buttons and not els["quota-retry"]["hidden"]
    assert visible_retry is retry
    assert els["movedTo"] == ("NEXT" if moves_on else None)


@pytest.mark.parametrize(
    ("return_to", "onward"),
    [("/", "/"), ("/setup/youtube", "/setup/youtube?ready=1")],
)
def test_progress_page_knows_where_to_go_next(
    client, publisher, tmp_path, monkeypatch, return_to, onward
):
    _write_publisher_token(tmp_path)

    class _Running:
        status = {"phase": "creating", "done": False, "message": "m"}

    monkeypatch.setitem(youtube_connect._job, "provisioner", _Running())
    page = client.get(f"/auth/youtube/quota?return_to={return_to}").text
    assert f'id="quota-next" href="{onward}"' in page


@pytest.mark.parametrize("has_channel", [True, False])
def test_status_after_a_restart_still_tells_if_there_is_a_channel(
    client, publisher, tmp_path, has_channel
):
    _write_publisher_token(tmp_path)
    write_quota_project(
        tmp_path / "youtube", "soccer-cam-abc12345", "a@x.com", has_channel
    )
    status = client.get("/auth/youtube/quota/status").json()
    assert status["phase"] == "ready" and status["has_channel"] is has_channel


def test_quota_progress_is_announced(client, publisher, tmp_path, monkeypatch):
    _write_publisher_token(tmp_path)

    class _Running:
        status = {"phase": "creating", "done": False, "message": "m"}

    monkeypatch.setitem(youtube_connect._job, "provisioner", _Running())
    resp = client.get("/auth/youtube/quota")
    assert 'id="quota-status" class="muted" role="status"' in resp.text


# ---------------------------------------------------------------- wizard


def test_wizard_youtube_step_leads_with_connect(client, publisher, tmp_path):
    client.get("/setup/welcome")
    client.post("/setup/storage", data={"storage_path": str(tmp_path)})
    resp = client.get("/setup/youtube")
    assert "/auth/youtube/connect?return_to=/setup/youtube" in resp.text
    assert "Use my own Google Cloud client" in resp.text


def test_wizard_names_the_app_google_shows(client, publisher, tmp_path):
    client.get("/setup/welcome")
    client.post("/setup/storage", data={"storage_path": str(tmp_path)})
    page = client.get("/setup/youtube").text
    asks = page.split("Google will ask")[1].split("</p>")[0]
    assert "Soccer-Cam" in asks and "Team Tech Tools" not in asks


@pytest.mark.parametrize(
    ("query", "has_channel", "long_uploads", "moves_on"),
    [
        ("?ready=1", True, "allowed", True),
        ("?ready=1", True, None, True),
        ("?ready=1", True, "eligible", False),
        ("?ready=1", False, "allowed", False),
        ("", True, "allowed", False),
    ],
)
def test_wizard_moves_on_only_when_youtube_needs_nothing_more(
    client,
    publisher,
    tmp_path,
    monkeypatch,
    query,
    has_channel,
    long_uploads,
    moves_on,
):
    monkeypatch.setattr(
        "video_grouper.web.setup.router._youtube_long_uploads_status",
        lambda storage: long_uploads,
    )
    client.get("/setup/welcome")
    client.post("/setup/storage", data={"storage_path": str(tmp_path)})
    _write_publisher_token(tmp_path)
    write_quota_project(
        tmp_path / "youtube", "soccer-cam-abc12345", "a@x.com", has_channel
    )
    resp = client.get(f"/setup/youtube{query}", follow_redirects=False)
    if moves_on:
        assert resp.status_code == 303
        assert resp.headers["location"] == "/setup/summary"
    else:
        assert resp.status_code == 200


def test_wizard_ttt_step_offers_sign_in_with_return(client):
    resp = client.get("/setup/ttt")
    assert 'href="/login?return_to=/setup/ttt"' in resp.text


def test_move_ttt_session(tmp_path):
    svc, wiz = tmp_path / "svc", tmp_path / "wiz"
    endpoint = "https://ttt.example"
    (svc / "ttt").mkdir(parents=True)
    source = saved_session_path(svc, endpoint)
    destination = saved_session_path(wiz, endpoint)
    other_endpoint = "https://other.example"
    session = {"api_base_url": endpoint, "access_token": "current"}
    source.write_text(json.dumps(session), encoding="utf-8")
    move_ttt_session(str(svc), str(wiz), other_endpoint)
    assert not destination.exists()

    move_ttt_session(str(svc), str(wiz), endpoint)
    assert json.loads(destination.read_text()) == session
    source.write_text(
        json.dumps({**session, "access_token": "later"}), encoding="utf-8"
    )
    move_ttt_session(str(svc), str(wiz), endpoint)
    assert json.loads(destination.read_text()) == session

    other_session = saved_session_path(wiz, other_endpoint)
    other_session.write_text(
        json.dumps({"api_base_url": other_endpoint}), encoding="utf-8"
    )
    move_ttt_session(str(svc), str(wiz), endpoint)
    assert json.loads(other_session.read_text())["api_base_url"] == other_endpoint


def test_no_channel_is_surfaced_not_hidden(tmp_path, publisher):
    """U8: quota works but uploads would fail -- say so up front."""
    _write_publisher_token(tmp_path)
    write_quota_project(tmp_path / "youtube", "soccer-cam-abc12345", "a@x.com", False)
    assert "youtube.com/create_channel" in _render_youtube_section(tmp_path)
    write_quota_project(tmp_path / "youtube", "soccer-cam-abc12345", "a@x.com", True)
    assert "create_channel" not in _render_youtube_section(tmp_path)


def _google_grants(monkeypatch, *scopes, email="a@x.com"):
    """Google's answer to the code, through the real sign-in library: it objects
    by itself when fewer permissions come back than were asked for."""
    granted = [
        "openid",
        "https://www.googleapis.com/auth/userinfo.email",
        *(f"https://www.googleapis.com/auth/{scope}" for scope in scopes),
    ]
    answer = requests.Response()
    answer.status_code = 200
    answer.headers["content-type"] = "application/json"
    answer.request = requests.Request("POST", "https://google.example").prepare()
    answer._content = json.dumps(
        {
            "access_token": "at",
            "refresh_token": "rt",
            "token_type": "Bearer",
            "expires_in": 3599,
            "id_token": _jwt({"email": email}),
            "scope": " ".join(granted),
        }
    ).encode()
    monkeypatch.setattr(requests.Session, "request", lambda *a, **k: answer)


def _state(client, start):
    resp = client.get(f"{start}?return_to=/setup/youtube", follow_redirects=False)
    return parse_qs(urlparse(resp.headers["location"]).query)["state"][0]


_PROJECTS_BOX = "Manage your Cloud Platform projects"
_SERVICES_BOX = "Manage your Google API service configuration"


@pytest.mark.parametrize(
    ("checked", "named"),
    [
        ((), {_PROJECTS_BOX, _SERVICES_BOX}),
        (("cloudplatformprojects",), {_SERVICES_BOX}),
        (("service.management",), {_PROJECTS_BOX}),
    ],
)
def test_an_unchecked_cloud_permission_is_named_with_a_way_back(
    client, publisher, tmp_path, monkeypatch, checked, named
):
    _write_publisher_token(tmp_path)
    monkeypatch.setattr(youtube_connect, "_account_email", lambda creds: "a@x.com")
    state = _state(client, "/auth/youtube/quota/start")
    _google_grants(monkeypatch, *checked)
    resp = client.get(f"/auth/youtube/quota/callback?code=the-code&state={state}")
    assert resp.status_code == 400
    assert {box for box in (_PROJECTS_BOX, _SERVICES_BOX) if box in resp.text} == named
    assert 'href="/auth/youtube/quota/start?return_to=/setup/youtube"' in resp.text
    assert "Scope has changed" not in resp.text
    assert youtube_connect._job["provisioner"] is None


def test_an_unchecked_youtube_permission_is_named_with_a_way_back(
    client, publisher, tmp_path, monkeypatch
):
    """Without it every upload would fail later while the page said connected."""
    state = _state(client, "/auth/youtube/connect")
    _google_grants(monkeypatch)
    resp = client.get(f"/auth/youtube/connect/callback?code=the-code&state={state}")
    assert resp.status_code == 400
    assert "check <strong>Manage your YouTube account</strong>" in resp.text
    assert 'href="/auth/youtube/connect?return_to=/setup/youtube"' in resp.text
    assert "Scope has changed" not in resp.text
    assert not (tmp_path / "youtube" / "token.json").exists()


@pytest.mark.parametrize("scopes", [("youtube",), ("youtube", "youtube.upload")])
def test_a_checked_youtube_permission_connects(
    client, publisher, tmp_path, monkeypatch, scopes
):
    """Also when Google adds one that was given earlier."""
    state = _state(client, "/auth/youtube/connect")
    _google_grants(monkeypatch, *scopes)
    resp = client.get(
        f"/auth/youtube/connect/callback?code=the-code&state={state}",
        follow_redirects=False,
    )
    assert resp.status_code == 303
    saved = json.loads((tmp_path / "youtube" / "token.json").read_text())
    assert saved["refresh_token"] == "rt" and saved["client_id"] == PUBLISHER_ID


@pytest.mark.parametrize("page", ["/auth/youtube/connect", "/auth/youtube/quota/start"])
def test_cancel_on_googles_page_offers_another_try(
    client, publisher, tmp_path, monkeypatch, page
):
    _write_publisher_token(tmp_path)
    monkeypatch.setattr(youtube_connect, "_account_email", lambda creds: "a@x.com")
    state = _state(client, page)
    callback = page.replace("/start", "") + "/callback"
    resp = client.get(f"{callback}?error=access_denied&state={state}")
    assert resp.status_code == 400
    assert f'href="{page}?return_to=/setup/youtube"' in resp.text
    assert "access_denied" not in resp.text


def test_the_boxes_are_mentioned_before_each_google_page(client, publisher, tmp_path):
    client.get("/setup/welcome")
    client.post("/setup/storage", data={"storage_path": str(tmp_path)})
    before_youtube = [
        client.get("/setup/youtube").text,
        client.get("/auth/youtube/quota").text,
        _render_youtube_section(tmp_path),
    ]
    _write_publisher_token(tmp_path)
    for page in before_youtube:
        assert page.index("check every permission box") < page.index(
            'href="/auth/youtube/connect'
        )
    page = client.get("/auth/youtube/quota").text
    assert page.index("check every permission box") < page.index(
        'href="/auth/youtube/quota/start'
    )


def test_the_youtube_permission_alone_is_enough(
    client, publisher, tmp_path, monkeypatch
):
    resp = client.get("/auth/youtube/connect", follow_redirects=False)
    state = parse_qs(urlparse(resp.headers["location"]).query)["state"][0]
    monkeypatch.setattr(
        youtube_upload,
        "make_publisher_flow",
        lambda *a, **k: _FakeFlow(
            "a@x.com", scope="openid https://www.googleapis.com/auth/youtube"
        ),
    )
    resp = client.get(
        f"/auth/youtube/connect/callback?code=the-code&state={state}",
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert (tmp_path / "youtube" / "token.json").exists()


def test_the_terms_are_linked_above_every_connect_button(client, publisher, tmp_path):
    client.get("/setup/welcome")
    for page in (
        client.get("/setup/youtube").text,
        client.get("/auth/youtube/quota").text,
        _render_youtube_section(tmp_path),
    ):
        button = page.index('href="/auth/youtube/connect')
        terms = page.index('href="https://www.youtube.com/t/terms"')
        assert terms < button
        assert page.index('href="https://www.teamtechtools.com/privacy"') < button


def test_quota_start_with_revoked_token_asks_to_reconnect(
    client, publisher, tmp_path, monkeypatch
):
    _write_publisher_token(tmp_path)

    def _revoked(token_file):
        raise RuntimeError("invalid_grant: Token has been expired or revoked.")

    monkeypatch.setattr(youtube_connect, "_raw_youtube_credentials", _revoked)
    resp = client.get("/auth/youtube/quota/start", follow_redirects=False)
    assert resp.status_code == 400
    assert "/auth/youtube/connect" in resp.text


def test_reconnecting_forgets_a_finished_provisioning_run(
    client, publisher, tmp_path, monkeypatch
):
    done = type(
        "P", (), {"status": {"phase": "ready", "done": True, "message": "ok"}}
    )()
    youtube_connect._job["provisioner"] = done
    resp = client.get("/auth/youtube/connect", follow_redirects=False)
    state = parse_qs(urlparse(resp.headers["location"]).query)["state"][0]
    monkeypatch.setattr(
        youtube_upload, "make_publisher_flow", lambda *a, **k: _FakeFlow("b@x.com")
    )
    client.get(
        f"/auth/youtube/connect/callback?code=the-code&state={state}",
        follow_redirects=False,
    )
    assert youtube_connect._job["provisioner"] is None
    assert client.get("/auth/youtube/quota/status").json()["phase"] == "idle"


@pytest.mark.parametrize("status", ["eligible", "disallowed"])
def test_wizard_holds_a_publisher_channel_that_cannot_keep_full_games(
    client, publisher, tmp_path, monkeypatch, status
):
    """A connected channel capped at 15 minutes would accept every game and
    then lose it: setup asks for verification before it continues."""
    from video_grouper.web.setup import router

    _write_publisher_token(tmp_path)
    write_quota_project(tmp_path / "youtube", "soccer-cam-abc12345", "a@x.com", True)
    monkeypatch.setattr(router, "_youtube_long_uploads_status", lambda s: status)
    client.get("/setup/welcome")
    client.post("/setup/storage", data={"storage_path": str(tmp_path)})
    page = client.get("/setup/youtube").text
    assert "youtube.com/verify" in page
    assert 'href="/setup/summary"' not in page
    assert "/auth/youtube/connect?return_to=/setup/youtube" in page


@pytest.mark.parametrize("status", ["allowed", None])
def test_wizard_continues_with_a_verified_or_unknown_publisher_channel(
    client, publisher, tmp_path, monkeypatch, status
):
    from video_grouper.web.setup import router

    _write_publisher_token(tmp_path)
    write_quota_project(tmp_path / "youtube", "soccer-cam-abc12345", "a@x.com", True)
    monkeypatch.setattr(router, "_youtube_long_uploads_status", lambda s: status)
    client.get("/setup/welcome")
    client.post("/setup/storage", data={"storage_path": str(tmp_path)})
    page = client.get("/setup/youtube").text
    assert 'href="/setup/summary"' in page
    assert "youtube.com/verify" not in page


def test_own_client_steps_explain_the_testing_sign_in_limit():
    from video_grouper.web.setup.router import _render_youtube_body

    body = _render_youtube_body(False, False)
    assert "Publish app" in body
    assert "7 days" in body
