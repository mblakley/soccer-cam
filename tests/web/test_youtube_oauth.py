"""Tests for the YouTube OAuth wizard step + dashboard endpoints."""

import json
import time
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from video_grouper.utils.config import TTTConfig
from video_grouper.web import auth_server
from video_grouper.web.auth_server import (
    _read_youtube_status,
    _render_auth_flags_banner,
    _render_youtube_section,
    create_app,
)

_DESKTOP_CLIENT_SECRET = {
    "installed": {
        "client_id": "fake-client.apps.googleusercontent.com",
        "project_id": "fake-project",
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
        "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
        "client_secret": "fake-secret-value",
        "redirect_uris": ["http://localhost"],
    }
}


@pytest.fixture
def storage(tmp_path):
    return tmp_path


@pytest.fixture
def client(storage, tmp_path):
    # Pass a config_path so the wizard router (`/setup/*`) is mounted —
    # otherwise GET /setup/youtube returns 404 in tests. The path
    # doesn't need to exist; the wizard creates it on /finish.
    config_path = tmp_path / "config.ini"
    app = create_app(TTTConfig(), str(storage), config_path=config_path)
    # The Origin/Referer middleware rejects POSTs without an origin
    # header. TestClient doesn't send one by default; we pin it to a
    # loopback host that's in the middleware's allow-list.
    with TestClient(
        app,
        base_url="http://localhost:8765",
        headers={"origin": "http://localhost:8765"},
    ) as c:
        yield c


def _write_client_secret(storage):
    yt_dir = storage / "youtube"
    yt_dir.mkdir(parents=True, exist_ok=True)
    (yt_dir / "client_secret.json").write_text(
        json.dumps(_DESKTOP_CLIENT_SECRET), encoding="utf-8"
    )


def _write_token(storage, *, refresh="r", expiry="2099-01-01T00:00:00Z"):
    yt_dir = storage / "youtube"
    yt_dir.mkdir(parents=True, exist_ok=True)
    (yt_dir / "token.json").write_text(
        json.dumps(
            {
                "token": "fake-access",
                "refresh_token": refresh,
                "client_id": "fake-client.apps.googleusercontent.com",
                "client_secret": "fake-secret",
                "expiry": expiry,
                "scopes": ["https://www.googleapis.com/auth/youtube.upload"],
            }
        ),
        encoding="utf-8",
    )


# ----- _read_youtube_status ---------------------------------------------------


def test_read_status_missing_file(storage):
    s = _read_youtube_status(storage / "youtube" / "token.json")
    assert s["authorized"] is False
    assert s["identity"] is None


def test_read_status_no_refresh_token(storage):
    yt_dir = storage / "youtube"
    yt_dir.mkdir()
    (yt_dir / "token.json").write_text(json.dumps({"token": "x"}), encoding="utf-8")
    s = _read_youtube_status(yt_dir / "token.json")
    assert s["authorized"] is False


def test_read_status_full_token(storage):
    _write_token(storage)
    s = _read_youtube_status(storage / "youtube" / "token.json")
    assert s["authorized"] is True
    assert s["identity"] == "fake-client.apps.googleusercontent.com"


# ----- _render_youtube_section ------------------------------------------------


def test_render_section_no_credentials(storage):
    html = _render_youtube_section(storage)
    assert "not configured" in html.lower()
    assert "/auth/youtube/upload-credentials" in html
    assert "/setup/youtube" in html


def test_render_section_credentials_only(storage):
    _write_client_secret(storage)
    html = _render_youtube_section(storage)
    assert "Authorize" in html
    assert "/auth/youtube/start" in html


def test_render_section_authorized(storage):
    _write_client_secret(storage)
    _write_token(storage)
    html = _render_youtube_section(storage)
    assert "Authorized under" in html
    assert "fake-client" in html


# ----- _render_auth_flags_banner ----------------------------------------------


def test_banner_adds_youtube_reauth_button(storage):
    (storage / "youtube_auth_needed.json").write_text(
        json.dumps(
            {
                "provider": "youtube",
                "since": "2026-05-10T00:00:00Z",
                "last_error": "invalid_grant",
            }
        ),
        encoding="utf-8",
    )
    html = _render_auth_flags_banner(storage)
    assert "Re-authenticate" in html
    assert "/auth/youtube/start" in html


def test_banner_empty_when_no_flag(storage):
    assert _render_auth_flags_banner(storage) == ""


# ----- /auth/youtube/start ----------------------------------------------------


def test_start_400_without_client_secret(client):
    r = client.get("/auth/youtube/start", follow_redirects=False)
    assert r.status_code == 400
    assert "client_secret.json" in r.text


def test_start_redirects_to_google_with_state(client, storage):
    _write_client_secret(storage)
    r = client.get("/auth/youtube/start", follow_redirects=False)
    assert r.status_code == 302
    location = r.headers["location"]
    parsed = urlparse(location)
    assert parsed.netloc == "accounts.google.com"
    qs = parse_qs(parsed.query)
    assert qs["client_id"] == ["fake-client.apps.googleusercontent.com"]
    assert qs["state"]
    assert qs["redirect_uri"] == ["http://localhost:8765/auth/youtube/callback"]
    assert qs["access_type"] == ["offline"]
    assert qs["prompt"] == ["consent"]
    # include_granted_scopes is intentionally absent (it caused scope-change errors).
    assert "include_granted_scopes" not in qs
    state_token = qs["state"][0]
    # The state is a self-contained signed token, not a server-side dict key.
    key = auth_server._yt_state_key(storage / "youtube" / "client_secret.json")
    payload = auth_server._yt_verify_state(state_token, key)
    assert payload is not None
    assert payload["c"].endswith("/auth/youtube/callback")


def test_start_honors_return_to(client, storage):
    _write_client_secret(storage)
    r = client.get(
        "/auth/youtube/start?return_to=/setup/youtube", follow_redirects=False
    )
    state_token = parse_qs(urlparse(r.headers["location"]).query)["state"][0]
    key = auth_server._yt_state_key(storage / "youtube" / "client_secret.json")
    assert auth_server._yt_verify_state(state_token, key)["r"] == "/setup/youtube"


def test_start_rejects_external_return_to(client, storage):
    _write_client_secret(storage)
    r = client.get(
        "/auth/youtube/start?return_to=https://evil.example", follow_redirects=False
    )
    state_token = parse_qs(urlparse(r.headers["location"]).query)["state"][0]
    key = auth_server._yt_state_key(storage / "youtube" / "client_secret.json")
    # Anything not starting with a single "/" gets normalized to "/"
    assert auth_server._yt_verify_state(state_token, key)["r"] == "/"


# ----- /auth/youtube/callback -------------------------------------------------


def test_callback_rejects_missing_state(client):
    r = client.get("/auth/youtube/callback?code=abc", follow_redirects=False)
    assert r.status_code == 400
    assert "missing" in r.text.lower()


def test_callback_rejects_unknown_state(client, storage):
    _write_client_secret(storage)
    r = client.get(
        "/auth/youtube/callback?code=abc&state=nonexistent", follow_redirects=False
    )
    assert r.status_code == 400
    assert "expired" in r.text.lower() or "tampered" in r.text.lower()


def test_callback_surfaces_google_error(client):
    r = client.get("/auth/youtube/callback?error=access_denied", follow_redirects=False)
    assert r.status_code == 400
    assert "access_denied" in r.text


# ----- signed stateless OAuth state -------------------------------------------


def test_signed_state_roundtrips():
    key = b"k" * 32
    state = auth_server._yt_sign_state(
        {"r": "/setup/youtube", "c": "http://localhost:8765/cb", "t": time.time()}, key
    )
    payload = auth_server._yt_verify_state(state, key)
    assert payload is not None
    assert payload["r"] == "/setup/youtube"
    assert payload["c"] == "http://localhost:8765/cb"


def test_signed_state_rejects_tampered_or_wrong_key():
    key = b"k" * 32
    state = auth_server._yt_sign_state({"r": "/", "c": "x", "t": time.time()}, key)
    # Wrong key → signature mismatch.
    assert auth_server._yt_verify_state(state, b"x" * 32) is None
    # Tampered body → signature mismatch.
    body, sig = state.split(".", 1)
    assert auth_server._yt_verify_state(f"{body}AA.{sig}", key) is None
    # Structurally invalid.
    assert auth_server._yt_verify_state("not-a-state", key) is None


def test_signed_state_rejects_expired():
    key = b"k" * 32
    stale = time.time() - auth_server._YT_STATE_TTL_SECONDS - 1
    state = auth_server._yt_sign_state({"r": "/", "c": "x", "t": stale}, key)
    assert auth_server._yt_verify_state(state, key) is None


# ----- /auth/youtube/upload-credentials --------------------------------------


def test_upload_credentials_writes_file(client, storage):
    payload = json.dumps(_DESKTOP_CLIENT_SECRET).encode("utf-8")
    r = client.post(
        "/auth/youtube/upload-credentials",
        files={"client_secret": ("client_secret.json", payload, "application/json")},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert r.headers["location"] == "/"
    saved = (storage / "youtube" / "client_secret.json").read_bytes()
    assert json.loads(saved) == _DESKTOP_CLIENT_SECRET


def test_upload_credentials_rejects_garbage(client, storage):
    r = client.post(
        "/auth/youtube/upload-credentials",
        files={"client_secret": ("not-json.txt", b"this is not json", "text/plain")},
        follow_redirects=False,
    )
    assert r.status_code == 400
    assert not (storage / "youtube" / "client_secret.json").exists()


def test_upload_credentials_rejects_wrong_shape(client, storage):
    bad = json.dumps({"installed": {"foo": "bar"}}).encode("utf-8")
    r = client.post(
        "/auth/youtube/upload-credentials",
        files={"client_secret": ("client_secret.json", bad, "application/json")},
        follow_redirects=False,
    )
    assert r.status_code == 400
    assert "client_id" in r.text


# ----- /setup/youtube wizard step --------------------------------------------


def test_wizard_youtube_renders_upload_form_initially(client):
    r = client.get("/setup/youtube", follow_redirects=False)
    assert r.status_code == 200
    assert "client_secret.json" in r.text
    assert "/setup/youtube/upload" in r.text


# ----- ensure_valid_token: load with the token's own scopes -------------------


def test_ensure_valid_token_loads_with_token_own_scopes(tmp_path):
    """A saved token must be loaded with its OWN granted scopes (no SCOPES
    override). Forcing a superset (e.g. youtube.upload a token wasn't granted)
    makes google-auth's refresh request invalid_scope and crash mid-operation —
    regression: a youtube-only token died ~1h into a large upload."""
    from unittest.mock import patch

    from video_grouper.utils import youtube_upload

    cs = tmp_path / "client_secret.json"
    cs.write_text("{}", encoding="utf-8")
    tok = tmp_path / "token.json"
    tok.write_text(
        json.dumps(
            {
                "token": "x",
                "refresh_token": "r",
                "client_id": "c",
                "client_secret": "s",
                "token_uri": "https://oauth2.googleapis.com/token",
                "expiry": "2099-01-01T00:00:00Z",
                # subset of the historical 3-scope SCOPES
                "scopes": ["https://www.googleapis.com/auth/youtube"],
            }
        ),
        encoding="utf-8",
    )
    creds_cls = youtube_upload.google.oauth2.credentials.Credentials
    with patch.object(creds_cls, "from_authorized_user_info") as m:
        m.return_value.valid = True
        ok, _ = youtube_upload.ensure_valid_token(str(cs), str(tok))
    assert ok
    # Exactly one positional arg (the token data) and no forced scopes override.
    assert len(m.call_args.args) == 1
    assert "scopes" not in m.call_args.kwargs
