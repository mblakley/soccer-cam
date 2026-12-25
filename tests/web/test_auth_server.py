"""Tests for the headless TTT auth web server (Supabase OAuth + dashboard)."""

import base64
import json
import time
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from video_grouper.api_integrations.ttt_api import (
    TTTApiClient,
    TTTApiError,
    resolve_api_base_url,
    saved_session_path,
)
from video_grouper.models import DirectoryState
from video_grouper.task_processors.services.schedule_service import ScheduleService
from video_grouper.utils.config import Config, StorageConfig, TTTConfig, save_config
from video_grouper.web import auth_server
from video_grouper.web.auth_server import create_app


def _b64url(payload: bytes) -> str:
    return base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")


def _make_jwt(
    *, sub: str = "user-123", exp: float | int, email: str | None = None
) -> str:
    header = _b64url(json.dumps({"alg": "HS256", "typ": "JWT"}).encode("utf-8"))
    payload = {"sub": sub, "exp": exp}
    if email:
        payload["email"] = email
    body = _b64url(json.dumps(payload).encode("utf-8"))
    sig = _b64url(b"signature")
    return f"{header}.{body}.{sig}"


def _ttt_config(**overrides) -> TTTConfig:
    return TTTConfig(**overrides)


def _write_tokens(
    storage, *, jwt: str, refresh: str = "r", expires_at: float, endpoint: str = ""
):
    api_base_url = resolve_api_base_url(endpoint)
    token_file = saved_session_path(storage, api_base_url)
    token_file.parent.mkdir(parents=True, exist_ok=True)
    token_file.write_text(
        json.dumps(
            {
                "api_base_url": api_base_url,
                "access_token": jwt,
                "refresh_token": refresh,
                "expires_at": expires_at,
            }
        ),
        encoding="utf-8",
    )


def _write_game(
    storage, name: str, status: str, files: int = 0, error: str | None = None
):
    game_dir = storage / name
    game_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": status,
        "files": {f"file{i}.dav": {} for i in range(files)},
    }
    if error:
        payload["error_message"] = error
    (game_dir / "state.json").write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def storage(tmp_path):
    return tmp_path


@pytest.fixture
def client(storage):
    app = create_app(_ttt_config(), str(storage))
    # Use a loopback base_url so the auth server's Host-allowlist middleware
    # accepts the requests; the default `http://testserver` would 403.
    with TestClient(app, base_url="http://localhost:8765") as c:
        yield c


# Same-origin headers for state-changing POSTs (matches the test client's
# base_url). The middleware now requires Origin or Referer to be present.
_SAME_ORIGIN = {"origin": "http://localhost:8765"}


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_there_are_no_developer_pages(client, path):
    assert client.get(path).status_code == 404


def test_shared_recording_review_uses_current_schedule_and_resumes(
    storage, monkeypatch
):
    group = "2026.08.22-09.30.00"
    _write_game(storage, group, "combined")
    teams = ["north", "south"]
    config = Config(
        storage=StorageConfig(path=str(storage)),
        ttt=TTTConfig(enabled=True, shared_team_ids=teams),
    )
    config.setup.onboarding_completed = True
    path = storage / "config.ini"
    save_config(config, path)
    start = datetime(2026, 8, 22, 13, 30, tzinfo=UTC)
    end = start + timedelta(hours=1)
    monkeypatch.setattr(
        ScheduleService, "_recording_windows", lambda *_: [(start, end)]
    )
    monkeypatch.setattr(
        TTTApiClient,
        "get_team_assignments",
        lambda _: [{"team_id": t, "team_name": t} for t in teams],
    )
    monkeypatch.setattr(
        TTTApiClient,
        "get_schedule",
        lambda _, team, **_dates: [
            {
                "game_id": f"game-{team}",
                "start_time": start.isoformat(),
                "end_time": end.isoformat(),
                "opponent_name": "<Rivals>",
            }
        ],
    )
    resume = AsyncMock()
    server = create_app(
        config.ttt, str(storage), config_path=path, resume_recording=resume
    )
    review = f"/recordings/{group}/game"
    with TestClient(server, base_url="http://localhost:8765") as browser:
        assert f'href="{review}"' in browser.get("/").text
        page = browser.get(review)
        assert 'value="north/game-north"' in page.text
        assert "&lt;Rivals&gt;" in page.text
        payload = {"destination": "south/game-south"}
        assert browser.post(review, data=payload).status_code == 403
        rejected = browser.post(
            review,
            data={"destination": "north/game-south"},
            headers=_SAME_ORIGIN,
        )
        assert rejected.status_code == 409
        resume.assert_not_awaited()
        selected = browser.post(
            review, data=payload, headers=_SAME_ORIGIN, follow_redirects=False
        )
        assert selected.status_code == 303
        assert f'href="{review}"' not in browser.get("/").text
    state = DirectoryState(str(storage / group), strict=True)
    assert state.ttt_shared_game["ttt_team_id"] == "south"
    assert state.ttt_shared_game["game_id"] == "game-south"
    resume.assert_awaited_once_with(str(storage / group))


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------


def test_dashboard_authenticated_shows_email_when_present(storage, client):
    exp = int(time.time()) + 3600
    _write_tokens(
        storage,
        jwt=_make_jwt(sub="user-abc", exp=exp, email="mark@example.com"),
        expires_at=float(exp),
    )
    body = client.get("/").text
    assert "Signed in as" in body
    # Prefers email over the raw sub UUID.
    assert "mark@example.com" in body
    # Sign-out is a POST form, not a GET link.
    assert 'action="/logout"' in body
    assert 'method="post"' in body
    # Sign-in widgets should be gone.
    assert 'action="/login/password"' not in body
    assert 'action="/login/magic"' not in body


def test_dashboard_authenticated_falls_back_to_sub_when_no_email(storage, client):
    exp = int(time.time()) + 3600
    _write_tokens(
        storage, jwt=_make_jwt(sub="user-abc", exp=exp), expires_at=float(exp)
    )
    body = client.get("/").text
    assert "Signed in as" in body
    assert "user-abc" in body


def test_dashboard_expired_token_surfaces_warning(storage, client):
    """Expired access token AND no refresh token: genuinely signed out."""
    past = int(time.time()) - 60
    _write_tokens(
        storage,
        jwt=_make_jwt(sub="user-xyz", exp=past),
        refresh="",
        expires_at=float(past),
    )
    body = client.get("/").text
    assert "Session expired" in body
    # Re-sign-in still offered.
    assert 'href="/login"' in body


def test_dashboard_includes_pipeline_status_from_provider(storage):
    def provider():
        return {
            "queue_sizes": {"download": 2, "video": 0, "upload": 1},
            "cameras": [
                {"name": "default", "ip": "192.168.1.100", "connected": True},
                {"name": "backyard", "ip": "10.0.0.5", "connected": False},
            ],
        }

    app = create_app(_ttt_config(), str(storage), status_provider=provider)
    with TestClient(app, base_url="http://localhost:8765") as c:
        body = c.get("/").text

    # Queues
    assert "download" in body and ">2<" in body
    assert "video" in body and ">0<" in body
    # Cameras. Status labels are sentence case, matching the rest of the UI.
    assert "default" in body and "192.168.1.100" in body
    assert ">Connected<" in body or "Connected" in body
    assert "backyard" in body and "Not connected" in body


def test_dashboard_pipeline_section_when_no_status_provider(client):
    resp = client.get("/")
    assert "No live pipeline status available" in resp.text
    assert "No cameras configured" in resp.text


def test_dashboard_status_provider_exception_falls_back_silently(storage):
    def boom():
        raise RuntimeError("orchestrator down")

    app = create_app(_ttt_config(), str(storage), status_provider=boom)
    with TestClient(app, base_url="http://localhost:8765") as c:
        resp = c.get("/")
    assert resp.status_code == 200
    # Falls back to "no live status" rather than 500ing.
    assert "No live pipeline status available" in resp.text


def test_dashboard_lists_games_from_storage(storage, client):
    _write_game(storage, "2026.04.20-14.30.00", "downloaded", files=5)
    _write_game(
        storage, "2026.04.21-15.00.00", "trimmed", files=3, error="ffmpeg blew up"
    )
    # Non-game dir + ttt dir should be ignored.
    (storage / "logs").mkdir()
    (storage / "ttt").mkdir()

    body = client.get("/").text
    assert "2026.04.20-14.30.00" in body
    assert "downloaded" in body
    assert "5 files" in body
    assert "2026.04.21-15.00.00" in body
    assert "trimmed" in body
    assert "ffmpeg blew up" in body
    # logs/ shouldn't appear as a game.
    assert ">logs<" not in body


def test_dashboard_no_games_message(client):
    body = client.get("/").text
    assert "No game groups in storage yet" in body


def test_dashboard_auto_refreshes(client):
    body = client.get("/").text
    assert '<meta http-equiv="refresh"' in body


# ---------------------------------------------------------------------------
# Per-recording reprocess UI + endpoint
# ---------------------------------------------------------------------------


class TestReprocessEndpoint:
    """The dashboard exposes a per-game reprocess form that writes
    ``reprocess_request.json`` for the runner to pick up. Tests cover the
    POST endpoint contract; the spec-list patching is unit-tested in
    ``test_pipeline_reprocess.py``."""

    GAME = "2026.05.20-14.30.00"

    def test_each_game_row_has_a_reprocess_form(self, storage, client):
        _write_game(storage, self.GAME, "pipeline_complete", files=3)
        body = client.get("/").text
        assert f'action="/recordings/{self.GAME}/reprocess"' in body
        assert "stabilization_strength" in body
        for s in ("light", "standard", "heavy", "extreme"):
            assert f'value="{s}"' in body
        assert "skip detect" in body.lower()

    def test_post_writes_reprocess_request_json(self, storage, client):
        _write_game(storage, self.GAME, "pipeline_complete", files=3)
        r = client.post(
            f"/recordings/{self.GAME}/reprocess",
            data={"stabilization_strength": "extreme", "skip_detect": "1"},
            headers={"Origin": "http://localhost:8765"},
            follow_redirects=False,
        )
        assert r.status_code == 303
        assert r.headers["location"] == "/"
        out = json.loads(
            (storage / self.GAME / "reprocess_request.json").read_text(encoding="utf-8")
        )
        assert out["stabilization_strength"] == "extreme"
        assert out["skip_detect"] is True
        assert out["requested_by"] == "tray"
        assert out["requested_at"]  # ISO 8601 string
        # Its own id binds the requested render to its own upload.
        assert out["request_id"].startswith("local-")

    def test_post_without_skip_detect_falls_back_to_false(self, storage, client):
        _write_game(storage, self.GAME, "complete")
        client.post(
            f"/recordings/{self.GAME}/reprocess",
            data={"stabilization_strength": "light"},  # no skip_detect field
            headers={"Origin": "http://localhost:8765"},
            follow_redirects=False,
        )
        out = json.loads(
            (storage / self.GAME / "reprocess_request.json").read_text(encoding="utf-8")
        )
        assert out["skip_detect"] is False

    def test_post_rolls_terminal_state_back_to_queued(self, storage, client):
        """A completed game must be re-queued for the pipeline_processor
        to pick up; without this nudge the discovery loop would skip it."""
        _write_game(storage, self.GAME, "pipeline_complete")
        client.post(
            f"/recordings/{self.GAME}/reprocess",
            data={"stabilization_strength": "heavy"},
            headers={"Origin": "http://localhost:8765"},
            follow_redirects=False,
        )
        state = json.loads(
            (storage / self.GAME / "state.json").read_text(encoding="utf-8")
        )
        assert state["status"] == "pipeline_queued_reprocess"

    def test_post_leaves_in_progress_state_alone(self, storage, client):
        """Don't clobber state while the pipeline is mid-run."""
        _write_game(storage, self.GAME, "downloading")
        client.post(
            f"/recordings/{self.GAME}/reprocess",
            data={"stabilization_strength": "heavy"},
            headers={"Origin": "http://localhost:8765"},
            follow_redirects=False,
        )
        state = json.loads(
            (storage / self.GAME / "state.json").read_text(encoding="utf-8")
        )
        assert state["status"] == "downloading"

    def test_post_rejects_invalid_strength(self, storage, client):
        _write_game(storage, self.GAME, "complete")
        r = client.post(
            f"/recordings/{self.GAME}/reprocess",
            data={"stabilization_strength": "ridiculous"},
            headers={"Origin": "http://localhost:8765"},
        )
        assert r.status_code == 400

    def test_post_rejects_path_traversal(self, storage, client):
        r = client.post(
            "/recordings/..%2F..%2Fetc/reprocess",
            data={"stabilization_strength": "heavy"},
            headers={"Origin": "http://localhost:8765"},
        )
        assert r.status_code in (400, 404)

    def test_post_rejects_unknown_recording(self, storage, client):
        r = client.post(
            "/recordings/2099.01.01-00.00.00/reprocess",
            data={"stabilization_strength": "heavy"},
            headers={"Origin": "http://localhost:8765"},
        )
        assert r.status_code == 404

    def _seed_running_state(self, storage):
        """Make is_pipeline_running return True for the test game."""
        (storage / self.GAME / "pipeline_state.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "input_path": "",
                    "output_path": "",
                    "artifacts": {},
                    "steps": [
                        {
                            "step_id": "stabilize",
                            "type": "stabilize",
                            "status": "running",
                        }
                    ],
                }
            )
        )

    def test_post_rejected_with_409_when_pipeline_running(self, storage, client):
        """Single in-flight reprocess: a POST while a run is in progress
        must fail rather than overwriting the request file mid-run."""
        _write_game(storage, self.GAME, "running", files=3)
        self._seed_running_state(storage)
        r = client.post(
            f"/recordings/{self.GAME}/reprocess",
            data={"stabilization_strength": "extreme", "skip_detect": "1"},
            headers={"Origin": "http://localhost:8765"},
        )
        assert r.status_code == 409
        assert not (storage / self.GAME / "reprocess_request.json").exists()

    def test_dashboard_shows_cancel_button_when_running(self, storage, client):
        """Form is replaced by a Cancel button while the pipeline is
        running — the user can't change settings without cancelling first."""
        _write_game(storage, self.GAME, "running", files=3)
        self._seed_running_state(storage)
        body = client.get("/").text
        assert f"/recordings/{self.GAME}/cancel" in body
        assert "Cancel" in body
        # The strength <select> should be gone for this row.
        assert 'name="stabilization_strength"' not in body

    def test_cancel_writes_marker(self, storage, client):
        _write_game(storage, self.GAME, "running")
        self._seed_running_state(storage)
        r = client.post(
            f"/recordings/{self.GAME}/cancel",
            headers={"Origin": "http://localhost:8765"},
            follow_redirects=False,
        )
        assert r.status_code == 303
        marker = storage / self.GAME / "cancel_request.json"
        assert marker.exists()
        # Marker carries a timestamp so post-mortem logs can see when it happened.
        body = json.loads(marker.read_text())
        assert "requested_at" in body

    def test_cancel_rejected_when_not_running(self, storage, client):
        """A cancel for a completed group is a user error — return 409
        so the dashboard surfaces it instead of silently doing nothing."""
        _write_game(storage, self.GAME, "pipeline_complete")
        r = client.post(
            f"/recordings/{self.GAME}/cancel",
            headers={"Origin": "http://localhost:8765"},
        )
        assert r.status_code == 409

    def test_cancel_rejects_path_traversal(self, storage, client):
        r = client.post(
            "/recordings/..%2F..%2Fetc/cancel",
            headers={"Origin": "http://localhost:8765"},
        )
        assert r.status_code in (400, 404)

    def test_form_shows_current_strength_when_already_set(self, storage, client):
        _write_game(storage, self.GAME, "pipeline_complete")
        (storage / self.GAME / "reprocess_request.json").write_text(
            json.dumps({"stabilization_strength": "extreme", "skip_detect": True})
        )
        body = client.get("/").text
        # The select preselects 'extreme', and the row labels its current state.
        assert 'value="extreme" selected' in body
        assert "current: extreme" in body

    @pytest.mark.parametrize("status", ["pipeline_failed", "pipeline_cancelled"])
    def test_post_requeues_failed_and_cancelled_runs(self, storage, client, status):
        """Reprocess on a failed or cancelled run must put it back in the
        queue; otherwise the button does nothing for exactly the runs that
        most need it."""
        _write_game(storage, self.GAME, status, error="step blew up")
        r = client.post(
            f"/recordings/{self.GAME}/reprocess",
            data={"stabilization_strength": "heavy"},
            headers=_SAME_ORIGIN,
            follow_redirects=False,
        )
        assert r.status_code == 303
        state = json.loads(
            (storage / self.GAME / "state.json").read_text(encoding="utf-8")
        )
        assert state["status"] == "pipeline_queued_reprocess"
        assert "error_message" not in state


# ---------------------------------------------------------------------------
# Restart from a step
# ---------------------------------------------------------------------------


def _write_manifest(storage, name: str, steps: list[dict]) -> None:
    (storage / name / "pipeline_state.json").write_text(
        json.dumps(
            {
                "version": 1,
                "input_path": "",
                "output_path": "",
                "artifacts": {},
                "steps": steps,
            }
        ),
        encoding="utf-8",
    )


class TestRestartEndpoint:
    GAME = "2026.05.20-14.30.00"

    def _post(self, client, data, name=None):
        return client.post(
            f"/recordings/{name or self.GAME}/restart",
            data=data,
            headers=_SAME_ORIGIN,
            follow_redirects=False,
        )

    def _state(self, storage):
        return json.loads((storage / self.GAME / "state.json").read_text("utf-8"))

    def test_restart_from_pipeline_step_requeues(self, storage, client):
        _write_game(storage, self.GAME, "pipeline_failed")
        _write_manifest(
            storage,
            self.GAME,
            [
                {"step_id": "field_detect", "type": "x", "status": "complete"},
                {"step_id": "ball_detect", "type": "x", "status": "failed"},
            ],
        )
        r = self._post(client, {"from_step": "ball_detect"})
        assert r.status_code == 303
        assert r.headers["location"].startswith("/?flash=")
        assert self._state(storage)["status"] == "pipeline_queued_reprocess"
        manifest = json.loads(
            (storage / self.GAME / "pipeline_state.json").read_text("utf-8")
        )
        assert [s["status"] for s in manifest["steps"]] == ["complete", "pending"]
        rr = json.loads(
            (storage / self.GAME / "reprocess_request.json").read_text("utf-8")
        )
        assert rr["requested_by"] == "dashboard:restart:ball_detect"
        assert "config_preset" not in rr
        # The flash names what happened.
        page = client.get(r.headers["location"]).text
        assert f"Restarting {self.GAME} from ball_detect." in page

    def test_restart_with_preset_records_it(self, storage, client):
        _write_game(storage, self.GAME, "pipeline_complete")
        r = self._post(client, {"from_step": "render", "config_preset": "autocam"})
        assert r.status_code == 303
        rr = json.loads(
            (storage / self.GAME / "reprocess_request.json").read_text("utf-8")
        )
        assert rr["config_preset"] == "autocam"

    def test_restart_from_combine(self, storage, client):
        _write_game(storage, self.GAME, "combine_failed")
        (storage / self.GAME / "combined.mp4").write_bytes(b"x")
        r = self._post(client, {"from_step": "combine"})
        assert r.status_code == 303
        assert self._state(storage)["status"] == "downloaded"
        assert not (storage / self.GAME / "combined.mp4").exists()

    def test_restart_from_upload(self, storage, client):
        _write_game(storage, self.GAME, "complete")
        assert self._post(client, {"from_step": "upload"}).status_code == 303
        assert self._state(storage)["status"] == "pipeline_complete"

    def test_trim_without_match_info_flashes_and_changes_nothing(self, storage, client):
        _write_game(storage, self.GAME, "trim_failed")
        r = self._post(client, {"from_step": "trim"})
        assert r.status_code == 303
        assert self._state(storage)["status"] == "trim_failed"
        page = client.get(r.headers["location"]).text
        assert "was not restarted" in page

    def test_unknown_step_is_400(self, storage, client):
        _write_game(storage, self.GAME, "pipeline_complete")
        r = self._post(client, {"from_step": "no_such_step"})
        assert r.status_code == 400
        assert "unknown step" in r.json()["detail"]
        assert self._state(storage)["status"] == "pipeline_complete"
        assert not (storage / self.GAME / "reprocess_request.json").exists()

    def test_missing_step_is_400(self, storage, client):
        _write_game(storage, self.GAME, "pipeline_complete")
        assert self._post(client, {}).status_code == 400

    def test_unknown_preset_is_400(self, storage, client):
        _write_game(storage, self.GAME, "pipeline_complete")
        r = self._post(client, {"from_step": "render", "config_preset": "bogus"})
        assert r.status_code == 400
        assert "unknown provider preset" in r.json()["detail"]
        assert not (storage / self.GAME / "reprocess_request.json").exists()

    def test_preset_with_lifecycle_step_is_400(self, storage, client):
        _write_game(storage, self.GAME, "combine_failed")
        r = self._post(client, {"from_step": "combine", "config_preset": "autocam"})
        assert r.status_code == 400
        assert self._state(storage)["status"] == "combine_failed"

    def test_refused_while_pipeline_running(self, storage, client):
        _write_game(storage, self.GAME, "running")
        _write_manifest(
            storage,
            self.GAME,
            [{"step_id": "render", "type": "render", "status": "running"}],
        )
        r = self._post(client, {"from_step": "render"})
        assert r.status_code == 409
        assert not (storage / self.GAME / "reprocess_request.json").exists()

    def test_bad_name_is_rejected(self, storage, client):
        r = self._post(client, {"from_step": "render"}, name="..%2F..%2Fetc")
        assert r.status_code in (400, 404)
        r = self._post(client, {"from_step": "render"}, name="not-a-game")
        assert r.status_code == 400

    def test_unknown_recording_is_404(self, client):
        r = self._post(client, {"from_step": "render"}, name="2099.01.01-00.00.00")
        assert r.status_code == 404

    def test_pipeline_step_on_unfinished_recording_warns(self, storage, client):
        """A pipeline step chosen while the recording has not reached
        processing yet is recorded, and the flash says it runs later."""
        _write_game(storage, self.GAME, "downloading")
        r = self._post(client, {"from_step": "render"})
        assert r.status_code == 303
        assert self._state(storage)["status"] == "downloading"
        page = client.get(r.headers["location"]).text
        assert "once the recording reaches processing" in page


class TestDashboardPipelineSteps:
    GAME = "2026.05.20-14.30.00"

    def test_failed_recording_shows_steps_and_retry(self, storage, client):
        _write_game(storage, self.GAME, "pipeline_failed")
        _write_manifest(
            storage,
            self.GAME,
            [
                {"step_id": "field_detect", "type": "x", "status": "complete"},
                {
                    "step_id": "ball_detect",
                    "type": "x",
                    "status": "failed",
                    "error": "<script>alert(1)</script>",
                },
                {"step_id": "render", "type": "x", "status": "pending"},
            ],
        )
        body = client.get("/").text
        assert '<span class="badge badge--on">field_detect: complete</span>' in body
        assert '<span class="badge badge--bad">ball_detect: failed</span>' in body
        assert '<span class="badge">render: pending</span>' in body
        # The step error is shown, escaped.
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in body
        assert "<script>alert(1)</script>" not in body
        # Retry restarts from the first failed step.
        assert "Retry from failed step" in body
        assert 'name="from_step" value="ball_detect"' in body
        assert f'action="/recordings/{self.GAME}/restart"' in body

    def test_restart_form_lists_steps_and_presets(self, storage, client):
        from video_grouper.pipeline.presets import list_presets

        _write_game(storage, self.GAME, "pipeline_complete")
        _write_manifest(
            storage,
            self.GAME,
            [{"step_id": "autocam", "type": "autocam", "status": "complete"}],
        )
        body = client.get("/").text
        assert 'name="from_step"' in body
        for step in ("download", "combine", "trim", "autocam", "upload"):
            assert f'<option value="{step}">' in body
        assert "does not fetch from the camera again yet" in body
        assert '<option value="" selected>Keep current settings</option>' in body
        for preset in list_presets():
            assert f'<option value="{preset}">' in body
        # A finished recording has nothing to retry.
        assert "Retry from failed step" not in body

    def test_no_manifest_offers_preset_steps(self, storage, client):
        _write_game(storage, self.GAME, "trimmed")
        body = client.get("/").text
        assert '<option value="ball_detect">' in body
        assert "badge--" not in body.split('id="games"')[1]

    @pytest.mark.parametrize(
        ("status", "step"), [("combine_failed", "combine"), ("trim_failed", "trim")]
    )
    def test_failed_lifecycle_stage_retries_that_stage(
        self, storage, client, status, step
    ):
        _write_game(storage, self.GAME, status)
        body = client.get("/").text
        assert f'type="hidden" name="from_step" value="{step}"' in body

    def test_running_recording_has_no_restart_controls(self, storage, client):
        _write_game(storage, self.GAME, "running")
        _write_manifest(
            storage,
            self.GAME,
            [{"step_id": "render", "type": "render", "status": "running"}],
        )
        body = client.get("/").text
        assert '<span class="badge">render: running</span>' in body
        assert f"/recordings/{self.GAME}/restart" not in body


# ---------------------------------------------------------------------------
# Dashboard redirect to /setup/welcome when onboarding isn't done
# (Phase 2 done-criterion: a fresh shared_data with no config.ini boots
# the service; the dashboard sends the user to the wizard.)
# ---------------------------------------------------------------------------


def test_dashboard_redirects_to_setup_when_config_missing(tmp_path):
    """When config_path is wired but the file doesn't exist, '/' bounces
    to /setup/welcome instead of rendering the dashboard."""
    config_path = tmp_path / "config.ini"  # deliberately not created
    app = create_app(_ttt_config(), str(tmp_path), config_path=config_path)
    with TestClient(app, base_url="http://localhost:8765") as c:
        resp = c.get("/", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/setup/welcome"


def test_dashboard_redirects_to_setup_when_onboarding_incomplete(tmp_path):
    """A config that exists but with onboarding_completed=False also
    bounces — covers the 'wizard partway through' case."""
    from video_grouper.utils.config import create_default_config

    config_path = tmp_path / "config.ini"
    create_default_config(
        config_path, str(tmp_path)
    )  # writes onboarding_completed=False
    app = create_app(_ttt_config(), str(tmp_path), config_path=config_path)
    with TestClient(app, base_url="http://localhost:8765") as c:
        resp = c.get("/", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/setup/welcome"


def test_dashboard_renders_when_onboarding_completed(tmp_path):
    """Once the user finishes the wizard, the dashboard is the default
    landing page again."""
    from video_grouper.utils.config import (
        create_default_config,
        load_config,
        save_config,
    )

    config_path = tmp_path / "config.ini"
    create_default_config(config_path, str(tmp_path))
    cfg = load_config(config_path)
    cfg.setup.onboarding_completed = True
    save_config(cfg, config_path)

    app = create_app(_ttt_config(), str(tmp_path), config_path=config_path)
    with TestClient(app, base_url="http://localhost:8765") as c:
        resp = c.get("/")
    assert resp.status_code == 200
    assert "Soccer-Cam" in resp.text


# ---------------------------------------------------------------------------
# OAuth flow
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Local-web-app hardening: DNS rebinding + Origin/Referer
# ---------------------------------------------------------------------------


def test_host_header_rejected_for_unknown_host(client):
    """DNS rebinding defense: an attacker-resolved name that points at
    127.0.0.1 should not be able to drive our endpoints."""
    resp = client.get("/", headers={"host": "evil.com"})
    assert resp.status_code == 403


def test_host_header_accepted_for_loopback_variants(storage):
    app = create_app(_ttt_config(), str(storage))
    for host in ("localhost", "127.0.0.1"):
        with TestClient(app, base_url=f"http://{host}") as c:
            resp = c.get("/")
            assert resp.status_code == 200, host


def test_post_logout_rejects_cross_origin(client, storage):
    """Cross-origin POST from a malicious page is blocked."""
    # Set up a token so the test isn't testing the no-op path.
    _write_tokens(
        storage,
        jwt=_make_jwt(exp=int(time.time()) + 60),
        expires_at=float(time.time() + 60),
    )
    resp = client.post(
        "/logout",
        headers={"origin": "https://evil.com"},
        follow_redirects=False,
    )
    assert resp.status_code == 403
    # Token should NOT have been deleted.
    assert saved_session_path(storage, resolve_api_base_url()).exists()


def test_post_logout_accepts_same_origin(client, storage):
    _write_tokens(
        storage,
        jwt=_make_jwt(exp=int(time.time()) + 60),
        expires_at=float(time.time() + 60),
    )
    resp = client.post(
        "/logout",
        headers={"origin": "http://localhost:8765"},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert not saved_session_path(storage, resolve_api_base_url()).exists()


def test_a_local_change_asks_for_a_check_in_now(storage):
    """A state-changing request that went through (here a sign-out) asks the
    device link to check in at once; a page view or a refused request doesn't."""
    asked = []
    app = create_app(
        _ttt_config(), str(storage), on_local_action=lambda: asked.append(1)
    )
    with TestClient(app, base_url="http://localhost:8765") as c:
        assert c.get("/").status_code == 200
        assert asked == []
        refused = c.post(
            "/logout", headers={"origin": "https://evil.com"}, follow_redirects=False
        )
        assert refused.status_code == 403
        assert asked == []
        done = c.post("/logout", headers=_SAME_ORIGIN, follow_redirects=False)
        assert done.status_code == 303
        assert asked == [1]


@pytest.mark.parametrize(
    "headers",
    [
        {"origin": "http://localhost:3000"},
        {"referer": "http://localhost:3000/page"},
        {"origin": "http://127.0.0.1:3000"},
        # No port = port 80, which is not the dashboard's 8765.
        {"origin": "http://localhost"},
    ],
    ids=["origin-other-port", "referer-other-port", "loopback-alias", "no-port"],
)
def test_post_rejects_same_host_on_another_port(client, storage, headers):
    """Another program's page on this machine (same loopback host, a
    different port) is a different origin and must not drive the dashboard."""
    _write_tokens(
        storage,
        jwt=_make_jwt(exp=int(time.time()) + 60),
        expires_at=float(time.time() + 60),
    )
    resp = client.post("/logout", headers=headers, follow_redirects=False)
    assert resp.status_code == 403
    assert "does not match this server" in resp.text
    assert saved_session_path(storage, resolve_api_base_url()).exists()


def test_post_accepts_same_origin_on_a_configured_port(storage):
    """The port comes from the request's Host, not a hardcoded 8765."""
    _write_tokens(
        storage,
        jwt=_make_jwt(exp=int(time.time()) + 60),
        expires_at=float(time.time() + 60),
    )
    app = create_app(_ttt_config(), str(storage))
    with TestClient(app, base_url="http://127.0.0.1:9123") as c:
        refused = c.post(
            "/logout",
            headers={"origin": "http://127.0.0.1:8765"},
            follow_redirects=False,
        )
        assert refused.status_code == 403
        accepted = c.post(
            "/logout",
            headers={"origin": "http://127.0.0.1:9123"},
            follow_redirects=False,
        )
    assert accepted.status_code == 303
    assert not saved_session_path(storage, resolve_api_base_url()).exists()


# ---------------------------------------------------------------------------
# Phase 0b: auth-needed banner + flag helpers
# ---------------------------------------------------------------------------


def test_dashboard_no_banner_when_no_flag(client):
    body = client.get("/").text
    assert 'class="banner"' not in body


def test_dashboard_renders_banner_when_youtube_flag_present(storage, client):
    from video_grouper.web.auth_status import write_auth_needed

    write_auth_needed(
        storage, "youtube", "invalid_grant: Token has been expired or revoked."
    )
    body = client.get("/").text
    assert 'class="banner"' in body
    assert "youtube" in body
    assert "invalid_grant" in body


def test_dashboard_banner_clears_when_flag_removed(storage, client):
    from video_grouper.web.auth_status import (
        clear_auth_needed,
        write_auth_needed,
    )

    write_auth_needed(storage, "youtube", "boom")
    assert 'class="banner"' in client.get("/").text
    clear_auth_needed(storage, "youtube")
    assert 'class="banner"' not in client.get("/").text


def test_dashboard_banner_while_ball_detection_runs_on_the_cpu(storage, client):
    from video_grouper.inference import execution_report

    execution_report.record(
        storage,
        {
            "providers": ["CPUExecutionProvider"],
            "requested_gpu": ["CUDAExecutionProvider"],
            "gpu_fallback": True,
            "warning": "Ball detection asked for CUDAExecutionProvider <b>",
            "seconds_per_detected_frame": 8.7,
        },
        "flash__2026.05.31_vs_Spencerport_away",
    )
    body = client.get("/").text
    assert "The last ball detection ran on the CPU" in body
    assert "8.7 s per detected frame" in body
    assert "flash__2026.05.31_vs_Spencerport_away" in body
    assert "CUDAExecutionProvider &lt;b&gt;" in body  # escaped

    # A later run on the GPU replaces the record and clears the banner.
    execution_report.record(
        storage,
        {"providers": ["CUDAExecutionProvider"], "gpu_fallback": False},
        "next",
    )
    assert "ran on the CPU" not in client.get("/").text


def test_is_hard_youtube_auth_failure_classifier():
    from video_grouper.web.auth_status import is_hard_youtube_auth_failure

    # Hard cases — refresh token broken, can't recover headlessly.
    assert is_hard_youtube_auth_failure(
        Exception("invalid_grant: Token has been expired or revoked.")
    )
    assert is_hard_youtube_auth_failure(Exception("unauthorized_client"))
    assert is_hard_youtube_auth_failure(Exception("No refresh token; reauth"))

    # Transient — should NOT be flagged as hard.
    assert not is_hard_youtube_auth_failure(Exception("Connection reset by peer"))
    assert not is_hard_youtube_auth_failure(Exception("HTTP 503 Service Unavailable"))
    assert not is_hard_youtube_auth_failure(Exception("rateLimitExceeded"))


def test_list_auth_needed_collects_multiple_flags(storage):
    from video_grouper.web.auth_status import (
        list_auth_needed,
        write_auth_needed,
    )

    write_auth_needed(storage, "youtube", "y err")
    write_auth_needed(storage, "ttt", "t err")

    flags = list_auth_needed(storage)
    providers = {f["provider"] for f in flags}
    assert providers == {"youtube", "ttt"}


def test_logout_redirects_to_dashboard_and_is_idempotent(storage, client):
    exp = int(time.time()) + 60
    _write_tokens(storage, jwt=_make_jwt(exp=exp), expires_at=float(exp))
    token_file = saved_session_path(storage, resolve_api_base_url())

    resp = client.post("/logout", headers=_SAME_ORIGIN, follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/"
    assert not token_file.exists()

    # Second call: still redirects, no error.
    resp2 = client.post("/logout", headers=_SAME_ORIGIN, follow_redirects=False)
    assert resp2.status_code == 303


# ---------------------------------------------------------------------------
# URL resolution (single field + split internal/external)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Audit 2.2: auto-claim camera-manager on sign-in
# ---------------------------------------------------------------------------


def test_auto_claim_skipped_when_not_authenticated(storage):
    """Helper is a no-op if the client somehow has no valid token yet."""
    from video_grouper.web.auth_server import auto_claim_camera_manager

    fake = type(
        "FakeClient",
        (),
        {
            "has_session": lambda self: False,
            "get_team_assignments": lambda self: pytest.fail(
                "get_team_assignments must not be called when not authenticated"
            ),
            "register_as_camera_manager": lambda self: pytest.fail(
                "register_as_camera_manager must not be called when not authenticated"
            ),
        },
    )()
    auto_claim_camera_manager(fake)


def test_auto_claim_calls_register_when_assignments_empty(storage):
    from video_grouper.web.auth_server import auto_claim_camera_manager

    calls: dict[str, int] = {"get": 0, "register": 0}

    class Fake:
        def has_session(self):
            return True

        def get_team_assignments(self):
            calls["get"] += 1
            return []

        def register_as_camera_manager(self):
            calls["register"] += 1
            return [{"id": "cm-1", "team_id": "team-1"}]

    auto_claim_camera_manager(Fake())
    assert calls["register"] == 1


def test_auto_claim_registers_even_with_assignments(storage):
    """Review (2026-12-04): an account already managing team A and since approved
    for team B gets B's row too -- the claim is idempotent, so it always runs."""
    from video_grouper.web.auth_server import auto_claim_camera_manager

    calls = {"register": 0}

    class Fake:
        def has_session(self):
            return True

        def get_team_assignments(self):
            return [{"camera_manager_id": "cm-1", "team_id": "team-1"}]

        def register_as_camera_manager(self):
            calls["register"] += 1
            return []

    auto_claim_camera_manager(Fake())
    assert calls["register"] == 1


def test_auto_claim_swallows_register_failure(storage):
    from video_grouper.web.auth_server import auto_claim_camera_manager

    class Fake:
        def has_session(self):
            return True

        def get_team_assignments(self):
            return []

        def register_as_camera_manager(self):
            raise TTTApiError("server down", status_code=500)

    # Must not raise.
    auto_claim_camera_manager(Fake())


def test_auto_claim_swallows_arbitrary_exceptions(storage):
    """Defense-in-depth: even a bug in the API client (e.g. AttributeError)
    must not break sign-in."""
    from video_grouper.web.auth_server import auto_claim_camera_manager

    class Fake:
        def has_session(self):
            return True

        def get_team_assignments(self):
            raise RuntimeError("unexpected client bug")

        def register_as_camera_manager(self):
            raise AssertionError("should not be called")

    auto_claim_camera_manager(Fake())


# ---------------------------------------------------------------------------
# CSRF guard vs. the tray's own POST (regression: 2026-08-03)
# ---------------------------------------------------------------------------


class _StubUpdateProcessor:
    """Minimal stand-in for UpdateCheckProcessor's HTTP surface."""

    storage_path = "."
    _pending_version = "9.9.9"

    def build_status(self):
        from video_grouper.task_processors.update_check_processor import UpdateStatus

        return UpdateStatus(current_version="0.0.1", auto_update=True)

    async def apply_pending(self):
        return True, "spawned"


def test_update_apply_403s_without_origin_but_accepts_the_trays_own(storage):
    """The tray drives Install Update with ``urllib.request``, which
    sends neither Origin nor Referer -- so the rebinding/CSRF guard
    answered every click with 403 and the manual upgrade path was
    dead. The guard must stay on for headerless callers while the
    tray's same-origin POST gets through.

    These tests previously mounted ``build_router`` on a bare FastAPI
    app, which is why the middleware never ran and the bug shipped.
    """
    app = create_app(
        _ttt_config(), str(storage), update_processor=_StubUpdateProcessor()
    )
    with TestClient(app, base_url="http://localhost:8765") as c:
        headerless = c.post("/api/update/apply")
        assert headerless.status_code == 403
        assert "Missing Origin/Referer" in headerless.text

        # Exactly what video_grouper.tray.main.apply_pending_update sends.
        with_origin = c.post("/api/update/apply", headers=_SAME_ORIGIN)
        assert with_origin.status_code == 202
        assert with_origin.json()["status"] == "spawned"


# ---------------------------------------------------------------------------
# TTT sign-in: TTT's device-auth flow (soccer-cam knows only TTT's API URL)
# ---------------------------------------------------------------------------


def _start_login(client, path="/login", **headers):
    resp = client.get(path, follow_redirects=False, headers=headers or None)
    assert resp.status_code == 302
    target = urlparse(resp.headers["location"])
    return target, parse_qs(target.query)


def test_dashboard_unauthenticated_offers_one_ttt_sign_in(client):
    body = client.get("/").text
    assert 'href="/login"' in body
    assert "Sign in to Team Tech Tools" in body
    for gone in ("/login/password", "/login/magic", "supabase"):
        assert gone not in body


def test_login_sends_browser_to_ttt_device_auth_with_pkce(storage):
    app = create_app(_ttt_config(api_base_url="https://ttt.example"), str(storage))
    with TestClient(app, base_url="http://localhost:8765") as c:
        target, q = _start_login(c)
    assert f"{target.scheme}://{target.netloc}{target.path}" == (
        "https://ttt.example/api/device-auth/start"
    )
    assert q["redirect_uri"] == ["http://localhost:8765/ttt/callback"]
    assert len(q["code_challenge"][0]) == 43  # S256, unpadded
    assert q["state"][0] in auth_server._ttt_sign_in_states


def test_login_respects_x_forwarded_proto(storage):
    app = create_app(_ttt_config(api_base_url="https://ttt.example"), str(storage))
    with TestClient(app, base_url="http://localhost:8765") as c:
        _, q = _start_login(c, **{"x-forwarded-proto": "https"})
    assert q["redirect_uri"] == ["https://localhost:8765/ttt/callback"]


@pytest.mark.parametrize("built_url", [" https://built.example/ ", ""])
def test_api_url_resolution(monkeypatch, built_url):
    from video_grouper.api_integrations import ttt_api

    assert ttt_api.resolve_api_base_url("https://dev.example/") == "https://dev.example"
    monkeypatch.setitem(
        __import__("sys").modules,
        "video_grouper.utils._ttt_config",
        type("M", (), {"TTT_API_BASE_URL": built_url}),
    )
    assert ttt_api.resolve_api_base_url("") == (
        built_url.strip().rstrip("/") or ttt_api._DEFAULT_API_BASE_URL
    )
    assert ttt_api.resolve_api_base_url("https://dev.example/") == "https://dev.example"


def _redeem(client, storage, *, auto_claim=None, token_status=200, login_path="/login"):
    """Run /login then /ttt/callback with TTT's token endpoint stubbed."""
    _, q = _start_login(client, path=login_path)
    state = q["state"][0]
    exp = int(time.time()) + 3600
    tokens = {
        "access_token": _make_jwt(sub="user-dev", exp=exp, email="m@example.com"),
        "refresh_token": "device-refresh",
        "expires_in": 3600,
    }
    seen = {}

    def fake_post(self, url, json=None, **kw):
        seen["url"], seen["json"] = url, json
        body = tokens if token_status == 200 else {"detail": "invalid_grant"}
        return type(
            "R", (), {"status_code": token_status, "json": lambda s: body, "text": ""}
        )()

    with (
        patch("httpx.Client.post", fake_post),
        patch.object(
            auth_server, "auto_claim_camera_manager", side_effect=auto_claim
        ) as claim,
    ):
        resp = client.get(
            f"/ttt/callback?code=one-time&state={state}", follow_redirects=False
        )
    return resp, seen, claim


def test_callback_redeems_code_and_stores_refreshable_session(storage, client):
    resp, seen, claim = _redeem(client, storage)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/"
    assert resp.headers["cache-control"] == "no-store"
    assert resp.headers["referrer-policy"] == "no-referrer"
    assert seen["url"].endswith("/api/device-auth/token")
    assert seen["json"]["code"] == "one-time"
    assert seen["json"]["redirect_uri"] == "http://localhost:8765/ttt/callback"
    assert len(seen["json"]["code_verifier"]) >= 43
    stored = json.loads(saved_session_path(storage, resolve_api_base_url()).read_text())
    # The old OAuth path dropped this, so sessions died after an hour.
    assert stored["refresh_token"] == "device-refresh"
    claim.assert_called_once()


def test_callback_state_is_single_use(storage, client):
    _, q = _start_login(client)
    state = q["state"][0]
    auth_server._ttt_sign_in_states.pop(state)
    resp = client.get(f"/ttt/callback?code=x&state={state}")
    assert resp.status_code == 400


def test_callback_rejects_forged_state(client):
    resp = client.get("/ttt/callback?code=x&state=forged")
    assert resp.status_code == 400


def test_callback_cancelled_by_user(client):
    _, q = _start_login(client)
    resp = client.get(f"/ttt/callback?error=access_denied&state={q['state'][0]}")
    assert resp.status_code == 400
    assert "cancelled" in resp.text


def test_callback_surfaces_rejected_code(storage, client):
    resp, _, claim = _redeem(client, storage, token_status=403)
    assert resp.status_code == 400
    assert not saved_session_path(storage, resolve_api_base_url()).exists()
    claim.assert_not_called()


def test_login_from_wizard_returns_there(storage, client):
    resp, _, _ = _redeem(client, storage, login_path="/login?return_to=/setup/ttt")
    assert resp.status_code == 303
    assert resp.headers["location"] == "/setup/ttt"


def test_callback_does_not_redirect_to_an_external_address(storage, client):
    resp, _, _ = _redeem(
        client, storage, login_path="/login?return_to=https://outside.example"
    )
    assert resp.status_code == 303
    assert resp.headers["location"] == "/"


def test_dashboard_stays_signed_in_on_refresh_token(storage, client):
    """An hour-old access token with a refresh token is still signed in
    (review finding: it used to read 'Session expired')."""
    past = int(time.time()) - 3600
    _write_tokens(
        storage,
        jwt=_make_jwt(sub="user-xyz", exp=past, email="m@example.com"),
        refresh="device-refresh",
        expires_at=float(past),
    )
    body = client.get("/").text
    assert "Signed in as" in body and "Session expired" not in body


def test_dashboard_offers_sign_in_after_the_endpoint_changes(storage):
    expires = int(time.time()) + 3600
    _write_tokens(
        storage,
        jwt=_make_jwt(exp=expires, email="previous@example.com"),
        expires_at=expires,
        endpoint="https://previous.example",
    )
    app = create_app(_ttt_config(api_base_url="https://next.example"), str(storage))
    with TestClient(app, base_url="http://localhost:8765") as c:
        body = c.get("/").text
    assert "Sign in to Team Tech Tools" in body
    assert "previous@example.com" not in body


def test_login_from_a_lan_address_explains_instead_of_failing(storage):
    app = create_app(_ttt_config(auth_server_bind="192.168.1.20"), str(storage))
    with TestClient(app, base_url="http://192.168.1.20:8765") as c:
        resp = c.get("/login", follow_redirects=False)
    assert resp.status_code == 400
    assert "localhost:8765" in resp.text


# Downloads that keep failing: list + Skip
# ---------------------------------------------------------------------------


class TestSkipFailingDownloads:
    """The dashboard lists downloads that keep failing and lets a person give
    up on one, in two steps: Skip shows what would be lost, Confirm skip does
    it (through ``skip_download``, the same function TTT will call)."""

    GAME = "2026.07.01-10.00.00"
    FILE = "RecM09_20260701_100000_103000.mp4"

    def _write_failing(self, storage, status="download_failed", attempts=5):
        game_dir = storage / self.GAME
        game_dir.mkdir(parents=True, exist_ok=True)
        path = str(game_dir / self.FILE)
        (game_dir / "state.json").write_text(
            json.dumps(
                {
                    "status": "pending",
                    "files": {
                        path: {
                            "file_path": path,
                            "start_time": "2026-07-01T10:00:00",
                            "end_time": "2026-07-01T10:30:00",
                            "status": status,
                            "skip": False,
                            "metadata": {"camera_name": "Field cam"},
                            "failed_attempts": attempts,
                            "error_message": "HTTP 500 reading block 4411",
                            "last_failed_at": "2026-07-02T08:00:00",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

    def _file_state(self, storage):
        state = json.loads((storage / self.GAME / "state.json").read_text("utf-8"))
        return next(iter(state["files"].values()))

    def test_dashboard_lists_stuck_downloads_with_a_skip_button(self, storage, client):
        self._write_failing(storage)

        body = client.get("/").text

        assert "Downloads that keep failing" in body
        assert self.FILE in body
        assert self.GAME in body
        assert "Field cam" in body
        assert "5 rounds" in body
        assert "HTTP 500 reading block 4411" in body
        assert 'action="/downloads/skip"' in body

    def test_dashboard_empty_state_says_nothing_is_stuck(self, client):
        body = client.get("/").text
        assert "Nothing is stuck." in body
        assert 'action="/downloads/skip"' not in body

    def test_skip_without_confirm_asks_and_changes_nothing(self, storage, client):
        self._write_failing(storage)

        r = client.post(
            "/downloads/skip",
            data={"group": self.GAME, "file": self.FILE},
            headers=_SAME_ORIGIN,
        )

        assert r.status_code == 200
        assert "Skip this download?" in r.text
        assert "Confirm skip" in r.text
        assert 'name="confirm" value="1"' in r.text
        assert self._file_state(storage)["status"] == "download_failed"

    def test_confirmed_skip_settles_the_file_and_reports_back(self, storage, client):
        self._write_failing(storage)

        r = client.post(
            "/downloads/skip",
            data={
                "group": self.GAME,
                "file": self.FILE,
                "confirm": "1",
                "reason": "corrupt on the SD card",
            },
            headers=_SAME_ORIGIN,
            follow_redirects=False,
        )

        assert r.status_code == 303
        assert r.headers["location"].startswith("/?flash=")
        entry = self._file_state(storage)
        assert entry["status"] == "skipped"
        assert entry["skip"] is True
        assert entry["skipped_by"] == "dashboard"
        assert entry["skip_reason"] == "corrupt on the SD card"

        page = client.get(r.headers["location"]).text
        assert f"Skipped {self.FILE}" in page
        assert "Nothing is stuck." in page

    @pytest.mark.parametrize(
        "headers",
        [{}, {"origin": "http://evil.example"}],
        ids=["no-origin", "cross-origin"],
    )
    def test_skip_requires_same_origin(self, storage, client, headers):
        self._write_failing(storage)

        r = client.post(
            "/downloads/skip",
            data={"group": self.GAME, "file": self.FILE, "confirm": "1"},
            headers=headers,
            follow_redirects=False,
        )

        assert r.status_code == 403
        assert self._file_state(storage)["status"] == "download_failed"

    def test_refused_skip_reports_why(self, storage, client):
        """The core function's refusal reaches the person, and nothing changes."""
        self._write_failing(storage, status="downloaded", attempts=0)

        r = client.post(
            "/downloads/skip",
            data={"group": self.GAME, "file": self.FILE, "confirm": "1"},
            headers=_SAME_ORIGIN,
        )

        assert r.status_code == 200
        assert "Not skipped." in r.text
        assert "already downloaded" in r.text
        assert self._file_state(storage)["status"] == "downloaded"

    def test_skip_of_a_file_no_longer_failing_explains_itself(self, storage, client):
        r = client.post(
            "/downloads/skip",
            data={"group": self.GAME, "file": self.FILE},
            headers=_SAME_ORIGIN,
        )

        assert r.status_code == 200
        assert "not a failing download any more" in r.text

    def test_flash_token_cannot_carry_arbitrary_text(self, client):
        body = client.get("/?flash=Your+camera+is+hacked").text
        assert "hacked" not in body


class _CheckableUpdateProcessor(_StubUpdateProcessor):
    def __init__(self, auto_update, downloaded=True, can_install=True):
        self.auto_update = auto_update
        self.downloaded = downloaded
        self.can_install = can_install
        self.requests = 0

    def build_status(self):
        from video_grouper.task_processors.update_check_processor import UpdateStatus

        return UpdateStatus(
            current_version="0.0.1",
            auto_update=self.auto_update,
            source_url="https://example.invalid",
            source="default",
            next_check_at=0.0,
            pending_version="9.9.9",
            pending_download_path="C:/tmp/update" if self.downloaded else None,
            can_install=self.can_install,
        )

    def request_immediate_check(self):
        self.requests += 1


@pytest.mark.parametrize(
    ("auto_update", "wording"),
    [(False, "checked only when you press the button"), (True, "every hour")],
)
def test_dashboard_updates_panel_offers_a_check_now_button(
    storage, auto_update, wording
):
    proc = _CheckableUpdateProcessor(auto_update)
    app = create_app(_ttt_config(), str(storage), update_processor=proc)
    with TestClient(app, base_url="http://localhost:8765") as c:
        page = c.get("/").text
    assert 'action="/updates/check"' in page
    assert "Check for updates now" in page
    assert wording in page
    assert "9.9.9" in page


@pytest.mark.parametrize(
    ("downloaded", "auto_update", "wording"),
    [
        (True, False, "is downloaded and ready"),
        (False, True, "downloads once no work is running."),
        (False, False, "press <em>Check for updates now</em> again"),
    ],
)
def test_updates_panel_says_ready_only_when_downloaded(
    storage, downloaded, auto_update, wording
):
    proc = _CheckableUpdateProcessor(auto_update, downloaded=downloaded)
    app = create_app(_ttt_config(), str(storage), update_processor=proc)
    with TestClient(app, base_url="http://localhost:8765") as c:
        page = c.get("/").text
    assert wording in page
    if not downloaded:
        assert "is downloaded and ready" not in page


def test_check_now_button_requests_one_check_and_says_so(storage):
    proc = _CheckableUpdateProcessor(auto_update=False)
    app = create_app(_ttt_config(), str(storage), update_processor=proc)
    with TestClient(app, base_url="http://localhost:8765") as c:
        assert c.post("/updates/check").status_code == 403  # CSRF guard stays on
        resp = c.post("/updates/check", headers=_SAME_ORIGIN, follow_redirects=False)
        assert resp.status_code == 303
        assert proc.requests == 1
        page = c.get(resp.headers["location"]).text
    assert "Checking for updates" in page


def test_no_update_processor_means_no_button(client):
    page = client.get("/").text
    assert "Update checks are not running" in page
    assert 'action="/updates/check"' not in page


def test_updates_panel_on_docker_says_to_update_the_image(storage):
    proc = _CheckableUpdateProcessor(True, downloaded=False, can_install=False)
    app = create_app(_ttt_config(), str(storage), update_processor=proc)
    with TestClient(app, base_url="http://localhost:8765") as c:
        page = c.get("/").text
    assert "9.9.9" in page
    assert "docker pull" in page
    assert "downloads once no work is running" not in page
    assert "is downloaded and ready" not in page


# ---------------------------------------------------------------------------
# Cameras card: every configured camera, turned off ones included, with a
# button to turn each on or off (Mark, 2026-12-06: "A user needs to be able to
# change this setting!").
# ---------------------------------------------------------------------------


def _camera_config(tmp_path, *, enabled: bool, name: str = "reolink"):
    from video_grouper.utils.config import (
        CameraConfig,
        create_default_config,
        load_config,
        save_config,
    )

    config_path = tmp_path / "config.ini"
    create_default_config(config_path, str(tmp_path))
    cfg = load_config(config_path)
    cfg.setup.onboarding_completed = True
    cfg.cameras = [
        CameraConfig(
            name=name,
            type="reolink",
            device_ip="192.168.86.22",
            username="admin",
            password="s3cret-pass",
            serial="00326417514496",
            enabled=enabled,
        )
    ]
    save_config(cfg, config_path)
    return config_path


def test_a_turned_off_camera_is_listed_with_a_turn_on_button(tmp_path):
    config_path = _camera_config(tmp_path, enabled=False)
    # The service doesn't run a camera that is off, so live status omits it.
    app = create_app(
        _ttt_config(),
        str(tmp_path),
        config_path=config_path,
        status_provider=lambda: {"queue_sizes": {}, "cameras": []},
    )
    with TestClient(app, base_url="http://localhost:8765") as c:
        body = c.get("/").text
    assert "No cameras configured yet" not in body
    assert "reolink" in body and "192.168.86.22" in body
    assert ">Off<" in body.replace('<span class="status-dot off"></span>', ">")
    assert 'action="/cameras/reolink/enable"' in body
    assert "Turn on" in body
    assert 'href="/setup/camera?add=1"' in body  # adding a new camera stays
    assert "s3cret-pass" not in body


def test_turning_a_camera_on_flips_only_enabled_and_keeps_its_sign_in(tmp_path):
    from video_grouper.utils.config import load_config

    config_path = _camera_config(tmp_path, enabled=False)
    before = load_config(config_path).cameras[0]
    app = create_app(_ttt_config(), str(tmp_path), config_path=config_path)
    with TestClient(app, base_url="http://localhost:8765") as c:
        resp = c.post(
            "/cameras/reolink/enable",
            headers={"Origin": "http://localhost:8765"},
            follow_redirects=False,
        )
        assert resp.status_code == 303
        assert resp.headers["location"].startswith("/?flash=")
        assert resp.headers["location"].endswith("#cameras")
        page = c.get(resp.headers["location"]).text
    after = load_config(config_path).cameras[0]
    assert after.enabled is True
    assert after.model_dump(exclude={"enabled"}) == before.model_dump(
        exclude={"enabled"}
    )
    assert "Camera reolink is on" in page


def test_turning_a_camera_off_and_on_again(tmp_path):
    from video_grouper.utils.config import load_config

    config_path = _camera_config(tmp_path, enabled=True)
    app = create_app(_ttt_config(), str(tmp_path), config_path=config_path)
    origin = {"Origin": "http://localhost:8765"}
    with TestClient(app, base_url="http://localhost:8765") as c:
        assert 'action="/cameras/reolink/disable"' in c.get("/").text
        page = c.post("/cameras/reolink/disable", headers=origin).text
        assert "A file being downloaded now is finished first" in page
        assert load_config(config_path).cameras[0].enabled is False
        c.post("/cameras/reolink/enable", headers=origin, follow_redirects=False)
        assert load_config(config_path).cameras[0].enabled is True


def test_camera_toggle_refuses_unknown_cameras_actions_and_cross_site_posts(tmp_path):
    from video_grouper.utils.config import load_config

    config_path = _camera_config(tmp_path, enabled=False)
    app = create_app(_ttt_config(), str(tmp_path), config_path=config_path)
    origin = {"Origin": "http://localhost:8765"}
    with TestClient(app, base_url="http://localhost:8765") as c:
        assert c.post("/cameras/nope/enable", headers=origin).status_code == 404
        assert c.post("/cameras/reolink/delete", headers=origin).status_code == 404
        evil = c.post(
            "/cameras/reolink/enable", headers={"Origin": "http://evil.example"}
        )
        assert evil.status_code == 403
    assert load_config(config_path).cameras[0].enabled is False


def test_camera_toggle_without_a_config_path_is_not_found(storage):
    app = create_app(_ttt_config(), str(storage))
    with TestClient(app, base_url="http://localhost:8765") as c:
        resp = c.post(
            "/cameras/reolink/enable", headers={"Origin": "http://localhost:8765"}
        )
    assert resp.status_code == 404


def test_a_camera_whose_name_has_a_hash_and_a_slash_can_be_turned_on(tmp_path):
    """The setup wizard takes any name: the button's address must still reach the
    camera ("#" would start a fragment, "/" a new path segment)."""
    import re

    from video_grouper.utils.config import load_config

    name = "Field #2/north?"
    config_path = _camera_config(tmp_path, enabled=False, name=name)
    app = create_app(_ttt_config(), str(tmp_path), config_path=config_path)
    with TestClient(app, base_url="http://localhost:8765") as c:
        body = c.get("/").text
        action = re.search(r'action="(/cameras/[^"]+/enable)"', body).group(1)
        assert "#" not in action and "?" not in action
        resp = c.post(
            action, headers={"Origin": "http://localhost:8765"}, follow_redirects=False
        )
        assert resp.status_code == 303, resp.text
    assert load_config(config_path).cameras[0].enabled is True
