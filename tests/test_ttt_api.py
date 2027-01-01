"""Tests for the TTT API client."""

import json
import os
import tempfile
import time
import unittest
from unittest.mock import Mock

import pytest

from video_grouper.api_integrations.ttt_api import (
    _DEFAULT_API_BASE_URL,
    TTTApiClient,
    TTTApiError,
    saved_session_path,
)

# The sync addresses a sign-in hands out (opaque to the client).
SYNC = {
    "check_in_url": "https://sync.example/check-in",
    "token_url": "https://sync.example/token?grant_type=refresh_token",
    "api_key": "public-key",
}


def _mock_response(status_code=200, json_data=None, text=""):
    """Create a mock httpx response."""
    resp = Mock()
    resp.status_code = status_code
    resp.json.return_value = json_data if json_data is not None else {}
    resp.text = text or json.dumps(json_data if json_data is not None else {})
    return resp


class TestTTTApiClient(unittest.TestCase):
    """Test the TTT API client."""

    def setUp(self):
        self.client = TTTApiClient(
            api_base_url="https://api.test.com",
            storage_path=tempfile.mkdtemp(),
        )
        # Pre-set tokens to skip login
        self.client._access_token = "test-jwt-token"
        self.client._expires_at = time.time() + 3600
        self.client._refresh_token_value = "test-refresh"
        self.client._sync = dict(SYNC)

    # ------------------------------------------------------------------
    # Auth
    # ------------------------------------------------------------------

    def test_not_authenticated_raises(self):
        self.client._access_token = None
        with self.assertRaises(TTTApiError, msg="Not authenticated"):
            self.client.get_team_assignments()

    def test_request_http_error(self):
        self.client._http.request = Mock(
            return_value=_mock_response(500, text="Internal Server Error")
        )
        with self.assertRaises(TTTApiError) as ctx:
            self.client.get_team_assignments()
        self.assertEqual(ctx.exception.status_code, 500)

    def test_request_204_returns_none(self):
        self.client._http.request = Mock(return_value=_mock_response(204))
        result = self.client._request("DELETE", "https://api.test.com/api/something")
        self.assertIsNone(result)

    # ------------------------------------------------------------------
    # Existing clip request methods
    # ------------------------------------------------------------------

    def test_get_team_assignments(self):
        data = [{"team_id": "t1", "team_name": "Eagles"}]
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.get_team_assignments()
        self.assertEqual(result, data)
        call_args = self.client._http.request.call_args
        self.assertEqual(
            call_args[0], ("GET", "https://api.test.com/api/device-link/me")
        )

    def test_register_as_camera_manager_returns_rows(self):
        data = [
            {
                "id": "cm-1",
                "team_id": "team-1",
                "user_id": "u-1",
                "email": "coach@example.com",
                "name": "Coach Smith",
                "created_at": "2026-05-26T00:00:00Z",
            },
            {
                "id": "cm-2",
                "team_id": "team-2",
                "user_id": "u-1",
                "email": "coach@example.com",
                "name": "Coach Smith",
                "created_at": "2026-05-26T00:00:00Z",
            },
        ]
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.register_as_camera_manager()
        self.assertEqual(result, data)
        call_args = self.client._http.request.call_args
        self.assertEqual(
            call_args[0],
            (
                "POST",
                "https://api.test.com/api/internal/device-link/register-camera-manager",
            ),
        )
        # Bearer auth header should be attached (standard POST pattern).
        headers = call_args[1]["headers"]
        self.assertEqual(headers["Authorization"], "Bearer test-jwt-token")

    def test_register_as_camera_manager_zero_teams_returns_empty(self):
        self.client._http.request = Mock(return_value=_mock_response(200, []))
        result = self.client.register_as_camera_manager()
        self.assertEqual(result, [])

    def test_register_as_camera_manager_raises_on_network_error(self):
        import httpx

        self.client._http.request = Mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        with self.assertRaises(httpx.ConnectError):
            self.client.register_as_camera_manager()

    def test_register_as_camera_manager_raises_on_5xx(self):
        self.client._http.request = Mock(
            return_value=_mock_response(503, text="Service Unavailable")
        )
        with self.assertRaises(TTTApiError) as ctx:
            self.client.register_as_camera_manager()
        self.assertEqual(ctx.exception.status_code, 503)

    def test_register_as_camera_manager_coerces_204_to_empty_list(self):
        """If the server ever returns 204 No Content, callers still get a list."""
        self.client._http.request = Mock(return_value=_mock_response(204))
        result = self.client.register_as_camera_manager()
        self.assertEqual(result, [])

    def test_register_as_camera_manager_refreshes_expired_token(self):
        """_ensure_auth() must refresh stale tokens before the POST fires."""
        # Force the access token to look expired.
        self.client._expires_at = time.time() - 60
        # Refresh succeeds.
        refresh_data = {
            "access_token": "new-jwt",
            "refresh_token": "new-refresh",
            "expires_in": 3600,
        }
        # Patch _store_auth_response so we don't have to forge a real JWT.
        original_store = self.client._store_auth_response

        def _store(data):
            self.client._access_token = data["access_token"]
            self.client._refresh_token_value = data["refresh_token"]
            self.client._expires_at = time.time() + 3600

        self.client._store_auth_response = _store
        try:
            self.client._http.post = Mock(
                return_value=_mock_response(200, refresh_data)
            )
            self.client._http.request = Mock(return_value=_mock_response(200, []))
            self.client.register_as_camera_manager()
            # Refresh was attempted before the register request.
            self.client._http.post.assert_called_once()
            # The register request used the refreshed bearer token.
            headers = self.client._http.request.call_args[1]["headers"]
            self.assertEqual(headers["Authorization"], "Bearer new-jwt")
        finally:
            self.client._store_auth_response = original_store

    def test_get_pending_clip_requests(self):
        data = [{"id": "cr1", "status": "pending"}]
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.get_pending_clip_requests()
        self.assertEqual(result, data)

    def test_reel_calls_send_this_installs_machine_id(self):
        """The install that downloaded a recording holds its footage: TTT lists
        and lets claim only the reels cut from it, so the install says who it is."""
        self.client._http.request = Mock(return_value=_mock_response(200, []))
        self.client.get_pending_highlights("cam-1", "m-1")
        params = self.client._http.request.call_args[1]["params"]
        self.assertEqual(
            params, {"status": "pending", "camera_id": "cam-1", "machine_id": "m-1"}
        )

        self.client._http.request = Mock(return_value=_mock_response(200, {"id": "r"}))
        self.client.claim_highlight("r", "cam-1", "m-1")
        body = self.client._http.request.call_args[1]["json"]
        self.assertEqual(body, {"camera_id": "cam-1", "machine_id": "m-1"})

        self.client._http.request = Mock(return_value=_mock_response(200, []))
        self.client.register_recordings("cam-1", "team-1", [], "m-1")
        params = self.client._http.request.call_args[1]["params"]
        self.assertEqual(
            params, {"camera_id": "cam-1", "team_id": "team-1", "machine_id": "m-1"}
        )

    def test_the_reel_poll_can_ask_for_this_installs_own_renders(self):
        """With include_claimed the install's unfinished renders come
        back too, so a restart resumes them. Only alongside its machine id."""
        self.client._http.request = Mock(return_value=_mock_response(200, []))
        self.client.get_pending_highlights("cam-1", "m-1", include_claimed=True)
        params = self.client._http.request.call_args[1]["params"]
        self.assertEqual(params["include_claimed"], "true")
        self.client.get_pending_highlights("cam-1", None, include_claimed=True)
        params = self.client._http.request.call_args[1]["params"]
        self.assertNotIn("include_claimed", params)

    def test_reel_reports_name_the_install(self):
        """Progress and results are taken only from the install holding the
        claim, so each PATCH carries ?machine_id= (and nothing when it isn't known)."""
        self.client._http.request = Mock(return_value=_mock_response(200, {}))
        calls = [
            lambda m: self.client.update_highlight_progress(
                "r1", stage="trimming", percent=5, machine_id=m
            ),
            lambda m: self.client.complete_highlight(
                "r1", file_path="/x.mp4", youtube_video_id="YT", machine_id=m
            ),
            lambda m: self.client.fail_highlight("r1", "boom", m),
        ]
        for call in calls:
            call("m-1")
            kw = self.client._http.request.call_args[1]
            self.assertEqual(kw["params"], {"machine_id": "m-1"})
            call(None)
            self.assertFalse(self.client._http.request.call_args[1].get("params"))

    def test_reel_calls_without_a_machine_id_send_none(self):
        self.client._http.request = Mock(return_value=_mock_response(200, []))
        self.client.get_pending_highlights("cam-1")
        self.assertNotIn("machine_id", self.client._http.request.call_args[1]["params"])
        self.client.register_recordings("cam-1", "team-1", [])
        self.assertNotIn("machine_id", self.client._http.request.call_args[1]["params"])

    def test_start_clip_request(self):
        data = {"id": "cr1", "status": "in_progress"}
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.start_clip_request("cr1")
        self.assertEqual(result["status"], "in_progress")
        call_args = self.client._http.request.call_args
        self.assertIn("/api/clip-requests/cr1/start", call_args[0][1])

    def test_fulfill_clip_request(self):
        data = {"id": "cr1", "status": "fulfilled"}
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.fulfill_clip_request(
            "cr1", "https://drive.google.com/file", "Done"
        )
        self.assertEqual(result["status"], "fulfilled")
        call_args = self.client._http.request.call_args
        body = call_args[1]["json"]
        self.assertEqual(body["fulfilled_url"], "https://drive.google.com/file")
        self.assertEqual(body["fulfilled_notes"], "Done")

    # ------------------------------------------------------------------
    # Schedule & game management
    # ------------------------------------------------------------------

    def test_get_schedule(self):
        data = [
            {
                "game_id": "g1",
                "opponent_name": "Falcons",
                "start_time": "2026-03-08T15:00:00Z",
            }
        ]
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.get_schedule("team-1", "2026-03-01", "2026-03-31")
        self.assertEqual(result, data)
        call_args = self.client._http.request.call_args
        params = call_args[1]["params"]
        self.assertEqual(params["team_id"], "team-1")
        self.assertEqual(params["start_date"], "2026-03-01")
        self.assertEqual(params["end_date"], "2026-03-31")

    def test_get_schedule_no_dates(self):
        self.client._http.request = Mock(return_value=_mock_response(200, []))
        self.client.get_schedule("team-1")
        call_args = self.client._http.request.call_args
        params = call_args[1]["params"]
        self.assertEqual(params, {"team_id": "team-1"})

    def test_get_roster(self):
        # player_id is the stable identity; user_id is optional (null for
        # accountless youth players, present for login-backed staff).
        data = [
            {
                "player_id": "p1",
                "user_id": None,
                "full_name": "Player One",
                "role": "player",
            },
            {
                "player_id": "p2",
                "user_id": "u2",
                "full_name": "Coach Smith",
                "role": "coach",
            },
        ]
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.get_roster("team-1")
        self.assertEqual(result, data)
        # Passthrough must not choke on user_id=None entries.
        self.assertIsNone(result[0]["user_id"])
        call_args = self.client._http.request.call_args
        self.assertEqual(call_args[1]["params"]["team_id"], "team-1")

    def test_auto_match_video_matched(self):
        data = {
            "matched": True,
            "game_id": "g1",
            "opponent_name": "Falcons",
            "message": "ok",
        }
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.auto_match_video(
            "team-1", "https://youtube.com/watch?v=abc", "2026-03-08T15:00:00Z"
        )
        self.assertTrue(result["matched"])
        call_args = self.client._http.request.call_args
        body = call_args[1]["json"]
        self.assertEqual(body["team_id"], "team-1")
        self.assertEqual(body["video_url"], "https://youtube.com/watch?v=abc")
        self.assertNotIn("game_id", body)

    def test_auto_match_video_sends_the_matched_game(self):
        self.client._http.request = Mock(
            return_value=_mock_response(
                200, {"matched": True, "game_id": "g1", "message": "ok"}
            )
        )
        self.client.auto_match_video(
            "team-1", "https://youtu.be/abc", "2026-03-08T15:00:00Z", game_id="g1"
        )
        body = self.client._http.request.call_args[1]["json"]
        self.assertEqual(body["game_id"], "g1")

    def test_auto_match_video_sends_both_videos_and_the_recording_folder(self):
        self.client._http.request = Mock(
            return_value=_mock_response(200, {"matched": True, "message": "ok"})
        )
        self.client.auto_match_video(
            "team-1",
            "https://youtu.be/processed1",
            "2026-03-08T15:00:00Z",
            full_field_video_url="https://youtu.be/fullfield1",
            recording_group_dir="2026.03.08-15.00.00",
        )
        body = self.client._http.request.call_args[1]["json"]
        self.assertEqual(
            body,
            {
                "team_id": "team-1",
                "video_url": "https://youtu.be/processed1",
                "full_field_video_url": "https://youtu.be/fullfield1",
                "recorded_at": "2026-03-08T15:00:00Z",
                "recording_group_dir": "2026.03.08-15.00.00",
            },
        )

    def test_auto_match_video_full_field_only_omits_video_url(self):
        self.client._http.request = Mock(
            return_value=_mock_response(200, {"matched": True, "message": "ok"})
        )
        self.client.auto_match_video(
            "team-1",
            None,
            "2026-03-08T15:00:00Z",
            full_field_video_url="https://youtu.be/fullfield1",
        )
        body = self.client._http.request.call_args[1]["json"]
        self.assertNotIn("video_url", body)
        self.assertEqual(body["full_field_video_url"], "https://youtu.be/fullfield1")

    def test_auto_match_video_no_match(self):
        data = {"matched": False, "game_id": None, "message": "No matching game found"}
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.auto_match_video(
            "team-1", "https://youtube.com/watch?v=abc", "2026-03-08T15:00:00Z"
        )
        self.assertFalse(result["matched"])

    # ------------------------------------------------------------------
    # Game sessions
    # ------------------------------------------------------------------

    def test_get_game_sessions_with_dir(self):
        data = [{"id": "gs1", "recording_group_dir": "/data/2026-03-08"}]
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.get_game_sessions(
            "team-1", recording_group_dir="/data/2026-03-08"
        )
        self.assertEqual(result, data)
        params = self.client._http.request.call_args[1]["params"]
        self.assertEqual(params["recording_group_dir"], "/data/2026-03-08")

    def test_get_game_sessions_without_dir(self):
        self.client._http.request = Mock(return_value=_mock_response(200, []))
        self.client.get_game_sessions("team-1")
        params = self.client._http.request.call_args[1]["params"]
        self.assertNotIn("recording_group_dir", params)

    def test_create_game_session_minimal(self):
        data = {"id": "gs1", "team_id": "team-1"}
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.create_game_session(
            "team-1", "/data/2026-03-08", "2026-03-08", "Falcons"
        )
        self.assertEqual(result["id"], "gs1")
        body = self.client._http.request.call_args[1]["json"]
        self.assertEqual(body["opponent_name"], "Falcons")
        self.assertEqual(body["status"], "processing")
        self.assertNotIn("video_youtube_id", body)

    def test_create_game_session_with_youtube_id(self):
        self.client._http.request = Mock(
            return_value=_mock_response(200, {"id": "gs1"})
        )
        self.client.create_game_session(
            "team-1",
            "/data/2026-03-08",
            "2026-03-08",
            "Falcons",
            video_youtube_id="abc123",
        )
        body = self.client._http.request.call_args[1]["json"]
        self.assertEqual(body["video_youtube_id"], "abc123")

    def test_update_game_session(self):
        data = {"id": "gs1", "status": "uploaded"}
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.update_game_session(
            "gs1", status="uploaded", video_youtube_id="xyz"
        )
        self.assertEqual(result["status"], "uploaded")
        body = self.client._http.request.call_args[1]["json"]
        self.assertEqual(body["status"], "uploaded")
        self.assertEqual(body["video_youtube_id"], "xyz")

    # ------------------------------------------------------------------
    # Time sync
    # ------------------------------------------------------------------

    def test_get_whistle_taps(self):
        data = [{"label": "kickoff", "device_timestamp": "2026-06-01T14:05:01Z"}]
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        self.assertEqual(self.client.get_whistle_taps("gs1"), data)
        call = self.client._http.request.call_args
        self.assertEqual(call[0][0], "GET")
        self.assertTrue(call[0][1].endswith("/api/internal/sync-anchors/whistles"))
        self.assertEqual(call[1]["params"], {"game_session_id": "gs1"})

    def test_get_sync_anchors(self):
        data = [{"id": "sa1", "anchor_type": "chirp", "status": "pending"}]
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.get_sync_anchors("gs1")
        self.assertEqual(result, data)
        params = self.client._http.request.call_args[1]["params"]
        self.assertEqual(params["game_session_id"], "gs1")

    def test_update_sync_anchor(self):
        data = {"id": "sa1", "status": "detected"}
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.update_sync_anchor(
            "sa1",
            detected_at_video_time=123.45,
            detection_confidence=0.95,
            computed_offset_ms=-3200.0,
            status="detected",
        )
        self.assertEqual(result["status"], "detected")
        body = self.client._http.request.call_args[1]["json"]
        self.assertAlmostEqual(body["detected_at_video_time"], 123.45)
        self.assertAlmostEqual(body["detection_confidence"], 0.95)

    def test_reconcile_game_session(self):
        data = {
            "sync_status": "synced",
            "true_recording_start": "2026-03-08T14:58:00Z",
            "tags_updated": 5,
        }
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.reconcile_game_session("gs1")
        self.assertEqual(result["tags_updated"], 5)
        call_url = self.client._http.request.call_args[0][1]
        self.assertIn("/api/game-sessions/gs1/reconcile", call_url)

    # ------------------------------------------------------------------
    # Moment tags & clips
    # ------------------------------------------------------------------

    def test_get_pending_moment_tags(self):
        data = [
            {
                "id": "mt1",
                "tagged_at": "2026-03-08T15:10:00Z",
                "video_offset_seconds": None,
            }
        ]
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.get_pending_moment_tags("gs1")
        self.assertEqual(result, data)
        params = self.client._http.request.call_args[1]["params"]
        self.assertEqual(params["pending_offset"], "true")
        self.assertEqual(params["game_session_id"], "gs1")

    def test_update_moment_tag(self):
        data = {"id": "mt1", "video_offset_seconds": 720.5}
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.update_moment_tag(
            "mt1", video_offset_seconds=720.5, trimmed_offset_seconds=120.5
        )
        self.assertAlmostEqual(result["video_offset_seconds"], 720.5)
        body = self.client._http.request.call_args[1]["json"]
        self.assertAlmostEqual(body["trimmed_offset_seconds"], 120.5)

    def test_create_moment_clip(self):
        data = {"id": "mc1", "status": "pending"}
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.create_moment_clip("mt1", "gs1", 700.0, 730.0, 30.0)
        self.assertEqual(result["id"], "mc1")
        body = self.client._http.request.call_args[1]["json"]
        self.assertEqual(body["moment_tag_id"], "mt1")
        self.assertEqual(body["game_session_id"], "gs1")
        self.assertAlmostEqual(body["clip_start_offset"], 700.0)
        self.assertAlmostEqual(body["clip_end_offset"], 730.0)

    def test_create_moment_clip_default_duration(self):
        self.client._http.request = Mock(
            return_value=_mock_response(200, {"id": "mc1"})
        )
        self.client.create_moment_clip("mt1", "gs1", 700.0, 730.0)
        body = self.client._http.request.call_args[1]["json"]
        self.assertAlmostEqual(body["clip_duration"], 30.0)

    def test_update_moment_clip(self):
        data = {"id": "mc1", "status": "ready", "file_path": "/clips/mc1.mp4"}
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.update_moment_clip(
            "mc1", status="ready", file_path="/clips/mc1.mp4"
        )
        self.assertEqual(result["status"], "ready")
        body = self.client._http.request.call_args[1]["json"]
        self.assertEqual(body["file_path"], "/clips/mc1.mp4")

    # ------------------------------------------------------------------
    # Schedule providers — PlayMetrics onboarding additions
    # ------------------------------------------------------------------

    def test_create_schedule_provider_default(self):
        data = {"id": "p1", "provider_type": "teamsnap"}
        self.client._http.request = Mock(return_value=_mock_response(201, data))
        result = self.client.create_schedule_provider(
            {"provider_type": "teamsnap", "credentials": {"client_id": "cid"}}
        )
        self.assertEqual(result["id"], "p1")
        # No dry_run param when default
        self.assertIsNone(self.client._http.request.call_args[1].get("params"))

    def test_create_schedule_provider_dry_run(self):
        dry_run_response = {"ok": True, "teams": [{"id": "t1", "name": "Eagles"}]}
        self.client._http.request = Mock(
            return_value=_mock_response(201, dry_run_response)
        )
        result = self.client.create_schedule_provider(
            {"provider_type": "teamsnap", "credentials": {"client_id": "cid"}},
            dry_run=True,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["teams"][0]["id"], "t1")
        # dry_run=true should be passed as a query param
        self.assertEqual(
            self.client._http.request.call_args[1]["params"], {"dry_run": "true"}
        )

    def test_connect_playmetrics(self):
        data = {
            "refresh_token": "rt-1",
            "roles": [{"id": "role-1", "name": "Coach"}],
            "teams": [{"id": "tm-1", "name": "Eagles", "role_id": "role-1"}],
        }
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.connect_playmetrics("user@example.com", "pw")
        self.assertEqual(result["refresh_token"], "rt-1")
        self.assertEqual(result["roles"][0]["id"], "role-1")
        # Body should carry email + password; URL should be the connect endpoint
        call_args = self.client._http.request.call_args
        self.assertEqual(
            call_args[0],
            (
                "POST",
                "https://api.test.com/api/internal/device-link/schedule-providers/playmetrics/connect",
            ),
        )
        self.assertEqual(
            call_args[1]["json"], {"email": "user@example.com", "password": "pw"}
        )

    # ------------------------------------------------------------------
    # Pipeline Questions
    # ------------------------------------------------------------------

    def test_create_pipeline_question(self):
        data = {"id": "pq-1", "question_type": "game_start", "title": "Game?"}
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.create_pipeline_question(
            team_id="team-1",
            question_type="game_start",
            title="Game Starting?",
            message="Does this look like a game?",
            actions=[{"label": "Yes", "value": "yes"}, {"label": "No", "value": "no"}],
            recording_group_dir="2026.04.19-14.30.00",
        )
        self.assertEqual(result["question_type"], "game_start")
        call_args = self.client._http.request.call_args
        self.assertEqual(call_args[0][0], "POST")
        body = call_args[1]["json"]
        self.assertEqual(body["question_type"], "game_start")
        self.assertEqual(len(body["actions"]), 2)
        self.assertEqual(body["recording_group_dir"], "2026.04.19-14.30.00")

    def test_get_pipeline_question(self):
        data = {"id": "pq-1", "response_value": "yes"}
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.get_pipeline_question("pq-1")
        self.assertEqual(result["response_value"], "yes")
        call_args = self.client._http.request.call_args
        self.assertIn("/api/pipeline-questions/pq-1", call_args[0][1])

    def test_cancel_pipeline_question(self):
        self.client._http.request = Mock(
            return_value=_mock_response(200, {"id": "pq-1"})
        )
        self.client.cancel_pipeline_question("pq-1")
        call_args = self.client._http.request.call_args
        self.assertEqual(call_args[0][0], "PATCH")
        self.assertIn("/respond", call_args[0][1])
        body = call_args[1]["json"]
        self.assertEqual(body["response_value"], "__cancelled__")

    # ------------------------------------------------------------------
    # Model licensing + support grants
    # ------------------------------------------------------------------

    def test_list_model_versions(self):
        data = [{"version": "1.0.0", "tier": "free", "channel": "stable"}]
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.list_model_versions("video.ball_detection")
        self.assertEqual(result, data)
        call_args = self.client._http.request.call_args
        self.assertEqual(call_args[0][0], "GET")
        self.assertIn("/api/models/video.ball_detection/versions", call_args[0][1])

    def test_list_model_versions_with_filters(self):
        self.client._http.request = Mock(return_value=_mock_response(200, []))
        self.client.list_model_versions(
            "video.ball_detection", channel="beta", pipeline_version="2.0.0"
        )
        call_args = self.client._http.request.call_args
        self.assertEqual(
            call_args[1]["params"], {"channel": "beta", "pipeline_version": "2.0.0"}
        )

    def test_acquire_model_license(self):
        data = {
            "license_id": "abcd",
            "license_token": "TOKEN",
            "license_signature": "SIG",
            "wrapped_key": "KEY",
            "model_key": "video.ball_detection",
            "version": "1.0.0",
            "tier": "free",
            "expires_at": "2026-05-25T00:00:00Z",
        }
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.acquire_model_license("video.ball_detection")
        self.assertEqual(result["wrapped_key"], "KEY")
        call_args = self.client._http.request.call_args
        self.assertEqual(call_args[0][0], "POST")
        self.assertIn("/api/models/video.ball_detection/license", call_args[0][1])

    def test_redeem_support_grant_happy_path(self):
        data = {
            "grant_id": "g-1",
            "target_user_id": "u-1",
            "entitlement_key": "premium.video.ball_detection",
            "expires_at": "2026-05-25T00:00:00Z",
        }
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.redeem_support_grant("test-code-abc")
        self.assertEqual(result["grant_id"], "g-1")
        call_args = self.client._http.request.call_args
        self.assertEqual(call_args[0][0], "POST")
        self.assertIn("/api/grants/redeem", call_args[0][1])
        body = call_args[1]["json"]
        self.assertEqual(body, {"code": "test-code-abc"})

    def test_redeem_support_grant_does_not_send_bearer_auth(self):
        """The redeem endpoint is intentionally public; the code is the
        credential. Sending an Authorization header would defeat the point
        when the calling user can't authenticate normally."""
        self.client._http.request = Mock(return_value=_mock_response(200, {}))
        self.client.redeem_support_grant("test-code-abc")
        headers = self.client._http.request.call_args[1].get("headers", {})
        self.assertNotIn("Authorization", headers)
        self.assertEqual(headers.get("Content-Type"), "application/json")

    def test_redeem_support_grant_propagates_4xx(self):
        self.client._http.request = Mock(
            return_value=_mock_response(404, text="not found")
        )
        with self.assertRaises(TTTApiError) as ctx:
            self.client.redeem_support_grant("bad-code")
        self.assertEqual(ctx.exception.status_code, 404)

    def test_redeem_support_grant_works_when_not_authenticated(self):
        """Even with no access token, redemption must work — that's the
        whole point of a support code."""
        self.client._access_token = None
        data = {
            "grant_id": "g-1",
            "target_user_id": "u-1",
            "entitlement_key": "free.video.ball_detection",
            "expires_at": "2026-05-25T00:00:00Z",
        }
        self.client._http.request = Mock(return_value=_mock_response(200, data))
        result = self.client.redeem_support_grant("test-code-abc")
        self.assertEqual(result["grant_id"], "g-1")

    # ------------------------------------------------------------------
    # Device link: stuck downloads
    # ------------------------------------------------------------------

    def test_report_stuck_downloads_replaces_the_machines_list(self):
        rows = [
            {
                "camera_id": "c-1",
                "group_dir": "2026.07.01-10.00.00",
                "file_name": "a.mp4",
                "recorded_at": "2026-07-01T10:00:00",
                "failed_attempts": 2,
                "error_message": "timed out",
                "last_failed_at": None,
            }
        ]
        self.client._http.request = Mock(
            return_value=_mock_response(200, {"machine_id": "m-1", "count": 1})
        )
        result = self.client.report_stuck_downloads("m-1", rows)
        self.assertEqual(result, {"machine_id": "m-1", "count": 1})
        call_args = self.client._http.request.call_args
        self.assertEqual(
            call_args[0],
            (
                "PUT",
                "https://api.test.com/api/internal/device-link/stuck-downloads",
            ),
        )
        self.assertEqual(call_args[1]["json"], {"machine_id": "m-1", "downloads": rows})
        self.assertEqual(
            call_args[1]["headers"]["Authorization"], "Bearer test-jwt-token"
        )

    def test_report_stuck_downloads_raises_on_404(self):
        self.client._http.request = Mock(
            return_value=_mock_response(404, text="machine not registered")
        )
        with self.assertRaises(TTTApiError) as ctx:
            self.client.report_stuck_downloads("m-1", [])
        self.assertEqual(ctx.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()


# ----------------------------------------------------------------------
# TTT device sign-in (soccer-cam knows only TTT's API URL)
# ----------------------------------------------------------------------


def _client(tmp_path):
    return TTTApiClient(api_base_url="https://ttt.example/", storage_path=str(tmp_path))


def test_begin_sign_in_builds_pkce_start_url(tmp_path):
    import base64
    import hashlib
    from urllib.parse import parse_qs, urlparse

    url, state, verifier = _client(tmp_path).begin_sign_in(
        "http://127.0.0.1:8765/ttt/callback"
    )
    target = urlparse(url)
    q = parse_qs(target.query)
    assert f"{target.scheme}://{target.netloc}{target.path}" == (
        "https://ttt.example/api/device-auth/start"
    )
    assert q["state"] == [state]
    expected = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        .rstrip(b"=")
        .decode()
    )
    assert q["code_challenge"] == [expected]
    assert 43 <= len(verifier) <= 128


@pytest.mark.parametrize(
    "hostname,shown",
    [
        ("MARKS-PC", "MARKS-PC"),
        ("Sams-MacBook-Pro.local", "Sams-MacBook-Pro"),
        ("club (laptop) #2", "club laptop 2"),
        ("x" * 50, "x" * 40),
        ("0a1b2c3d4e5f", None),
        ("", None),
    ],
)
def test_begin_sign_in_names_this_computer(tmp_path, monkeypatch, hostname, shown):
    from urllib.parse import parse_qs, urlparse

    monkeypatch.setattr("socket.gethostname", lambda: hostname)
    url, _, _ = _client(tmp_path).begin_sign_in("http://127.0.0.1:8765/ttt/callback")
    assert parse_qs(urlparse(url).query).get("device_name") == (
        [shown] if shown else None
    )


def test_refresh_goes_to_the_sessions_token_address(tmp_path):
    from unittest.mock import MagicMock

    c = _client(tmp_path)
    c._refresh_token_value = "old"
    c._sync = dict(SYNC)
    resp = MagicMock(status_code=200)
    resp.json.return_value = {
        "access_token": "a.e30.s",
        "refresh_token": "new",
        "expires_in": 3600,
    }
    c._http = MagicMock()
    c._http.post.return_value = resp
    c.refresh_token()
    assert c._http.post.call_args.args[0] == SYNC["token_url"]
    assert c._http.post.call_args.kwargs["headers"] == {"apikey": "public-key"}
    assert c._http.post.call_args.kwargs["json"] == {"refresh_token": "old"}
    assert c._refresh_token_value == "new"
    assert c._sync == SYNC  # a renewal carries none; the sign-in's are kept


def test_sign_in_keeps_the_sync_addresses_with_the_session(tmp_path):
    from unittest.mock import MagicMock

    c = _client(tmp_path)
    c._http = MagicMock()
    c._http.post.return_value = _mock_response(
        200,
        json_data={
            "access_token": "a.e30.s",
            "refresh_token": "r1",
            "expires_in": 3600,
            "sync": SYNC,
        },
    )
    c.complete_sign_in("c" * 30, "v" * 43, "http://127.0.0.1:8765/ttt/callback")
    assert c.has_sync()
    saved = json.loads(c._token_file.read_text(encoding="utf-8"))
    assert saved["sync"] == SYNC
    assert _client(tmp_path).has_sync()  # another client reads them from disk


@pytest.mark.parametrize(
    "sync",
    [None, {}, {**SYNC, "api_key": ""}, {"check_in_url": "x", "token_url": "y"}],
)
def test_incomplete_sync_addresses_are_not_kept(tmp_path, sync):
    c = _client(tmp_path)
    c._store_auth_response(
        {"access_token": "a", "refresh_token": "r", "expires_in": 3600, "sync": sync}
    )
    assert c.has_sync() is False


def test_check_in_posts_to_the_sessions_address(tmp_path):
    c = _signed_in(tmp_path)
    c._http.post.return_value = _mock_response(
        200, json_data={"registered": True, "work_version": 3}
    )
    body = {"p_machine_id": "m-1", "p_next_check_in_seconds": 120}
    assert c.check_in(body) == {
        "registered": True,
        "work_version": 3,
        TTTApiClient.CHECK_IN_ACCOUNT_KEY: None,  # this token names no account
    }
    call = c._http.post.call_args
    assert call.args[0] == SYNC["check_in_url"]
    assert call.kwargs["json"] == body
    assert call.kwargs["headers"]["apikey"] == "public-key"
    assert call.kwargs["headers"]["Authorization"] == "Bearer old.e30.s"
    c._http.request.assert_not_called()  # nothing to TTT's API


def test_a_check_in_401_marks_the_token_stale(tmp_path):
    import time as _time

    c = _signed_in(tmp_path)
    c._http.post.return_value = _mock_response(401, text='{"message":"JWT expired"}')
    with pytest.raises(TTTApiError) as err:
        c.check_in({"p_machine_id": "m-1"})
    assert err.value.status_code == 401
    assert c._expires_at is not None and c._expires_at < _time.time()


def test_check_in_without_sync_addresses_sends_nothing(tmp_path):
    c = _signed_in(tmp_path)
    c._sync = None
    with pytest.raises(TTTApiError):
        c.check_in({"p_machine_id": "m-1"})
    c._http.post.assert_not_called()


def test_other_instances_pick_up_sign_in_and_sign_out(tmp_path):
    import json as _json
    import os as _os

    running = _client(tmp_path)  # e.g. the clip-request processor's client
    assert not running.has_session()
    tokens = saved_session_path(tmp_path, running.api_base_url)
    tokens.parent.mkdir(parents=True)
    tokens.write_text(
        _json.dumps(
            {
                "api_base_url": running.api_base_url,
                "access_token": "a",
                "refresh_token": "r",
                "expires_at": time.time() + 3600,
            }
        )
    )
    _os.utime(tokens, (time.time() + 5, time.time() + 5))
    assert running.has_session()  # web sign-in reached the running client
    tokens.unlink()
    assert not running.has_session()  # and so does sign-out


@pytest.mark.parametrize("saved_base", [None, "https://other.example"])
def test_does_not_send_a_saved_session_to_a_different_or_unverified_endpoint(
    tmp_path, saved_base
):
    client = _client(tmp_path)
    tokens = saved_session_path(tmp_path, client.api_base_url)
    tokens.parent.mkdir()
    saved = {
        "access_token": "old",
        "refresh_token": "refresh",
        "expires_at": time.time() + 3600,
    }
    if saved_base:
        saved["api_base_url"] = saved_base
    tokens.write_text(json.dumps(saved), encoding="utf-8")

    client._http = Mock()
    assert not client.ensure_signed_in()
    with pytest.raises(TTTApiError, match="Not signed in"):
        client.get_team_assignments()
    assert not client._http.mock_calls
    assert json.loads(tokens.read_text(encoding="utf-8")) == saved


def test_alternate_endpoint_never_touches_the_default_binaries_session(tmp_path):
    client = TTTApiClient(_DEFAULT_API_BASE_URL, str(tmp_path))
    client._store_auth_response(
        {"access_token": "original", "refresh_token": "r1", "expires_in": 3600}
    )
    assert client.has_session()

    other = TTTApiClient("https://other.example", str(tmp_path))
    assert not other.has_session()
    other._store_auth_response(
        {"access_token": "replacement", "refresh_token": "r2", "expires_in": 3600}
    )
    default_file = tmp_path / "ttt" / "tokens.json"
    assert (
        json.loads(default_file.read_text(encoding="utf-8"))["access_token"]
        == "original"
    )
    assert client.has_session()
    assert other.has_session()
    other.clear_session()
    assert default_file.is_file()
    assert client.has_session()


def test_mock_auto_match_uses_the_reported_game_id():
    from video_grouper.api_integrations.mock_ttt_api import MockTTTApiClient

    client = MockTTTApiClient.__new__(MockTTTApiClient)
    client._games = [
        {"game_id": "g-1", "opponent_name": "A"},
        {"game_id": "g-2", "opponent_name": "B"},
    ]
    assert client.auto_match_video("t", "u", "r", game_id="g-2")["game_id"] == "g-2"
    assert client.auto_match_video("t", "u", "r")["game_id"] == "g-1"
    assert client.auto_match_video("t", "u", "r", game_id="gone")["game_id"] == "g-1"


def test_second_client_adopts_a_refresh_instead_of_reusing_the_token(tmp_path):
    """Review finding: clients sharing tokens.json must not both spend the
    same refresh token (a rotated-out token is rejected and can revoke)."""
    import json as _json
    import os as _os
    from unittest.mock import MagicMock

    tokens = saved_session_path(tmp_path, "https://ttt.example")
    tokens.parent.mkdir(parents=True)
    tokens.write_text(
        _json.dumps(
            {
                "api_base_url": "https://ttt.example",
                "access_token": "old",
                "refresh_token": "r1",
                "expires_at": time.time() - 5,
                "sync": SYNC,
            }
        )
    )
    a, b = _client(tmp_path), _client(tmp_path)
    resp = MagicMock(status_code=200)
    resp.json.return_value = {
        "access_token": "a.e30.s",
        "refresh_token": "r2",
        "expires_in": 3600,
    }
    a._http = MagicMock()
    a._http.post.return_value = resp
    b._http = MagicMock()
    a.refresh_token()
    _os.utime(tokens, (time.time() + 5, time.time() + 5))
    b.refresh_token()  # b still holds r1 in memory
    b._http.post.assert_not_called()
    assert b._refresh_token_value == "r2"


def _signed_in(tmp_path, *, expires_in=3600):
    """A client with a saved session whose access token is still fresh."""
    import time as _time
    from unittest.mock import MagicMock

    c = _client(tmp_path)
    c._access_token = "old.e30.s"
    c._refresh_token_value = "refresh-1"
    c._expires_at = _time.time() + expires_in
    c._sync = dict(SYNC)
    c._save_tokens()
    c._http = MagicMock()
    return c


def test_a_refused_refresh_token_signs_the_install_out(tmp_path):
    """TTT answers 403 invalid_grant to a revoked refresh token. No retry can revive it,
    so the install signs out (and asks for a sign-in) instead of retrying every minute
    while looking signed in (integration audit 2026-12-04)."""
    c = _signed_in(tmp_path, expires_in=-10)
    c._http.post.return_value = _mock_response(
        403, text='{"detail":"invalid_grant: refresh token rejected"}'
    )
    assert c.ensure_signed_in() is False
    assert c.has_session() is False
    assert not c._token_file.exists()


def test_a_refresh_ttt_cannot_answer_now_keeps_the_session(tmp_path):
    """Offline, rate limited or TTT down: the session is kept for the next try."""
    c = _signed_in(tmp_path, expires_in=-10)
    for status in (429, 503):
        c._refresh_retry_at = 0.0
        c._http.post.return_value = _mock_response(status, text='{"detail":"later"}')
        assert c.ensure_signed_in() is False
        assert c.has_session() is True


def test_reel_claim_and_blocker_omit_an_unknown_camera(tmp_path):
    """TTT validates camera_id as a UUID: "" was a 422 on every moment-tagger reel."""
    c = _signed_in(tmp_path)
    c._http.request.return_value = _mock_response(200, json_data={})
    c.claim_highlight("r-1", None, "machine-1")
    assert c._http.request.call_args.kwargs["json"] == {"machine_id": "machine-1"}
    c.report_blocker("r-1", None, "no footage")
    assert c._http.request.call_args.kwargs["json"] == {"reason": "no footage"}
    c.claim_highlight("r-1", "cam-1", None)
    assert c._http.request.call_args.kwargs["json"] == {
        "machine_id": None,
        "camera_id": "cam-1",
    }


def test_clip_delivery_problems_reach_ttt(tmp_path):
    c = _signed_in(tmp_path)
    c._http.request.return_value = _mock_response(200, json_data={})
    c.report_clip_delivery_error("q-1", "x" * 600)
    args, kwargs = c._http.request.call_args
    assert args == (
        "PATCH",
        "https://ttt.example/api/internal/device-link/clip-requests/q-1/delivery-error",
    )
    assert kwargs["json"] == {"reason": "x" * 500}
    c.release_recorded_clip_request("q-1", "m", "rec", "segments could not be cut")
    kwargs = c._http.request.call_args.kwargs
    assert kwargs["params"] == {"machine_id": "m", "recording_id": "rec"}
    assert kwargs["json"] == {"reason": "segments could not be cut"}
    c.release_recorded_clip_request("q-1", "m", "rec")
    assert "json" not in c._http.request.call_args.kwargs


def test_a_recorded_requests_retryable_error_goes_to_its_own_route(tmp_path):
    c = _signed_in(tmp_path)
    c._http.request.return_value = _mock_response(200, json_data={})
    c.report_recorded_clip_delivery_error("q-1", "m", "rec", "x" * 600)
    call = c._http.request.call_args
    assert call.args[0] == "PATCH"
    assert call.args[1].endswith(
        "/api/internal/device-link/clip-requests/recorded/q-1/delivery-error"
    )
    assert call.kwargs["params"] == {"machine_id": "m", "recording_id": "rec"}
    assert call.kwargs["json"] == {"reason": "x" * 500}


def test_default_endpoint_is_the_production_api_host():
    # The web app's host answers 404 for every API route; installs built without
    # SOCCER_CAM_TTT_API_BASE_URL must still reach the API.
    assert _DEFAULT_API_BASE_URL == "https://api.teamtechtools.com"


def test_a_refused_refresh_keeps_a_sign_in_that_landed_meanwhile(tmp_path):
    """Codex review 2026-12-04: the browser sign-in wrote a new session while the old
    refresh token was being refused. The new session stays."""
    import time as _time

    c = _signed_in(tmp_path, expires_in=-10)
    other = _client(tmp_path)
    previous_stat = c._token_file.stat()

    def refused(*args, **kwargs):
        other._access_token = "fresh.e30.s"
        other._refresh_token_value = "from-browser"
        other._expires_at = _time.time() + 3600
        other._save_tokens()  # the sign-in landing on disk
        os.utime(
            c._token_file, ns=(previous_stat.st_atime_ns, previous_stat.st_mtime_ns)
        )
        return _mock_response(403, text='{"detail":"invalid_grant: rejected"}')

    c._http.post.side_effect = refused
    c.ensure_signed_in()
    assert c._token_file.exists()
    assert c._refresh_token_value == "from-browser"
    assert c.has_session() is True


def test_a_401_is_not_replayed_and_the_next_call_refreshes(tmp_path):
    """Codex review round 2 (2026-12-04): replaying a call after a 401 could send it as
    another account (a sign-in landed meanwhile) or revive a signed-out session. The
    call fails; the token is marked stale and the next call refreshes first."""
    c = _signed_in(tmp_path)
    c._http.request.side_effect = [
        _mock_response(401, text='{"detail":"expired"}'),
        _mock_response(200, json_data=[]),
    ]
    c._http.post.return_value = _mock_response(
        200,
        json_data={
            "access_token": "new.e30.s",
            "refresh_token": "refresh-2",
            "expires_in": 3600,
        },
    )
    with pytest.raises(TTTApiError) as err:
        c._request("PATCH", "https://ttt.example/api/x", json={})
    assert err.value.status_code == 401
    assert c._http.request.call_count == 1  # not replayed
    c._http.post.assert_not_called()

    assert c._request("GET", "https://ttt.example/api/device-link/me") == []
    assert c._http.post.call_count == 1  # refreshed before the next call
    assert (
        c._http.request.call_args.kwargs["headers"]["Authorization"]
        == "Bearer new.e30.s"
    )


def test_a_sign_in_ttt_keeps_refusing_is_asked_about_less_and_less(
    tmp_path, monkeypatch
):
    """Refreshing works but every new token is refused: without a wait, each call
    would refresh and be refused again, for ever."""
    clock = [1000.0]
    monkeypatch.setattr(
        "video_grouper.api_integrations.ttt_api.time.monotonic", lambda: clock[0]
    )
    c = _signed_in(tmp_path)
    c._http.request.return_value = _mock_response(401, text='{"detail":"no"}')

    def new_token():
        c._store_auth_response(
            {
                "access_token": f"token-{c._http.request.call_count}",
                "refresh_token": "next",
                "expires_in": 3600,
            }
        )

    monkeypatch.setattr(c, "refresh_token", new_token)
    for _ in range(24 * 60):  # a call a minute, for a day
        with pytest.raises(TTTApiError):
            c.get_team_assignments()
        clock[0] += 60
    assert c._http.request.call_count <= 32

    # Accepted again: back to normal at once.
    c._http.request.return_value = _mock_response(200, [])
    clock[0] += 3600
    assert c.get_team_assignments() == []
    assert c._refusals == 0


def test_a_401_makes_every_client_sharing_the_session_refresh(tmp_path):
    """Review (2026-12-04): the setup wizard uses a short-lived client per request.
    A 401 marked the token stale only in that client, so the next one sent the same
    rejected token again. It is now saved, and a fresh client refreshes first."""
    import time as _time
    from unittest.mock import MagicMock

    first = _signed_in(tmp_path)
    first._http.request.return_value = _mock_response(401, text='{"detail":"x"}')
    with pytest.raises(TTTApiError):
        first._request("GET", "https://ttt.example/api/device-link/me")

    fresh = _client(tmp_path)
    fresh._http = MagicMock()
    fresh._http.post.return_value = _mock_response(
        200,
        json_data={
            "access_token": "new.e30.s",
            "refresh_token": "refresh-2",
            "expires_in": 3600,
        },
    )
    fresh._http.request.return_value = _mock_response(200, json_data=[])
    assert fresh._expires_at is not None and fresh._expires_at < _time.time()
    assert fresh._request("GET", "https://ttt.example/api/device-link/me") == []
    assert fresh._http.post.call_count == 1  # refreshed before sending


def test_a_401_for_a_token_already_replaced_marks_nothing_stale(tmp_path):
    """The 401 was for an older token another thread already replaced."""
    import time as _time

    c = _signed_in(tmp_path)

    def rejected(*args, **kwargs):
        c._access_token = "newer.e30.s"  # another thread refreshed meanwhile
        c._expires_at = _time.time() + 3600
        return _mock_response(401, text='{"detail":"expired"}')

    c._http.request.side_effect = rejected
    with pytest.raises(TTTApiError):
        c._request("GET", "https://ttt.example/api/x")
    assert c._expires_at > _time.time()


def test_a_stale_token_refresh_that_fails_backs_off(tmp_path):
    """Codex review round 3: after a failed refresh, calls don't each hit TTT again."""
    c = _signed_in(tmp_path, expires_in=-10)
    c._http.post.return_value = _mock_response(503, text='{"detail":"later"}')
    for _ in range(3):
        with pytest.raises(TTTApiError):
            c._request("GET", "https://ttt.example/api/x")
    assert c._http.post.call_count == 1
    c._http.request.assert_not_called()
    assert c.has_session() is True


def test_a_session_saved_for_the_new_default_host_survives_the_upgrade(tmp_path):
    """Codex review round 5: an install already pointed at the production host kept
    its session in the per-endpoint file; making that host the default mustn't hide
    it."""
    from video_grouper.api_integrations.ttt_api import (
        _DEFAULT_API_BASE_URL,
        saved_session_path,
    )

    fresh = saved_session_path(tmp_path, _DEFAULT_API_BASE_URL)
    assert fresh.name == "tokens.json"
    import hashlib

    digest = hashlib.sha256(_DEFAULT_API_BASE_URL.encode()).hexdigest()
    legacy = tmp_path / "ttt" / f"tokens-{digest}.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text(
        json.dumps({"api_base_url": _DEFAULT_API_BASE_URL, "refresh_token": "r"}),
        encoding="utf-8",
    )
    # Moved once into tokens.json, which every client then uses (stable across a
    # sign-out that deletes it).
    assert saved_session_path(tmp_path, _DEFAULT_API_BASE_URL) == fresh
    assert not legacy.exists()
    assert json.loads(fresh.read_text(encoding="utf-8"))["refresh_token"] == "r"
    fresh.unlink()  # signed out
    assert saved_session_path(tmp_path, _DEFAULT_API_BASE_URL) == fresh


def test_sign_out_waits_for_a_refresh_in_flight(tmp_path):
    """Review (2026-12-04): signing out while another client is mid-refresh must
    not let that refresh write the session back afterwards."""
    import threading

    from video_grouper.utils.locking import FileLock

    client = _client(tmp_path)
    client._store_auth_response(
        {"access_token": "a", "refresh_token": "r", "expires_in": 3600}
    )
    holding = FileLock(str(client._token_file), timeout=5)
    holding.acquire()
    done = threading.Event()
    t = threading.Thread(target=lambda: (client.clear_session(), done.set()))
    t.start()
    try:
        assert not done.wait(0.5), "sign-out must wait for the refresh lock"
        # The refresh finishes and saves a new session while sign-out waits.
        client._token_file.write_text(client._token_file.read_text())
    finally:
        holding.release()
    t.join(10)
    assert done.is_set()
    assert not client._token_file.exists()
    assert not client.has_session()


def test_check_in_sends_one_sessions_credentials_together(tmp_path):
    """Another thread may load a different sign-in from disk while a check-in
    is being put together: the address, token and key all come from one
    session, never the old session's address with the new account's token."""
    c = _signed_in(tmp_path)

    class _SwappedMidRead(dict):
        def __getitem__(self, key):
            value = super().__getitem__(key)
            if key == "check_in_url":  # a concurrent reload lands right here
                c._access_token = "new.e30.s"
                c._sync = {
                    "check_in_url": "https://other.example/check-in",
                    "token_url": "https://other.example/token",
                    "api_key": "new-key",
                }
            return value

    c._sync = _SwappedMidRead(SYNC)
    c._http.post.return_value = _mock_response(200, json_data={"registered": True})
    c.check_in({"p_machine_id": "m-1"})
    call = c._http.post.call_args
    assert call.args[0] == SYNC["check_in_url"]
    assert call.kwargs["headers"]["Authorization"] == "Bearer old.e30.s"
    assert call.kwargs["headers"]["apikey"] == "public-key"


@pytest.mark.parametrize(
    "url",
    [
        "http://sync.example/check-in",
        "http://localhost.example.com/check-in",
        "http://10.0.0.5/check-in",
        "ftp://sync.example/check-in",
        "https:///no-host",
        "sync.example/check-in",
    ],
)
def test_a_sync_address_that_is_not_https_is_not_kept(tmp_path, url):
    """The check-in and renewal carry the session's tokens: never in clear
    text off this computer."""
    for field in ("check_in_url", "token_url"):
        c = _client(tmp_path)
        c._store_auth_response(
            {
                "access_token": "a",
                "refresh_token": "r",
                "expires_in": 3600,
                "sync": {**SYNC, field: url},
            }
        )
        assert c.has_sync() is False, (field, url)


@pytest.mark.parametrize(
    "url",
    [
        "https://sync.example/check-in",
        "http://127.0.0.1:54321/check-in",
        "http://127.8.9.10:54321/check-in",
        "http://localhost:54321/check-in",
        "http://[::1]:54321/check-in",
    ],
)
def test_https_or_loopback_sync_addresses_are_kept(tmp_path, url):
    """Local development runs the other end on this computer over plain HTTP."""
    c = _client(tmp_path)
    c._store_auth_response(
        {
            "access_token": "a",
            "refresh_token": "r",
            "expires_in": 3600,
            "sync": {"check_in_url": url, "token_url": url, "api_key": "k"},
        }
    )
    assert c.has_sync() is True


def _echo(*values):
    """An error body as a gateway that echoes the request might send it."""
    return "upstream error; request was: " + " ".join(values) + " " + "x" * 2000


def test_check_in_errors_never_quote_credentials(tmp_path, caplog):
    c = _signed_in(tmp_path)
    c._http.post.return_value = _mock_response(
        502,
        text=_echo(
            "Authorization: Bearer old.e30.s",
            "apikey: public-key",
            "refresh-1",
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1In0.c2ln",
        ),
    )
    with pytest.raises(TTTApiError) as err:
        c.check_in({"p_machine_id": "m-1"})
    for text in (str(err.value), err.value.response_body or ""):
        for secret in ("old.e30.s", "public-key", "refresh-1", "eyJhbGci"):
            assert secret not in text
        assert len(text) < 500
    assert err.value.status_code == 502


def test_renewal_errors_never_quote_credentials(tmp_path, caplog):
    import logging

    c = _signed_in(tmp_path, expires_in=-10)
    c._http.post.return_value = _mock_response(
        502, text=_echo("refresh_token=refresh-1", "apikey: public-key")
    )
    with caplog.at_level(logging.DEBUG):
        assert c.ensure_signed_in() is False
    with pytest.raises(TTTApiError) as err:
        c._refresh_retry_at = 0.0
        c.refresh_token()
    for text in (caplog.text, str(err.value), err.value.response_body or ""):
        assert "refresh-1" not in text and "public-key" not in text
    assert len(str(err.value)) < 500


def test_api_errors_never_quote_the_access_token(tmp_path):
    c = _signed_in(tmp_path)
    c._http.request.return_value = _mock_response(
        500, text='{"detail":"bad","echo":"Bearer old.e30.s"}'
    )
    with pytest.raises(TTTApiError) as err:
        c.get_team_assignments()
    assert "old.e30.s" not in str(err.value)
    assert '"detail":"bad"' in (err.value.response_body or "")


def test_renewal_backoff_survives_a_week_of_failures(tmp_path):
    """2 ** n past ~1,024 failures no longer fits a float: the exponent is
    capped, not only the result."""
    c = _client(tmp_path)
    c._refresh_failures = 5000
    assert c._refresh_backoff() == c.REFRESH_BACKOFF_MAX_SECONDS


def _jwt(sub):
    import base64

    def part(obj):
        raw = json.dumps(obj).encode()
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    return f"{part({'alg': 'none'})}.{part({'sub': sub, 'exp': 9999999999})}.sig"


def test_check_in_reports_the_account_of_the_token_it_sent(tmp_path):
    """The counters in the reply are that account's. A sign-in landing while
    the check-in is out must not relabel them with the new account."""
    c = _signed_in(tmp_path)
    c._access_token = _jwt("user-a")
    c._http.post.return_value = _mock_response(
        200, json_data={"registered": True, TTTApiClient.CHECK_IN_ACCOUNT_KEY: "x"}
    )

    def post(*args, **kwargs):
        c._access_token = _jwt("user-b")  # another sign-in lands meanwhile
        return c._http.post.return_value

    c._http.post.side_effect = post
    reply = c.check_in({"p_machine_id": "m-1"})
    assert reply[TTTApiClient.CHECK_IN_ACCOUNT_KEY] == "user-a"  # never the reply's
