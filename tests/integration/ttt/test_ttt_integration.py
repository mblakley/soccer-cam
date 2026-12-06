"""Comprehensive TTT integration tests.

Section A: End-to-end workflow tests (need live TTT backend)
Section B: Schedule, game, and content tests (need live TTT backend)
Section C: Standalone operation & graceful degradation (always run)
Section D: Auth edge cases (need live TTT backend)
"""

import tempfile
import uuid
from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest

from video_grouper.api_integrations.ttt_api import (
    TTTApiClient,
    TTTApiError,
    saved_session_path,
)

from .conftest import (
    CAMERA_ID,
    GAME_SESSION_ID,
    MOMENT_TAG_1_ID,
    PENDING_CLIP_REQUEST_ID,
    SYNC_CHECK_IN_URL,
    TEAM_ID,
    TTT_API_URL,
    check_in_now,
    seed_session,
)

pytestmark = [pytest.mark.integration]


# ===================================================================
# Section A: End-to-End Workflow Tests
# ===================================================================


class TestOnboardingWorkflow:
    """First-time setup sequence: login -> team discovery -> device config."""

    def test_01_session_persists(self, tmp_path):
        """A signed-in client persists its session to disk."""
        client = TTTApiClient(
            api_base_url=TTT_API_URL,
            storage_path=str(tmp_path),
        )
        assert not client.is_authenticated()
        seed_session(client)
        assert client.is_authenticated()
        # Tokens persisted to disk
        token_file = saved_session_path(tmp_path, client.api_base_url)
        assert token_file.exists()

    def test_02_get_team_assignments(self, ttt_client):
        """After login, discover which teams this user manages cameras for."""
        result = ttt_client.get_team_assignments()
        assert isinstance(result, list)
        assert len(result) > 0
        team_ids = [t.get("team_id") for t in result]
        assert TEAM_ID in team_ids

    def test_03_check_device_config(self, ttt_client):
        """get_device_config returns existing config or None for new device."""
        result = ttt_client.get_device_config()
        # May be None if no config saved yet, or a dict with stored config
        assert result is None or isinstance(result, dict)

    def test_04_save_device_config(self, ttt_client):
        """Save device config (camera IP, NTFY, YouTube settings)."""
        test_config = {
            "camera_ip": "192.168.1.100",
            "ntfy_topic": "test-soccer-cam",
            "ntfy_server_url": "https://ntfy.sh",
            "youtube_configured": True,
            "gcp_project_id": "test-gcp-project",
        }
        result = ttt_client.save_device_config(test_config)
        assert isinstance(result, dict)

    def test_05_retrieve_saved_device_config(self, ttt_client):
        """Retrieved config contains what was saved."""
        result = ttt_client.get_device_config()
        assert result is not None
        assert result.get("camera_ip") == "192.168.1.100"
        assert result.get("ntfy_topic") == "test-soccer-cam"
        assert result.get("youtube_configured") is True


class TestServiceRegistrationWorkflow:
    """App startup: register service -> check in -> camera config."""

    _service_id = None

    def test_01_register_service(self, ttt_client):
        """Register soccer-cam instance, get service_id back."""
        machine_name = f"integ-test-{uuid.uuid4().hex[:8]}"
        result = ttt_client.register_service(
            machine_name,
            {
                "ffmpeg": True,
                "autocam": False,
                "camera_type": "reolink",
                "camera_ip": "192.168.1.100",
            },
        )
        assert isinstance(result, dict)
        assert "id" in result
        TestServiceRegistrationWorkflow._service_id = result["id"]

    def test_02_check_in(self, ttt_client):
        """One check-in carries health and camera contact, and answers with
        the change counters, commands and camera enablement."""
        if not SYNC_CHECK_IN_URL:
            pytest.skip("TTT_SYNC_CHECK_IN_URL not set")
        sid = TestServiceRegistrationWorkflow._service_id
        assert sid is not None, "Service not registered"
        machine_id = str(uuid.uuid4())
        reply = ttt_client.check_in(
            {
                "p_machine_id": machine_id,
                "p_next_check_in_seconds": 120,
                "p_cameras": [{"camera_id": CAMERA_ID, "reachable": True}],
            }
        )
        # A new machine id: TTT doesn't know it yet.
        assert reply.get("registered") is False
        ttt_client.register_device(machine_id, "integ-test", [])
        # Registering counts as contact: TTT throttles a check-in within 15
        # seconds and says when to come back. check_in_now waits that long.
        reply = check_in_now(
            ttt_client,
            {
                "p_machine_id": machine_id,
                "p_service_id": sid,
                "p_next_check_in_seconds": 120,
                "p_health": {"cpu_usage_percent": 25.5, "version": "2.5.0-test"},
                "p_cameras": [{"camera_id": CAMERA_ID, "reachable": True}],
            },
        )
        assert reply.get("registered") is True
        assert isinstance(reply.get("work_version"), int)
        assert isinstance(reply.get("commands"), list)

    def test_05_get_camera_config(self, ttt_client):
        """Fetch camera configuration from TTT."""
        result = ttt_client.get_camera_config(CAMERA_ID)
        assert result is None or isinstance(result, dict)


class TestRecordingPipelineWorkflow:
    """Full recording lifecycle: register -> download -> combine -> trim -> upload."""

    _recording_ids = []
    _fail_recording_id = None

    def test_01_register_recordings(self, ttt_client):
        """Register new recording files, get recording IDs back."""
        ts = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
        files = [
            {
                "file_name": f"integ_test_{ts}_001.mp4",
                "file_group": f"integ-test-{ts}",
                "file_size_bytes": 1073741824,
                "duration_seconds": 1800.0,
                "recording_start": datetime.now(UTC).isoformat(),
                "recording_end": datetime.now(UTC).isoformat(),
            },
            {
                "file_name": f"integ_test_{ts}_002.mp4",
                "file_group": f"integ-test-{ts}",
                "file_size_bytes": 1073741824,
                "duration_seconds": 1800.0,
                "recording_start": datetime.now(UTC).isoformat(),
                "recording_end": datetime.now(UTC).isoformat(),
            },
        ]
        result = ttt_client.register_recordings(CAMERA_ID, TEAM_ID, files)
        assert isinstance(result, list)
        assert len(result) >= 1
        TestRecordingPipelineWorkflow._recording_ids = [
            r["id"] for r in result if "id" in r
        ]
        assert len(TestRecordingPipelineWorkflow._recording_ids) >= 1

    def test_02_download_in_progress(self, ttt_client):
        """Update recording: download stage starting."""
        rec_id = TestRecordingPipelineWorkflow._recording_ids[0]
        result = ttt_client.update_recording_step(
            rec_id,
            step_id="download",
            step_type="download",
            label="Download",
            status="running",
        )
        assert result is None or isinstance(result, dict)

    def test_03_download_complete(self, ttt_client):
        """Update recording: download complete."""
        rec_id = TestRecordingPipelineWorkflow._recording_ids[0]
        result = ttt_client.update_recording_step(
            rec_id,
            step_id="download",
            step_type="download",
            label="Download",
            status="complete",
        )
        assert result is None or isinstance(result, dict)

    def test_04_combine_in_progress(self, ttt_client):
        """Update recording: combine stage starting."""
        rec_id = TestRecordingPipelineWorkflow._recording_ids[0]
        result = ttt_client.update_recording_step(
            rec_id,
            step_id="combine",
            step_type="combine",
            label="Combine",
            status="running",
        )
        assert result is None or isinstance(result, dict)

    def test_05_combine_complete(self, ttt_client):
        """Update recording: combine complete."""
        rec_id = TestRecordingPipelineWorkflow._recording_ids[0]
        result = ttt_client.update_recording_step(
            rec_id,
            step_id="combine",
            step_type="combine",
            label="Combine",
            status="complete",
        )
        assert result is None or isinstance(result, dict)

    def test_06_trim_in_progress(self, ttt_client):
        """Update recording: trim stage starting."""
        rec_id = TestRecordingPipelineWorkflow._recording_ids[0]
        result = ttt_client.update_recording_step(
            rec_id,
            step_id="trim",
            step_type="trim",
            label="Trim",
            status="running",
        )
        assert result is None or isinstance(result, dict)

    def test_07_trim_complete(self, ttt_client):
        """Update recording: trim complete."""
        rec_id = TestRecordingPipelineWorkflow._recording_ids[0]
        result = ttt_client.update_recording_step(
            rec_id,
            step_id="trim",
            step_type="trim",
            label="Trim",
            status="complete",
        )
        assert result is None or isinstance(result, dict)

    def test_08_upload_in_progress(self, ttt_client):
        """Update recording: upload stage starting."""
        rec_id = TestRecordingPipelineWorkflow._recording_ids[0]
        result = ttt_client.update_recording_step(
            rec_id,
            step_id="upload",
            step_type="upload",
            label="YouTube Upload",
            status="running",
        )
        assert result is None or isinstance(result, dict)

    def test_09_upload_complete_with_youtube(self, ttt_client):
        """Update recording: upload complete with YouTube URL and video ID."""
        rec_id = TestRecordingPipelineWorkflow._recording_ids[0]
        result = ttt_client.update_recording_step(
            rec_id,
            step_id="upload",
            step_type="upload",
            label="YouTube Upload",
            status="complete",
            artifacts={
                "youtube_url": "https://youtube.com/watch?v=integ_test_123",
                "youtube_video_id": "integ_test_123",
            },
        )
        assert result is None or isinstance(result, dict)

    def test_10_get_high_water_mark(self, ttt_client):
        """High water mark reflects registered recordings."""
        result = ttt_client.get_high_water_mark(CAMERA_ID)
        # Returns an ISO datetime string or None
        assert result is None or isinstance(result, str)

    def test_11_recording_pipeline_failure(self, ttt_client):
        """Register a recording and report download failure with error message."""
        ts = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
        files = [
            {
                "file_name": f"integ_fail_{ts}.mp4",
                "file_group": f"integ-fail-{ts}",
                "file_size_bytes": 500000000,
                "recording_start": datetime.now(UTC).isoformat(),
                "recording_end": datetime.now(UTC).isoformat(),
            }
        ]
        registered = ttt_client.register_recordings(CAMERA_ID, TEAM_ID, files)
        assert isinstance(registered, list) and len(registered) >= 1
        fail_id = registered[0]["id"]
        TestRecordingPipelineWorkflow._fail_recording_id = fail_id

        result = ttt_client.update_recording_step(
            fail_id,
            step_id="download",
            step_type="download",
            label="Download",
            status="failed",
            error="Connection timeout: camera unreachable",
        )
        assert result is None or isinstance(result, dict)


class TestProcessingJobWorkflow:
    """TTT dispatches a job, soccer-cam claims and processes it."""

    _job_id = None
    _fail_job_id = None

    def test_01_get_pending_jobs(self, ttt_client):
        """Poll for pending processing jobs."""
        result = ttt_client.get_pending_jobs()
        assert isinstance(result, list)

    def test_02_create_and_claim_job(self, ttt_client):
        """Create a processing job via TTT API, then claim it."""
        # Create job via direct API call (the web UI path)
        result = ttt_client._request(
            "POST",
            f"{TTT_API_URL}/api/processing-jobs",
            json={
                "team_id": TEAM_ID,
                "game_session_id": GAME_SESSION_ID,
                "config": {"job_type": "clip_extraction", "test_run": True},
            },
        )
        assert isinstance(result, dict)
        assert "id" in result
        TestProcessingJobWorkflow._job_id = result["id"]

        # Claim it
        claim_result = ttt_client.claim_job(result["id"])
        assert claim_result is None or isinstance(claim_result, dict)

    def test_03_progress_downloading(self, ttt_client):
        """Update job progress: downloading stage."""
        job_id = TestProcessingJobWorkflow._job_id
        assert job_id is not None
        result = ttt_client.update_job_progress(
            job_id, "downloading", {"percent": 0, "message": "Starting download"}
        )
        # The step travels apart from the status: the job is running, on "downloading".
        assert result["status"] == "processing"
        assert result["current_step"] == "downloading"

    def test_04_progress_combining(self, ttt_client):
        """Update job progress: combining stage."""
        job_id = TestProcessingJobWorkflow._job_id
        result = ttt_client.update_job_progress(
            job_id, "combining", {"percent": 30, "message": "Merging video files"}
        )
        assert result is None or isinstance(result, dict)

    def test_05_progress_uploading(self, ttt_client):
        """Update job progress: uploading stage."""
        job_id = TestProcessingJobWorkflow._job_id
        result = ttt_client.update_job_progress(
            job_id, "uploading", {"percent": 70, "message": "Uploading to YouTube"}
        )
        assert (result["status"], result["current_step"]) == ("processing", "uploading")
        dashboard = ttt_client._request("GET", f"{TTT_API_URL}/api/service-dashboard")
        assert job_id in [j["id"] for j in dashboard["active_jobs"]]

    def test_06_complete_job(self, ttt_client):
        """Complete the job with a result."""
        job_id = TestProcessingJobWorkflow._job_id
        try:
            result = ttt_client.complete_job(
                job_id,
                {
                    "youtube_url": "https://youtube.com/watch?v=integ_job_test",
                    "duration_seconds": 5400,
                },
            )
            assert result is None or isinstance(result, dict)
        except TTTApiError as e:
            if e.status_code == 404:
                pytest.xfail(
                    "Job not found (possibly modified by concurrent test session)"
                )
            raise

    def test_07_create_and_fail_job(self, ttt_client):
        """Create a job, claim it, then fail it with an error."""
        result = ttt_client._request(
            "POST",
            f"{TTT_API_URL}/api/processing-jobs",
            json={
                "team_id": TEAM_ID,
                "game_session_id": GAME_SESSION_ID,
                "config": {"job_type": "video_combine", "test_run": True},
            },
        )
        assert "id" in result
        fail_job_id = result["id"]
        TestProcessingJobWorkflow._fail_job_id = fail_job_id

        ttt_client.claim_job(fail_job_id)
        fail_result = ttt_client.fail_job(
            fail_job_id, "Combined video not found at expected path"
        )
        assert fail_result is None or isinstance(fail_result, dict)


class TestClipRequestWorkflow:
    """Coach requests clip, soccer-cam picks it up and fulfills it."""

    _created_request_id = None

    def test_01_get_pending_clip_requests(self, ttt_client):
        """Poll for pending clip requests, verify seed request present."""
        result = ttt_client.get_pending_clip_requests()
        assert isinstance(result, list)
        # Seed data has a pending clip request
        request_ids = [r.get("id") for r in result]
        assert PENDING_CLIP_REQUEST_ID in request_ids

    def test_02_seed_request_has_segments(self, ttt_client):
        """Verify the pending clip request includes segment data."""
        result = ttt_client.get_pending_clip_requests()
        seed_request = next(
            (r for r in result if r.get("id") == PENDING_CLIP_REQUEST_ID), None
        )
        assert seed_request is not None
        segments = seed_request.get("segments", [])
        assert len(segments) == 2  # Seed has 2 segments

    def test_03_create_clip_request(self, ttt_client):
        """Create a new clip request via TTT API, delivered to YouTube: the
        Free delivery Soccer Cam fulfills. (Drive delivery of raw footage is
        Premium, needs a linked Drive and a destination folder, and is covered
        by TTT's own clip-request-delivery E2E.)"""
        result = ttt_client._request(
            "POST",
            f"{TTT_API_URL}/api/clip-requests",
            json={
                "game_session_id": GAME_SESSION_ID,
                "delivery_method": "youtube",
                "is_compilation": False,
                "notes": "Integration test clip request",
                "segments": [
                    {
                        "start_time": 60,
                        "end_time": 90,
                        "label": "Test segment",
                        "sort_order": 0,
                    }
                ],
            },
        )
        assert isinstance(result, dict)
        assert "id" in result
        TestClipRequestWorkflow._created_request_id = result["id"]

    def test_04_start_clip_request(self, ttt_client):
        """Mark the new clip request as in-progress."""
        req_id = TestClipRequestWorkflow._created_request_id
        assert req_id is not None
        result = ttt_client.start_clip_request(req_id)
        assert isinstance(result, dict)
        assert result.get("status") == "in_progress"

    def test_05_fulfill_clip_request(self, ttt_client):
        """Fulfill the clip request with a URL and notes."""
        req_id = TestClipRequestWorkflow._created_request_id
        result = ttt_client.fulfill_clip_request(
            req_id,
            "https://www.youtube.com/watch?v=integTestClip",
            "Integration test: 1 clip extracted",
        )
        assert isinstance(result, dict)
        assert result.get("status") == "fulfilled"


class TestCommandWorkflow:
    """Commands TTT queues for an install, and the ones it does not.

    Camera commands (restart, start/stop recording, delete old files) go from
    the camera manager's phone straight to the camera; TTT refuses to queue
    them (decided 2026-11-28, TTT T3.43). The one command TTT queues is
    skip_download: an install reports downloads that keep failing, a camera
    manager gives up on one, and TTT addresses a skip_download command to the
    install that reported it, handed out at its check-in.
    """

    _machine_id = None
    _command_id = None
    _file_name = None

    def test_01_camera_commands_are_not_queued(self, ttt_client):
        """A camera restart is refused: it is not sent through TTT."""
        with pytest.raises(TTTApiError) as refused:
            ttt_client._request(
                "POST",
                f"{TTT_API_URL}/api/cameras/commands",
                json={
                    "camera_id": CAMERA_ID,
                    "command_type": "restart",
                    "parameters": {"reason": "integration test"},
                },
            )
        assert refused.value.status_code == 400
        assert "not sent through Team Tech Tools" in str(refused.value)

    def test_02_skip_of_a_stuck_download_is_queued_for_its_install(self, ttt_client):
        """The install reports a stuck download; skipping it queues a
        skip_download command addressed to that install."""
        machine_id = str(uuid.uuid4())
        ttt_client.register_device(machine_id, "integ-test-skip", [])
        file_name = f"integ_{uuid.uuid4().hex[:8]}.dav"
        reported = ttt_client.report_stuck_downloads(
            machine_id,
            [
                {
                    "camera_id": CAMERA_ID,
                    "group_dir": "2026.12.05-10.00.00",
                    "file_name": file_name,
                    "recorded_at": datetime.now(UTC).isoformat(),
                    "failed_attempts": 3,
                    "error_message": "integration test: download keeps failing",
                    "last_failed_at": datetime.now(UTC).isoformat(),
                }
            ],
        )
        assert reported["count"] == 1
        stuck = ttt_client._request(
            "GET", f"{TTT_API_URL}/api/cameras/{CAMERA_ID}/stuck-downloads"
        )
        (row,) = [d for d in stuck if d.get("file_name") == file_name]
        cmd = ttt_client._request(
            "POST",
            f"{TTT_API_URL}/api/cameras/{CAMERA_ID}/stuck-downloads/{row['id']}/skip",
            json={"reason": "integration test"},
        )
        assert cmd["command_type"] == "skip_download"
        assert cmd["parameters"]["machine_id"] == machine_id
        assert cmd["parameters"]["file_name"] == file_name
        TestCommandWorkflow._machine_id = machine_id
        TestCommandWorkflow._command_id = cmd["id"]
        TestCommandWorkflow._file_name = file_name

    def test_03_check_in_hands_out_the_command(self, ttt_client):
        """The install's next check-in carries the skip."""
        if not SYNC_CHECK_IN_URL:
            pytest.skip("TTT_SYNC_CHECK_IN_URL not set")
        machine_id = TestCommandWorkflow._machine_id
        assert machine_id is not None, "No skip queued in the previous test"
        reply = check_in_now(
            ttt_client,
            {
                "p_machine_id": machine_id,
                "p_next_check_in_seconds": 120,
                "p_cameras": [{"camera_id": CAMERA_ID}],
            },
        )
        cmd_ids = [c.get("id") for c in reply.get("commands", [])]
        assert TestCommandWorkflow._command_id in cmd_ids

    def test_04_acknowledge_command(self, ttt_client):
        """Acknowledge receipt of the command."""
        cmd_id = TestCommandWorkflow._command_id
        assert cmd_id is not None, "No skip queued"
        result = ttt_client.acknowledge_command(cmd_id)
        assert result is None or isinstance(result, dict)

    def test_05_complete_command(self, ttt_client):
        """Complete the command with a success result."""
        cmd_id = TestCommandWorkflow._command_id
        assert cmd_id is not None, "No skip queued"
        result = ttt_client.complete_command(
            cmd_id, {"success": True, "message": "Download skipped"}
        )
        assert result is None or isinstance(result, dict)
        # The install's next report no longer lists the skipped file: TTT drops its row.
        cleared = ttt_client.report_stuck_downloads(TestCommandWorkflow._machine_id, [])
        assert cleared["count"] == 0


class TestErrorDisplayWorkflows:
    """Verify errors flow from soccer-cam to TTT alerts and dashboard."""

    _error_service_id = None
    _error_job_id = None

    def test_01_recording_failure_creates_alert(self, ttt_client):
        """Pipeline failure triggers a recording_failed alert in TTT."""
        # Register a recording and fail it
        ts = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
        files = [
            {
                "file_name": f"alert_test_{ts}.mp4",
                "file_group": f"alert-test-{ts}",
                "file_size_bytes": 100000,
                "recording_start": datetime.now(UTC).isoformat(),
                "recording_end": datetime.now(UTC).isoformat(),
            }
        ]
        registered = ttt_client.register_recordings(CAMERA_ID, TEAM_ID, files)
        rec_id = registered[0]["id"]

        # Fail the recording at download stage
        ttt_client.update_recording_step(
            rec_id,
            step_id="download",
            step_type="download",
            label="Download",
            status="failed",
            error="Integration test: camera connection lost",
        )

        # Check that an alert was created
        alerts = ttt_client._request(
            "GET",
            f"{TTT_API_URL}/api/camera-alerts",
            params={"limit": "10"},
        )
        assert isinstance(alerts, list)
        failure_alerts = [
            a for a in alerts if a.get("alert_type") == "recording_failed"
        ]
        assert len(failure_alerts) > 0, "Expected recording_failed alert"
        assert failure_alerts[0].get("severity") == "error"

    def test_02_disk_space_alert(self, ttt_client):
        """A check-in reporting low disk raises a storage_low alert."""
        if not SYNC_CHECK_IN_URL:
            pytest.skip("TTT_SYNC_CHECK_IN_URL not set")
        machine = f"disk-alert-test-{uuid.uuid4().hex[:8]}"
        svc = ttt_client.register_service(machine, {"ffmpeg": True})
        TestErrorDisplayWorkflows._error_service_id = svc["id"]
        machine_id = str(uuid.uuid4())
        ttt_client.register_device(machine_id, machine, [])
        check_in_now(
            ttt_client,
            {
                "p_machine_id": machine_id,
                "p_service_id": svc["id"],
                "p_next_check_in_seconds": 120,
                "p_health": {
                    "cpu_usage_percent": 10.0,
                    "disk_free_gb": 3.5,  # Below 10 GB threshold
                    "last_error": "[download] connection timeout",
                    "error_count_24h": 3,
                    "version": "test",
                },
            },
        )

        alerts = ttt_client._request(
            "GET",
            f"{TTT_API_URL}/api/camera-alerts",
            params={"limit": "10"},
        )
        storage_alerts = [a for a in alerts if a.get("alert_type") == "storage_low"]
        assert len(storage_alerts) > 0, "Expected storage_low alert"
        assert storage_alerts[0].get("severity") == "warning"

    def test_03_job_failure_in_error_log(self, ttt_client):
        """Failed processing job appears when listing jobs with error status."""
        # Create and fail a job
        job = ttt_client._request(
            "POST",
            f"{TTT_API_URL}/api/processing-jobs",
            json={
                "team_id": TEAM_ID,
                "game_session_id": GAME_SESSION_ID,
                "config": {"job_type": "test_error_log"},
            },
        )
        job_id = job["id"]
        TestErrorDisplayWorkflows._error_job_id = job_id
        ttt_client.claim_job(job_id)
        ttt_client.fail_job(
            job_id, "Integration test: deliberate failure for error log"
        )

        # Verify failed job is visible when listing by status
        jobs = ttt_client._request(
            "GET",
            f"{TTT_API_URL}/api/processing-jobs",
            params={"status": "error"},
        )
        assert isinstance(jobs, list)
        our_job = [j for j in jobs if j.get("id") == job_id]
        assert len(our_job) == 1, f"Expected job {job_id} in error-status list"
        assert our_job[0].get("status") == "error"
        assert "deliberate failure" in (our_job[0].get("error") or "")

    def test_04_check_in_error_metrics_on_dashboard(self, ttt_client):
        """Error metrics from the check-in show on the service dashboard."""
        if TestErrorDisplayWorkflows._error_service_id is None:
            pytest.skip("No service checked in for this test")
        dashboard = ttt_client._request("GET", f"{TTT_API_URL}/api/service-dashboard")
        assert isinstance(dashboard, dict)
        svc = dashboard.get("service")
        if svc:
            assert svc.get("error_count_24h") == 3
            assert "[download]" in (svc.get("last_error") or "")

    def test_06_mark_alert_as_read(self, ttt_client):
        """Mark an alert as read and verify unread count decreases."""
        # Get unread count
        count_resp = ttt_client._request(
            "GET", f"{TTT_API_URL}/api/camera-alerts/count"
        )
        if isinstance(count_resp, dict):
            initial_count = count_resp.get("count", 0)
        else:
            initial_count = 0

        if initial_count == 0:
            pytest.skip("No unread alerts to test with")

        # Get first unread alert
        alerts = ttt_client._request(
            "GET",
            f"{TTT_API_URL}/api/camera-alerts",
            params={"unread_only": "true", "limit": "1"},
        )
        if not alerts:
            pytest.skip("No unread alerts")

        alert_id = alerts[0]["id"]
        ttt_client._request("PATCH", f"{TTT_API_URL}/api/camera-alerts/{alert_id}/read")

        # Verify count decreased
        new_count_resp = ttt_client._request(
            "GET", f"{TTT_API_URL}/api/camera-alerts/count"
        )
        if isinstance(new_count_resp, dict):
            new_count = new_count_resp.get("count", 0)
            assert new_count < initial_count


class TestMonitoring:
    """Ongoing monitoring: config sync."""

    def test_02_push_camera_config(self, ttt_client):
        """Push local camera config to TTT for backup."""
        config_data = {
            "recording_config": {"resolution": "4K", "pre_record_minutes": 15},
            "storage_config": {"download_path": "C:/recordings", "min_free_gb": 10},
        }
        result = ttt_client.push_camera_config(CAMERA_ID, config_data)
        assert result is None or isinstance(result, dict)


# ===================================================================
# Section B: Schedule, Game, and Content Tests
# ===================================================================


class TestScheduleAndGames:
    """Schedule sync and game matching."""

    def test_get_schedule(self, ttt_client):
        """Get schedule for team."""
        result = ttt_client.get_schedule(TEAM_ID)
        assert isinstance(result, list)

    def test_get_schedule_with_dates(self, ttt_client):
        """Filter schedule by date range."""
        result = ttt_client.get_schedule(TEAM_ID, "2025-01-01", "2027-12-31")
        assert isinstance(result, list)

    def test_get_roster(self, ttt_client):
        """Get team roster.

        Post-PR #126 contract: player_id is the stable identity and
        full_name is the display name; user_id is optional (None for
        accountless youth players).
        """
        result = ttt_client.get_roster(TEAM_ID)
        assert isinstance(result, list)
        for entry in result:
            assert "player_id" in entry
            assert "full_name" in entry
            # user_id may be absent/None; must not be assumed present.
            assert entry.get("user_id") is None or isinstance(entry["user_id"], str)

    def test_auto_match_video_no_match(self, ttt_client):
        """Auto-match with time far from any game returns no match."""
        result = ttt_client.auto_match_video(
            TEAM_ID,
            "https://youtube.com/watch?v=no_match_test",
            "2020-01-01T03:00:00Z",  # Far from any game
        )
        assert isinstance(result, dict)
        assert "matched" in result


class TestGameSessionManagement:
    """Game session CRUD."""

    _session_id = None

    def test_01_create_game_session(self, ttt_client):
        """Create a game session with unique recording_group_dir."""
        ts = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
        result = ttt_client.create_game_session(
            TEAM_ID,
            f"/recordings/integ-test-{ts}",
            "2026-04-01",
            "Test Opponents FC",
            status="processing",  # Valid: clips_ready|complete|live|processing
        )
        assert isinstance(result, dict)
        assert "id" in result
        TestGameSessionManagement._session_id = result["id"]

    def test_02_get_game_sessions(self, ttt_client):
        """List game sessions for team, verify created session present."""
        result = ttt_client.get_game_sessions(TEAM_ID)
        assert isinstance(result, list)
        session_ids = [s.get("id") for s in result]
        assert TestGameSessionManagement._session_id in session_ids

    def test_03_update_game_session(self, ttt_client):
        """Update game session status and opponent."""
        sid = TestGameSessionManagement._session_id
        result = ttt_client.update_game_session(
            sid, status="complete", opponent_name="Updated Opponents FC"
        )
        assert isinstance(result, dict)


class TestMomentTagsAndClips:
    """Moment tag offset calculation and clip creation."""

    _clip_id = None

    def test_01_get_pending_moment_tags(self, ttt_client):
        """Get moment tags needing offset calculation."""
        result = ttt_client.get_pending_moment_tags(GAME_SESSION_ID)
        assert isinstance(result, list)

    def test_02_update_moment_tag_offset(self, ttt_client):
        """Set video_offset_seconds on a moment tag."""
        result = ttt_client.update_moment_tag(
            MOMENT_TAG_1_ID,
            video_offset_seconds=125.5,
            trimmed_offset_seconds=25.5,
        )
        assert isinstance(result, dict)

    def test_03_create_moment_clip(self, ttt_client, premium_team):
        """Create a clip record for a moment tag (moment clips are Premium on
        the team)."""
        result = ttt_client.create_moment_clip(
            MOMENT_TAG_1_ID, GAME_SESSION_ID, 110.0, 140.0, 30.0
        )
        assert isinstance(result, dict)
        assert "id" in result
        TestMomentTagsAndClips._clip_id = result["id"]

    def test_04_update_moment_clip(self, ttt_client, premium_team):
        """Update clip status to ready."""
        clip_id = TestMomentTagsAndClips._clip_id
        assert clip_id is not None, "Clip not created in previous test"
        result = ttt_client.update_moment_clip(
            clip_id, status="ready", file_path="/clips/test_clip.mp4"
        )
        assert isinstance(result, dict)


class TestTimeSyncAndReconcile:
    """Time sync anchor detection and reconciliation."""

    def test_get_sync_anchors(self, ttt_client):
        """Get sync anchors for a game session."""
        result = ttt_client.get_sync_anchors(GAME_SESSION_ID)
        assert isinstance(result, list)

    def test_reconcile_game_session(self, ttt_client):
        """Trigger time sync reconciliation."""
        result = ttt_client.reconcile_game_session(GAME_SESSION_ID)
        assert isinstance(result, dict)


# ===================================================================
# Section C: Standalone Operation & Graceful Degradation
# (These tests run ALWAYS -- no TTT backend required)
# ===================================================================


class TestStandaloneOperation:
    """Soccer-cam pipeline works fully without TTT enabled."""

    def test_device_link_is_null_without_ttt(self):
        """TTT off -> the device link is the Null implementation."""
        from types import SimpleNamespace

        from video_grouper.integrations import build_integrations
        from video_grouper.integrations.device_link.sources.null import (
            NullDeviceLink,
        )

        integrations = build_integrations(
            SimpleNamespace(ttt=SimpleNamespace(enabled=False)), "."
        )
        assert isinstance(integrations.device_link, NullDeviceLink)

    @pytest.mark.asyncio
    async def test_null_device_link_sends_nothing(self):
        """Every device-link verb is a no-op; the reply says nothing."""
        from video_grouper.integrations.device_link import CheckInReply
        from video_grouper.integrations.device_link.sources.null import (
            NullDeviceLink,
        )

        link = NullDeviceLink()
        await link.register({"ffmpeg": True})
        assert link.can_check_in is False
        assert await link.check_in(120) == CheckInReply()
        await link.acknowledge_command("cmd-1")
        await link.complete_command("cmd-1", {"success": True})

    def test_camera_poller_defaults_to_every_camera_enabled(self, tmp_path):
        """Unwired, a CameraPoller polls every camera (no device link)."""
        from video_grouper.task_processors.camera_poller import CameraPoller

        poller = CameraPoller(
            storage_path=str(tmp_path),
            config=MagicMock(),
            camera=MagicMock(),
            download_processor=MagicMock(),
        )
        assert poller.is_camera_enabled("any-camera") is True

    @pytest.mark.asyncio
    async def test_job_processor_skips_when_not_authenticated(self):
        """TTTPoller.discover_work() does nothing when not authenticated."""
        from video_grouper.integrations.work.sources.ttt import TTTWorkSource
        from video_grouper.task_processors.ttt_job_processor import TTTJobProcessor
        from video_grouper.task_processors.ttt_poller import TTTPoller

        mock_client = MagicMock()
        mock_client.ensure_signed_in.return_value = False
        mock_client.get_pending_jobs = MagicMock()

        config = MagicMock()
        config.ttt.enabled = True
        config.ttt.job_polling_enabled = True
        config.ttt.machine_name = "test"
        config.cameras = [MagicMock(type="dahua", device_ip="1.2.3.4")]
        config.pipeline.is_active.return_value = False

        work = TTTWorkSource(mock_client, config.ttt)
        processor = TTTJobProcessor(
            storage_path=tempfile.mkdtemp(),
            config=config,
            work=work,
        )
        poller = TTTPoller(
            storage_path=tempfile.mkdtemp(),
            config=config,
            ttt_client=mock_client,
            work=work,
            ttt_job_processor=processor,
        )
        await poller.discover_work()
        mock_client.get_pending_jobs.assert_not_called()

    @pytest.mark.asyncio
    async def test_step_report_noop_when_recording_not_registered(self, tmp_path):
        """No TTT recording id in state.json -> the TTT sink sends nothing.
        (Recording reports moved from TTTReporter to the recordings port.)"""
        from video_grouper.integrations.recordings import StepReport
        from video_grouper.integrations.recordings.sources.ttt import (
            TTTRecordingSink,
        )

        client = MagicMock()
        client.ensure_signed_in.return_value = True
        (tmp_path / "state.json").write_text('{"status": "downloaded", "files": {}}')
        await TTTRecordingSink(client, "test-cam").progress(
            str(tmp_path), StepReport("download", "download", "Download", "complete")
        )
        client.update_recording_step.assert_not_called()


class TestGracefulDegradation:
    """TTT enabled but unreachable -- pipeline continues working."""

    def _failing_client(self):
        """A signed-in TTT client that errors on every method."""
        client = MagicMock()
        client.ensure_signed_in.return_value = True
        client.has_session.return_value = True
        client.has_sync.return_value = True
        for method_name in [
            "register_service",
            "register_device",
            "check_in",
            "acknowledge_command",
            "complete_command",
            "register_recordings",
            "update_recording_step",
            "get_high_water_mark",
            "get_team_assignments",
        ]:
            getattr(client, method_name).side_effect = Exception("Network unreachable")
        return client

    def _failing_link(self):
        from types import SimpleNamespace

        from video_grouper.integrations.device_link.sources.ttt import (
            TTTDeviceLink,
        )

        return TTTDeviceLink(
            self._failing_client(),
            SimpleNamespace(camera_id="test-camera", machine_name="test"),
            machine_id="machine-1",
        )

    def _failing_sink(self):
        from video_grouper.integrations.recordings.sources.ttt import (
            TTTRecordingSink,
        )

        return TTTRecordingSink(self._failing_client(), "test-camera")

    @pytest.mark.asyncio
    async def test_recording_found_survives_network_error(self):
        """Registering recordings with an unreachable TTT doesn't raise."""
        mock_file = MagicMock()
        mock_file.file_path = "test.mp4"
        mock_file.start_time = datetime(2026, 3, 1)
        mock_file.end_time = datetime(2026, 3, 1)
        mock_file.metadata = {}
        await self._failing_sink().recording_found("/storage/test", [mock_file])

    @pytest.mark.asyncio
    async def test_step_report_survives_error(self):
        """A step report with an unreachable TTT silently logs."""
        from video_grouper.integrations.recordings import StepReport

        await self._failing_sink().progress(
            "/storage/test", StepReport("download", "download", "Download", "failed")
        )  # Should not raise

    @pytest.mark.asyncio
    async def test_register_survives_error(self):
        """Service registration with an unreachable TTT doesn't raise."""
        await self._failing_link().register({"ffmpeg": True})

    @pytest.mark.asyncio
    async def test_check_in_survives_error(self):
        """A check-in with an unreachable TTT doesn't raise and says
        nothing: camera state unknown, no commands."""
        from video_grouper.integrations.device_link import CheckInReply

        assert await self._failing_link().check_in(120) == CheckInReply()

    @pytest.mark.asyncio
    async def test_command_reports_survive_error(self):
        """Acknowledging / completing a command with TTT unreachable doesn't
        raise."""
        link = self._failing_link()
        await link.acknowledge_command("cmd-1")
        await link.complete_command("cmd-1", {"success": True, "message": "ok"})

    @pytest.mark.asyncio
    async def test_job_processor_survives_api_error(self):
        """TTTPoller.discover_work() handles API errors gracefully."""
        from video_grouper.integrations.work.sources.ttt import TTTWorkSource
        from video_grouper.task_processors.ttt_job_processor import TTTJobProcessor
        from video_grouper.task_processors.ttt_poller import TTTPoller

        mock_client = MagicMock()
        mock_client.ensure_signed_in.return_value = True
        mock_client.register_service = MagicMock(return_value={"id": "svc-1"})
        mock_client.get_pending_jobs.side_effect = Exception("Network error")

        config = MagicMock()
        config.ttt.enabled = True
        config.ttt.job_polling_enabled = True
        config.ttt.machine_name = "test"
        config.cameras = [MagicMock(type="dahua", device_ip="1.2.3.4")]
        config.pipeline.is_active.return_value = False

        work = TTTWorkSource(mock_client, config.ttt)
        processor = TTTJobProcessor(
            storage_path=tempfile.mkdtemp(),
            config=config,
            work=work,
        )
        poller = TTTPoller(
            storage_path=tempfile.mkdtemp(),
            config=config,
            ttt_client=mock_client,
            work=work,
            ttt_job_processor=processor,
        )
        # Should not raise
        await poller.discover_work()


class TestIntegrationValueAdd:
    """Demonstrate what TTT integration enables beyond standalone operation."""

    def test_remote_visibility_recordings_tracked(self, ttt_client):
        """Registered recordings are visible via the camera-recordings API."""
        result = ttt_client._request(
            "GET",
            f"{TTT_API_URL}/api/camera-recordings",
            params={"team_id": TEAM_ID},
        )
        assert isinstance(result, list)
        assert len(result) > 0  # Seed + test recordings exist

    def test_remote_visibility_service_dashboard(self, ttt_client):
        """Service dashboard shows registered services and metrics."""
        result = ttt_client._request("GET", f"{TTT_API_URL}/api/service-dashboard")
        assert isinstance(result, dict)
        # Dashboard should have service info from our check-ins
        assert "service" in result or "active_jobs" in result

    def test_config_backup_and_restore(self, ttt_client):
        """Save device config, then retrieve it (simulating new device restore)."""
        # Save
        config_data = {
            "camera_ip": "10.0.0.50",
            "ntfy_topic": "restore-test",
            "youtube_configured": False,
        }
        ttt_client.save_device_config(config_data)

        # Simulate new device: retrieve the config
        retrieved = ttt_client.get_device_config()
        assert retrieved is not None
        assert retrieved.get("camera_ip") == "10.0.0.50"
        assert retrieved.get("ntfy_topic") == "restore-test"


# ===================================================================
# Section D: Auth Edge Cases
# ===================================================================


class TestAuthEdgeCases:
    """Authentication edge cases."""

    def test_unauthenticated_call_raises(self, ttt_backend_available, tmp_path):
        """API call without login raises TTTApiError."""
        client = TTTApiClient(
            api_base_url=TTT_API_URL,
            storage_path=str(tmp_path),
        )
        with pytest.raises(TTTApiError, match="Not signed in"):
            client.get_team_assignments()

    def test_refresh_token_after_login(self, ttt_backend_available, tmp_path):
        """Token refresh succeeds after login."""
        client = TTTApiClient(
            api_base_url=TTT_API_URL,
            storage_path=str(tmp_path),
        )
        seed_session(client)
        assert client.is_authenticated()
        client._expires_at = 0  # expired: the next sign-in check renews it
        assert client.ensure_signed_in() is True
        assert client.is_authenticated()

    def test_token_persistence_and_reload(self, ttt_backend_available, tmp_path):
        """Tokens persist to disk and can be loaded by a new client."""
        storage = str(tmp_path)
        client1 = TTTApiClient(
            api_base_url=TTT_API_URL,
            storage_path=storage,
        )
        seed_session(client1)
        assert client1.is_authenticated()

        # New client pointed at same storage should load tokens
        client2 = TTTApiClient(
            api_base_url=TTT_API_URL,
            storage_path=storage,
        )
        assert client2.is_authenticated()


class TestCapabilities:
    """Feature flags and plugins."""

    def test_get_capabilities(self, ttt_client):
        """Get feature flags for the current user."""
        result = ttt_client.get_capabilities()
        assert isinstance(result, dict | list)

    def test_get_available_plugins(self, ttt_client):
        """Get list of available plugins."""
        result = ttt_client.get_available_plugins()
        assert isinstance(result, list)
