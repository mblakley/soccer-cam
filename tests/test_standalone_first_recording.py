"""A standalone install (no Team Tech Tools, no scheduled game) gets its first
recording through: it uploads without a playlist, Status says what each
recording is doing in words, a test with no game can be processed from the
dashboard, and Settings offers visibility as a choice. YouTube is simulated.
"""

from __future__ import annotations

import configparser
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from video_grouper.integrations.recordings.fake import FakeRecordingSink
from video_grouper.models import DirectoryState, RecordingFile
from video_grouper.models.match_info import fill_test_match_info
from video_grouper.task_processors.tasks.upload.youtube_upload_task import (
    PLAYLIST_QUESTION_WAIT,
    YoutubeUploadTask,
    playlist_question_open,
)
from video_grouper.task_processors.upload_processor import UploadProcessor
from video_grouper.utils.config import (
    Config,
    StorageConfig,
    TTTConfig,
    YouTubeConfig,
    save_config,
)
from video_grouper.utils.youtube_upload import VideoAvailability
from video_grouper.web.auth_server import create_app
from video_grouper.web.setup.getting_started import render_getting_started

GROUP = "2026.07.11-10.56.44"
LOCAL = "http://localhost:8765"


@pytest.fixture(autouse=True)
def mock_file_system():
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    yield None


# ---------------------------------------------------------------------------
# Uploading without a playlist
# ---------------------------------------------------------------------------


async def _group(tmp_path: Path) -> Path:
    group = tmp_path / GROUP
    videos = group / "2026.07.11 - Camera Test vs Practice (Home)"
    videos.mkdir(parents=True)
    (videos / "g-raw.mp4").write_bytes(b"x" * 16)
    (videos / "g.mp4").write_bytes(b"x" * 16)
    (group / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Camera Test\nopponent_team_name = Practice\n"
        "location = Home\nstart_time_offset = 00:00\ntotal_duration = \n",
        encoding="utf-8",
    )
    (tmp_path / "client_secret.json").write_text("{}", encoding="utf-8")
    state = DirectoryState(str(group), str(tmp_path))
    start = datetime(2026, 7, 11, 10, 56, 44)
    file = RecordingFile(start, start + timedelta(minutes=5), "camera.mp4")
    await state.add_file(file.file_path, file)
    await state.update_group_status("pipeline_complete")
    return group


async def _upload(tmp_path: Path, group: Path, ntfy=None):
    config = MagicMock()
    config.youtube = YouTubeConfig(enabled=True)
    processor = UploadProcessor(str(tmp_path), config, ntfy_service=ntfy)
    processor.recordings = FakeRecordingSink()
    uploads: list[tuple[str, str | None]] = []

    def upload_video(path, title, description, playlist_id=None, **_):
        uploads.append((os.path.basename(path), playlist_id))
        return "yt-" + os.path.basename(path)

    youtube = SimpleNamespace(
        upload_video=upload_video,
        check_availability=lambda vid: VideoAvailability("ready"),
        get_or_create_playlist=lambda *a, **k: "PL",
    )
    with (
        patch(
            "video_grouper.utils.youtube_upload.get_youtube_paths",
            return_value=(str(tmp_path / "client_secret.json"), str(tmp_path / "t")),
        ),
        patch(
            "video_grouper.utils.youtube_upload.ensure_valid_token",
            return_value=(True, "ok"),
        ),
        patch(
            "video_grouper.utils.youtube_upload.YouTubeUploader", return_value=youtube
        ),
    ):
        await processor.process_item(YoutubeUploadTask(group_dir=group.name))
    return uploads


@pytest.mark.asyncio
async def test_no_playlist_and_nobody_to_ask_uploads_without_one(tmp_path):
    group = await _group(tmp_path)
    uploads = await _upload(tmp_path, group)
    assert sorted(uploads) == [("g-raw.mp4", None), ("g.mp4", None)]
    assert DirectoryState(str(group), str(tmp_path)).status == "complete"


class _Ntfy:
    """A phone question about the playlist, sent at *sent* (None: none)."""

    enabled = True

    def __init__(self, sent: datetime | None):
        self.sent = sent
        self.request_playlist_name = AsyncMock(return_value=True)
        self.send_notification = AsyncMock(return_value=True)

    def is_waiting_for_input(self, group_dir):
        return self.sent is not None

    def waiting_since(self, group_dir, task_type):
        return self.sent if task_type == "playlist_name" else None


@pytest.mark.asyncio
async def test_an_open_playlist_question_holds_the_upload(tmp_path):
    group = await _group(tmp_path)
    assert await _upload(tmp_path, group, ntfy=_Ntfy(datetime.now())) == []


@pytest.mark.asyncio
async def test_an_unanswered_question_stops_holding_it_after_a_day(tmp_path):
    group = await _group(tmp_path)
    old = datetime.now() - PLAYLIST_QUESTION_WAIT - timedelta(minutes=1)
    uploads = await _upload(tmp_path, group, ntfy=_Ntfy(old))
    assert sorted(uploads) == [("g-raw.mp4", None), ("g.mp4", None)]


def test_playlist_question_open_needs_a_recent_playlist_question():
    assert not playlist_question_open(None, GROUP)
    assert not playlist_question_open(MagicMock(spec=[]), GROUP)
    assert playlist_question_open(_Ntfy(datetime.now()), GROUP)
    assert not playlist_question_open(_Ntfy(None), GROUP)


def test_the_ntfy_service_reports_when_its_playlist_question_was_sent(tmp_path):
    from video_grouper.task_processors.services.ntfy_service import NtfyService

    service = NtfyService.__new__(NtfyService)
    service._pending_tasks = {}
    service._save_state = lambda: None  # type: ignore[method-assign]
    service._response_handlers = {}
    service._unmatched_responses = []
    with patch.object(NtfyService, "_save_state", lambda self: None):
        service.mark_waiting_for_input(GROUP, "playlist_name", {"team_name": "T"})
    sent = service.waiting_since(GROUP, "playlist_name")
    assert isinstance(sent, datetime)
    assert service.waiting_since(GROUP, "team_info") is None


# ---------------------------------------------------------------------------
# Status and Settings
# ---------------------------------------------------------------------------


def _app(tmp_path: Path, resume=None) -> TestClient:
    path = tmp_path / "config.ini"
    config = Config(storage=StorageConfig(path=str(tmp_path)))
    config.setup.onboarding_completed = True
    save_config(config, path)
    app = create_app(
        TTTConfig(), str(tmp_path), config_path=path, resume_recording=resume
    )
    return TestClient(app, base_url=LOCAL)


def _state(tmp_path: Path, status: str, name: str = GROUP) -> Path:
    group = tmp_path / name
    group.mkdir(exist_ok=True)
    (group / "state.json").write_text(json.dumps({"status": status, "files": {}}))
    return group


@pytest.mark.parametrize(
    ("status", "label"),
    [
        ("ball_tracking_complete", "Saved on this computer"),  # uploads are off
        ("pipeline_failed", "Processing failed"),
        ("combined", "Waiting for game details"),
        ("complete", "Uploaded"),
    ],
)
def test_status_names_each_state_in_words(tmp_path, status, label):
    _state(tmp_path, status)
    with _app(tmp_path) as client:
        page = client.get("/").text
    assert f'<span title="{status}">{label}</span>' in page


def test_a_recording_with_its_details_does_not_say_it_waits_for_them(tmp_path):
    group = _state(tmp_path, "combined")
    fill_test_match_info(str(group), str(tmp_path))
    with _app(tmp_path) as client:
        page = client.get("/").text
    assert "Waiting for game details" not in page
    assert page.count("Working on it") == 2  # Games, and the table under Advanced


def test_settings_offer_visibility_as_a_choice(tmp_path):
    with _app(tmp_path) as client:
        page = client.get("/config").text
    for field in ("privacy_status", "team_game_privacy"):
        assert f'<select id="YOUTUBE.{field}" name="YOUTUBE.{field}">' in page
    assert '<option value="unlisted" selected>' in page
    assert '<option value="private" selected>' in page


# ---------------------------------------------------------------------------
# Processing a test with no scheduled game
# ---------------------------------------------------------------------------


def test_a_recording_without_game_details_offers_process_as_a_test(tmp_path):
    _state(tmp_path, "combined")
    with _app(tmp_path) as client:
        page = client.get("/").text
    assert f'action="/recordings/{GROUP}/test-recording"' in page


def test_process_as_a_test_fills_the_details_and_resumes(tmp_path):
    group = _state(tmp_path, "combined")
    resume = AsyncMock()
    with _app(tmp_path, resume) as client:
        response = client.post(
            f"/recordings/{GROUP}/test-recording",
            headers={"origin": LOCAL},
            follow_redirects=False,
        )
        assert response.status_code == 303
        assert "test-recording" not in client.get("/").text
    resume.assert_awaited_once_with(str(group.resolve()))
    parser = configparser.ConfigParser()
    parser.read(group / "match_info.ini", encoding="utf-8")
    assert dict(parser["MATCH"]) == {
        "my_team_name": "Camera Test",
        "opponent_team_name": "Practice",
        "location": "Home",
        "start_time_offset": "00:00",
        "entered": "true",
    }


def test_process_as_a_test_keeps_details_already_set(tmp_path):
    group = _state(tmp_path, "combined")
    (group / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Flash\nopponent_team_name = Unknown\n"
        "start_time_offset = 05:00\nttt_game_id = g-1\n",
        encoding="utf-8",
    )
    fill_test_match_info(str(group), str(tmp_path))
    parser = configparser.ConfigParser()
    parser.read(group / "match_info.ini", encoding="utf-8")
    match = parser["MATCH"]
    assert match["my_team_name"] == "Flash"
    assert match["opponent_team_name"] == "Practice"
    assert match["start_time_offset"] == "05:00"
    assert match["ttt_game_id"] == "g-1"


@pytest.mark.parametrize("status", ["trimmed", "pipeline_complete", "pending"])
def test_process_as_a_test_refuses_other_recordings(tmp_path, status):
    group = _state(tmp_path, status)
    with _app(tmp_path) as client:
        response = client.post(
            f"/recordings/{GROUP}/test-recording", headers={"origin": LOCAL}
        )
    assert response.status_code == 409
    assert not (group / "match_info.ini").exists()


def test_process_as_a_test_rejects_a_bad_name(tmp_path):
    with _app(tmp_path) as client:
        response = client.post(
            "/recordings/..%2F..%2Fetc/test-recording", headers={"origin": LOCAL}
        )
    assert response.status_code in (400, 404)


def test_the_guide_names_both_files_and_the_test_button(tmp_path):
    config = Config(storage=StorageConfig(path=str(tmp_path)))
    page = render_getting_started(config)
    assert "-raw.mp4" in page and "Full field" in page
    assert "Process as a test" in page
    assert "match_info.ini" not in page


def test_process_as_a_test_refuses_a_recording_with_details(tmp_path):
    group = _state(tmp_path, "combined")
    (group / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Flash\nopponent_team_name = Opp\n"
        "location = Away\nstart_time_offset = 05:00\n",
        encoding="utf-8",
    )
    with _app(tmp_path) as client:
        response = client.post(
            f"/recordings/{GROUP}/test-recording", headers={"origin": LOCAL}
        )
    assert response.status_code == 409
    assert "Flash" in (group / "match_info.ini").read_text(encoding="utf-8")


def test_process_as_a_test_explains_an_unreadable_match_info(tmp_path):
    group = _state(tmp_path, "combined")
    (group / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = A\n[MATCH]\nlocation = B\n", encoding="utf-8"
    )
    with _app(tmp_path) as client:
        response = client.post(
            f"/recordings/{GROUP}/test-recording", headers={"origin": LOCAL}
        )
    assert response.status_code == 422
    assert "match_info.ini" in response.text
