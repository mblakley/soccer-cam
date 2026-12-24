"""Full-game videos of a recording linked to a team game are shared with the team.

A recording linked to a scheduled game of the install's team uploads both
views with ``[YOUTUBE] team_game_privacy`` (Unlisted by default), so teammates
can play them from the game page. Everything else keeps ``privacy_status``.
Upgraded installs that already share with a team get the new default once,
with a notice. YouTube is simulated; nothing here calls Google or TTT.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from video_grouper.integrations.recordings.fake import FakeRecordingSink
from video_grouper.integrations.recordings.sources.ttt import TTTRecordingSink
from video_grouper.models import DirectoryState, RecordingFile
from video_grouper.task_processors.tasks.upload.youtube_upload_task import (
    YoutubeUploadTask,
    upload_privacy,
)
from video_grouper.task_processors.upload_processor import UploadProcessor
from video_grouper.utils.config import (
    Config,
    StorageConfig,
    TTTConfig,
    YouTubeConfig,
    load_config,
    save_config,
)
from video_grouper.utils.config_migrations import migrate, migrate_config_file
from video_grouper.utils.youtube_upload import VideoAvailability
from video_grouper.web.auth_server import create_app
from video_grouper.web.setup.router import (
    _render_publisher_youtube_body,
    _render_ttt_body,
    team_sharing_note,
)


@pytest.fixture(autouse=True)
def mock_file_system():
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    yield None


# ---------------------------------------------------------------------------
# Which visibility
# ---------------------------------------------------------------------------


def test_team_games_use_team_game_privacy_and_others_privacy_status():
    youtube = YouTubeConfig(privacy_status="private", team_game_privacy="unlisted")
    assert upload_privacy(youtube, team_game=True) == "unlisted"
    assert upload_privacy(youtube, team_game=False) == "private"
    # An explicit choice for team games sticks, even Private.
    youtube.team_game_privacy = "private"
    assert upload_privacy(youtube, team_game=True) == "private"


def test_a_fresh_config_shares_team_games_as_unlisted(tmp_path):
    config = Config(storage=StorageConfig(path=str(tmp_path)))
    assert config.youtube.team_game_privacy == "unlisted"
    assert config.youtube.privacy_status == "private"
    assert config.youtube.team_game_notice == ""


# ---------------------------------------------------------------------------
# The upgrade (config migration v5)
# ---------------------------------------------------------------------------


def _raw(ttt: bool, youtube: bool) -> dict[str, dict[str, str]]:
    return {
        "SCHEMA": {"version": "4"},
        "STORAGE": {"path": "x"},
        "TTT": {"enabled": str(ttt), "team_id": ""},
        "YOUTUBE": {"enabled": str(youtube), "privacy_status": "private"},
    }


def test_an_install_sharing_with_a_team_switches_to_unlisted_with_a_notice():
    raw, applied = migrate(_raw(ttt=True, youtube=True))
    assert [m.version for m in applied][:1] == [5]
    assert raw["YOUTUBE"]["team_game_privacy"] == "unlisted"
    assert raw["YOUTUBE"]["team_game_notice"] == "pending"
    assert raw["YOUTUBE"]["privacy_status"] == "private", "standalone unchanged"


def test_a_standalone_install_gets_no_notice_and_keeps_privacy_status():
    raw, _ = migrate(_raw(ttt=False, youtube=True))
    assert raw["YOUTUBE"].get("team_game_notice", "") == ""
    assert raw["YOUTUBE"]["privacy_status"] == "private"


def test_a_linked_install_without_youtube_yet_still_gets_the_notice():
    raw, _ = migrate(_raw(ttt=True, youtube=False))
    assert raw["YOUTUBE"]["team_game_notice"] == "pending"


def test_the_upgrade_runs_once_so_a_later_choice_sticks(tmp_path):
    path = tmp_path / "config.ini"
    save_config(Config(storage=StorageConfig(path=str(tmp_path))), path)
    # Make it look like a version-4 install that shares with a team.
    text = path.read_text(encoding="utf-8")
    text = text.replace("team_game_privacy = unlisted\n", "")
    text = text.replace("team_game_notice = \n", "")
    path.write_text(text, encoding="utf-8")
    import configparser

    parser = configparser.ConfigParser()
    parser.read(path, encoding="utf-8")
    parser["SCHEMA"]["version"] = "4"
    parser["TTT"]["enabled"] = "True"
    parser["YOUTUBE"]["enabled"] = "True"
    with path.open("w", encoding="utf-8") as f:
        parser.write(f)

    assert [m.version for m in migrate_config_file(path)][:1] == [5]
    config = load_config(path)
    assert config.youtube.team_game_privacy == "unlisted"
    assert config.youtube.team_game_notice == "pending"

    config.youtube.team_game_privacy = "private"  # the user's choice
    config.youtube.team_game_notice = ""
    save_config(config, path)
    assert migrate_config_file(path) == []
    assert load_config(path).youtube.team_game_privacy == "private"


# ---------------------------------------------------------------------------
# Is the recording linked to a team game? (TTT sink)
# ---------------------------------------------------------------------------


def _sink(storage: Path, endpoint: str = "http://127.0.0.1:24680"):
    client = MagicMock()
    client.api_base_url = endpoint
    return TTTRecordingSink(client, "cam", storage_path=str(storage), timezone="UTC")


def _pin(group: Path, **state) -> None:
    group.mkdir(exist_ok=True)
    (group / "state.json").write_text(json.dumps({"status": "complete", **state}))


@pytest.mark.asyncio
async def test_a_recording_pinned_to_a_team_game_is_a_team_game(tmp_path):
    group = tmp_path / "2026.07.11-10.56.44"
    _pin(
        group,
        ttt_recording_id="rec-1",
        ttt_publication_game_id="game-1",
        ttt_recording_scope={
            "endpoint": "http://127.0.0.1:24680",
            "team_id": "team-1",
            "camera_id": "cam-1",
        },
    )
    assert await _sink(tmp_path).team_game(str(group)) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state",
    [
        {},  # never registered
        {  # registered, but not bound to a game (matched by time, if at all)
            "ttt_recording_id": "rec-1",
            "ttt_recording_scope": {
                "endpoint": "http://127.0.0.1:24680",
                "team_id": "team-1",
            },
        },
        {  # bound at another endpoint (signed in elsewhere since)
            "ttt_recording_id": "rec-1",
            "ttt_publication_game_id": "game-1",
            "ttt_recording_scope": {
                "endpoint": "https://elsewhere.example",
                "team_id": "team-1",
            },
        },
    ],
)
async def test_other_recordings_are_not_team_games(tmp_path, state):
    group = tmp_path / "2026.07.11-10.56.44"
    _pin(group, **state)
    assert await _sink(tmp_path).team_game(str(group)) is False


def _camera_file(name: str) -> dict:
    return {
        "file_path": f"{name}.mp4",
        "start_time": "2026-07-11T10:56:44",
        "end_time": "2026-07-11T11:56:44",
        "status": "downloaded",
        "metadata": {"camera_name": name},
    }


def _pinned_to_game(group: Path, *cameras: str) -> None:
    _pin(
        group,
        ttt_recording_id=f"rec-{group.name}",
        ttt_publication_game_id="game-1",
        ttt_recording_scope={
            "endpoint": "http://127.0.0.1:24680",
            "team_id": "team-1",
        },
        files={f"{c}.mp4": _camera_file(c) for c in cameras},
    )


@pytest.mark.asyncio
async def test_each_camera_of_a_two_camera_game_is_shared(tmp_path):
    """A game filmed by two cameras is two groups, one per camera, both
    pinned to the same game: both are team games."""
    field = tmp_path / "2026.07.11-10.56.44"
    endline = tmp_path / "2026.07.11-10.57.02"
    _pinned_to_game(field, "Field cam")
    _pinned_to_game(endline, "End line")
    sink = _sink(tmp_path)
    assert await sink.team_game(str(field)) is True
    assert await sink.team_game(str(endline)) is True


@pytest.mark.asyncio
async def test_a_group_mixing_two_cameras_is_not_shared(tmp_path):
    """Such a group is never attached to the game page, so it keeps the
    usual visibility instead of being Unlisted with nowhere to play it."""
    group = tmp_path / "2026.07.11-10.56.44"
    _pinned_to_game(group, "Field cam", "End line")
    assert await _sink(tmp_path).team_game(str(group)) is False


# ---------------------------------------------------------------------------
# The upload path
# ---------------------------------------------------------------------------


async def _group(tmp_path: Path) -> tuple[Path, Path]:
    storage = tmp_path
    group = storage / "2026.07.11-10.56.44"
    videos = group / "2026.07.11 - Team vs Opp (Venue)"
    videos.mkdir(parents=True)
    (videos / "g-raw.mp4").write_bytes(b"x" * 16)
    (videos / "g.mp4").write_bytes(b"x" * 16)
    (group / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Team\nopponent_team_name = Opp\n"
        "location = Venue\nstart_time_offset = 00:00\ntotal_duration = \n",
        encoding="utf-8",
    )
    (storage / "client_secret.json").write_text("{}", encoding="utf-8")
    state = DirectoryState(str(group), str(storage))
    start = datetime(2026, 7, 11, 10, 56, 44)
    file = RecordingFile(start, datetime(2026, 7, 11, 11, 56, 44), "camera.mp4")
    await state.add_file(file.file_path, file)
    await state.update_group_status("pipeline_complete")
    return storage, group


async def _upload(storage: Path, group: Path, *, team_game: bool):
    sink = FakeRecordingSink()
    if team_game:
        sink.team_games.add(str(group))
    config = MagicMock()
    config.youtube = YouTubeConfig(
        enabled=True, privacy_status="private", team_game_privacy="unlisted"
    )
    processor = UploadProcessor(str(storage), config)
    processor.recordings = sink
    uploads: list[tuple[str, str]] = []

    def upload_video(path, title, description, privacy_status=None, **_):
        uploads.append((os.path.basename(path), privacy_status))
        return "yt-" + os.path.basename(path)

    youtube = SimpleNamespace(
        upload_video=upload_video,
        check_availability=lambda vid: VideoAvailability("ready"),
        get_or_create_playlist=lambda *a, **k: "PL",
    )
    with (
        patch(
            "video_grouper.utils.youtube_upload.get_youtube_paths",
            return_value=(str(storage / "client_secret.json"), str(storage / "t")),
        ),
        patch(
            "video_grouper.utils.youtube_upload.ensure_valid_token",
            return_value=(True, "ok"),
        ),
        patch(
            "video_grouper.utils.youtube_upload.YouTubeUploader", return_value=youtube
        ),
        patch.object(
            YoutubeUploadTask, "_get_playlist_names", return_value=("PL", "PL - FF")
        ),
    ):
        await processor.process_item(YoutubeUploadTask(group_dir=group.name))
    return uploads, sink


@pytest.mark.asyncio
async def test_a_team_game_uploads_both_views_unlisted(tmp_path):
    storage, group = await _group(tmp_path)
    uploads, sink = await _upload(storage, group, team_game=True)
    assert sorted(uploads) == [("g-raw.mp4", "unlisted"), ("g.mp4", "unlisted")]
    assert sink.published_videos and sink.full_field_videos[-1]


@pytest.mark.asyncio
async def test_a_recording_not_linked_to_a_team_game_keeps_privacy_status(tmp_path):
    storage, group = await _group(tmp_path)
    uploads, _ = await _upload(storage, group, team_game=False)
    assert sorted(uploads) == [("g-raw.mp4", "private"), ("g.mp4", "private")]


# ---------------------------------------------------------------------------
# The notice and the setup copy
# ---------------------------------------------------------------------------


def _dashboard(
    tmp_path: Path, notice: str, *, youtube: bool = True, team_privacy="unlisted"
) -> tuple[TestClient, Path]:
    path = tmp_path / "config.ini"
    config = Config(storage=StorageConfig(path=str(tmp_path)))
    config.setup.onboarding_completed = True
    config.youtube.team_game_notice = notice
    config.youtube.enabled = youtube
    config.youtube.team_game_privacy = team_privacy
    save_config(config, path)
    app = create_app(TTTConfig(), str(tmp_path), config_path=path)
    return TestClient(app, base_url="http://localhost:8765"), path


def test_the_notice_shows_once_and_dismissing_it_sticks(tmp_path):
    client, path = _dashboard(tmp_path, "pending")
    with client:
        page = client.get("/").text
        assert "Team games now upload to YouTube as Unlisted" in page
        assert "anyone with the link can watch" in page
        assert "Videos already on YouTube keep their visibility" in page
        response = client.post(
            "/notices/team-game-privacy",
            headers={"origin": "http://localhost:8765"},
            follow_redirects=False,
        )
        assert response.status_code == 303
        assert "Team games now upload" not in client.get("/").text
    config = load_config(path)
    assert config.youtube.team_game_notice == ""
    assert config.youtube.team_game_privacy == "unlisted"


def test_no_notice_without_the_upgrade(tmp_path):
    client, _ = _dashboard(tmp_path, "")
    with client:
        assert "Team games now upload" not in client.get("/").text


def test_the_notice_waits_until_youtube_uploads_are_on(tmp_path):
    client, _ = _dashboard(tmp_path, "pending", youtube=False)
    with client:
        assert "Team games now upload" not in client.get("/").text


def test_the_notice_matches_a_private_choice(tmp_path):
    client, _ = _dashboard(tmp_path, "pending", team_privacy="private")
    with client:
        page = client.get("/").text
    assert "Team games now upload to YouTube as Private" in page
    assert "teammates can't watch them" in page


def test_the_youtube_step_explains_who_can_watch():
    unlisted = team_sharing_note()
    assert "Finished games upload automatically." in unlisted
    assert "Team games are Unlisted: anyone with the link can watch." in unlisted
    assert "Others are Private." in unlisted
    private = team_sharing_note("private", "private")
    assert "Team games are Private" in private and "teammates can't" in private
    assert "Unlisted" not in private
    assert "Others are Public." in team_sharing_note("public", "public")
    signed_out = {"connected": False, "quota_project": None}
    page = _render_publisher_youtube_body(signed_out, "", sharing_note=unlisted)
    assert unlisted in page
    assert "Team Tech Tools" in page  # the name Google shows


def test_signing_in_says_what_it_does():
    body = _render_ttt_body({"authenticated": False}, None, "")
    assert "Signing in makes you a camera manager for your teams." in body
    assert "YouTube" not in body
    # Changing the team later changes who can watch, so it is said there too.
    choices = {"team-1": "Flash"}
    signed_in = {"authenticated": True, "identity": "coach@example.com"}
    assert "Unlisted" in _render_ttt_body(signed_in, choices, "team-1", manage=True)
    assert "Unlisted" not in _render_ttt_body(signed_in, choices, "team-1")


def test_settings_offer_team_game_privacy_but_not_the_notice_flag(tmp_path):
    client, _ = _dashboard(tmp_path, "pending")
    with client:
        page = client.get("/config").text
    assert 'name="YOUTUBE.team_game_privacy"' in page
    assert "team_game_notice" not in page
