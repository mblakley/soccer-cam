"""TTTRecordingSink maps and retries recording reports for the TTT API."""

import asyncio
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from video_grouper.api_integrations.ttt_api import TTTApiClient
from video_grouper.integrations.recordings import StepReport
from video_grouper.integrations.recordings.sources.ttt import (
    TTTRecordingSink,
    phases_to_session_fields,
)
from video_grouper.integrations.registry import IntegrationContext
from video_grouper.models import DirectoryState, RecordingFile
from video_grouper.models.match_info import (
    MatchInfo,
    enter_match_info,
    fill_test_match_info,
)
from video_grouper.task_processors.upload_processor import UploadProcessor
from video_grouper.task_processors.upload_recovery_processor import (
    UploadRecoveryProcessor,
)


@pytest.fixture(autouse=True)
def mock_file_system():
    """Use real temporary storage so retries can open a saved publication."""
    yield None


def _client(signed_in=True):
    c = MagicMock()
    c.api_base_url = "http://127.0.0.1:24680"
    c.ensure_signed_in.return_value = signed_in
    c.get_team_assignments.return_value = [{"team_id": "team-1"}]
    c.register_recordings.return_value = [{"id": "rec-1"}]
    c.get_game_sessions.return_value = [{"id": "sess-1"}]
    c.auto_match_video.return_value = {"matched": True, "message": "ok"}
    return c


def _group(tmp_path, recording_id=None) -> Path:
    g = tmp_path / "2026.06.01-10.00.00"
    g.mkdir()
    state = {"status": "downloaded", "files": {}}
    if recording_id:
        state["ttt_recording_id"] = recording_id
    (g / "state.json").write_text(json.dumps(state))
    return g


def _file(name="a.mp4", start=datetime(2026, 6, 1, 10, 0)):
    return SimpleNamespace(
        file_path=f"/x/{name}",
        metadata={"size": 123},  # what the cameras' search results carry
        start_time=start,
        end_time=start,
    )


@pytest.mark.asyncio
async def test_schedule_destination_must_be_registered_before_upload(tmp_path):
    from video_grouper.models import DirectoryState, RecordingFile

    group = _group(tmp_path)
    client = _client(signed_in=False)
    client.get_camera_recording.return_value = {
        "id": "rec-1",
        "team_id": "team-1",
        "camera_id": "cam",
        "file_group": group.name,
    }
    client.get_team_assignments.return_value = [
        {"team_id": "another-team"},
        {"team_id": "team-1"},
    ]
    (group / "match_info.ini").write_text(
        f"[MATCH]\nfull_capture = true\nttt_game_id = game-id\n"
        f"ttt_team_id = team-1\nttt_endpoint = {client.api_base_url}\n",
        encoding="utf-8",
    )
    state = DirectoryState(str(group))
    file = RecordingFile(
        datetime(2026, 6, 1, 10), datetime(2026, 6, 1, 11), "camera.mp4"
    )
    await state.add_file(file.file_path, file)
    sink = TTTRecordingSink(
        client, "cam", team_id="another-team", storage_path=str(tmp_path)
    )
    assert not await sink.prepare_publication(str(group))
    client.register_recordings.assert_not_called()
    client.ensure_signed_in.return_value = True
    assert await sink.prepare_publication(str(group))
    assert client.register_recordings.call_args.args[:2] == ("cam", "team-1")
    state = DirectoryState(str(group))
    assert state.ttt_recording_id == "rec-1"
    assert state.ttt_publication_game_id == "game-id"
    client.get_camera_recording.return_value["camera_id"] = "different-camera"
    assert not await sink.prepare_publication(str(group))
    client.api_base_url = "http://127.0.0.1:24681"
    assert not await sink.prepare_publication(str(group))
    client.register_recordings.assert_called_once()


@pytest.mark.asyncio
async def test_a_late_file_missed_while_ttt_was_down_is_registered_before_publishing(
    tmp_path,
):
    """Review (2026-12-04): a late file found while TTT was unreachable was never
    registered. Publication sends only the files TTT doesn't have yet (TTT inserts
    a row per call, so sending them all again would duplicate)."""
    from video_grouper.models import DirectoryState, RecordingFile

    group = _group(tmp_path)
    client = _client()
    client.get_camera_recording.return_value = {
        "id": "rec-1",
        "team_id": "team-1",
        "camera_id": "cam",
        "file_group": group.name,
    }
    (group / "match_info.ini").write_text(
        f"[MATCH]\nfull_capture = true\nttt_game_id = game-id\n"
        f"ttt_team_id = team-1\nttt_endpoint = {client.api_base_url}\n",
        encoding="utf-8",
    )
    sink = TTTRecordingSink(client, "cam", team_id="team-1", storage_path=str(tmp_path))
    state = DirectoryState(str(group))
    first = RecordingFile(datetime(2026, 6, 1, 10), datetime(2026, 6, 1, 11), "a.mp4")
    await state.add_file(first.file_path, first)
    await sink.recording_found(str(group), [first], camera="cam")
    late = RecordingFile(datetime(2026, 6, 1, 11), datetime(2026, 6, 1, 12), "b.mp4")
    await state.add_file(late.file_path, late)
    client.register_recordings.side_effect = RuntimeError("TTT down")
    await sink.recording_found(str(group), [late], camera="cam")
    client.register_recordings.side_effect = None
    client.register_recordings.reset_mock()

    assert await sink.prepare_publication(str(group))
    rows = client.register_recordings.call_args.args[2]
    assert [r["file_name"] for r in rows] == ["b.mp4"]
    client.register_recordings.reset_mock()
    assert await sink.prepare_publication(str(group))
    client.register_recordings.assert_not_called()


# -- choosing the implementation ---------------------------------------------


def test_chosen_only_when_ttt_is_enabled():
    cfg_on = SimpleNamespace(ttt=SimpleNamespace(enabled=True, camera_id="cam-1"))
    cfg_off = SimpleNamespace(ttt=SimpleNamespace(enabled=False))
    sink = TTTRecordingSink.from_context(
        IntegrationContext(cfg_on, ".", {"ttt": _client()})
    )
    assert isinstance(sink, TTTRecordingSink)
    assert TTTRecordingSink.from_context(IntegrationContext(cfg_off, ".")) is None


# -- recording_found ----------------------------------------------------------


@pytest.mark.asyncio
async def test_registers_files_and_keeps_ttts_id(tmp_path):
    group = _group(tmp_path)
    client = _client()
    file = _file()
    file.end_time = datetime(2026, 6, 1, 11)
    await TTTRecordingSink(client, "cam-1", timezone="America/Chicago").recording_found(
        str(group), [file]
    )

    camera, team, rows, machine = client.register_recordings.call_args.args
    assert (camera, team, machine) == ("cam-1", "team-1", None)
    assert rows[0]["recording_start"] == "2026-06-01T10:00:00-05:00"
    assert rows[0]["recording_end"] == "2026-06-01T11:00:00-05:00"
    assert rows[0]["file_name"] == "a.mp4"
    assert rows[0]["file_group"] == group.name
    assert rows[0]["file_size_bytes"] == 123
    assert json.loads((group / "state.json").read_text())["ttt_recording_id"] == "rec-1"


@pytest.mark.asyncio
async def test_upload_keeps_the_first_registered_id_after_another_file_arrives(
    tmp_path,
):
    group = _group(tmp_path)
    client = _client()
    client.register_recordings.side_effect = [[{"id": "rec-1"}], [{"id": "rec-2"}]]
    await TTTRecordingSink(client, "cam").recording_found(str(group), [_file()])
    restarted = TTTRecordingSink(client, "cam")
    await restarted.recording_found(str(group), [_file("later.mp4")])
    await restarted.published(
        str(group), "https://youtu.be/trackedvid1", datetime(2026, 6, 1)
    )
    assert client.auto_match_video.call_args.kwargs["recording_id"] == "rec-1"
    assert json.loads((group / "state.json").read_text())["ttt_recording_id"] == "rec-1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "camera_id, signed_in, teams",
    [
        (None, True, [{"team_id": "t"}]),
        ("cam", False, [{"team_id": "t"}]),
        ("cam", True, []),
    ],
)
async def test_registration_skipped_without_camera_session_or_team(
    tmp_path, camera_id, signed_in, teams
):
    client = _client(signed_in)
    client.get_team_assignments.return_value = teams
    await TTTRecordingSink(client, camera_id).recording_found(
        str(_group(tmp_path)), [_file()]
    )
    client.register_recordings.assert_not_called()


@pytest.mark.asyncio
async def test_upload_uses_new_id_after_registering_at_a_different_destination(
    tmp_path,
):
    group = _group(tmp_path)
    original = _client()
    await TTTRecordingSink(original, "cam").recording_found(str(group), [_file()])
    new_client = _client()
    new_client.api_base_url = "http://127.0.0.1:24681"
    new_client.register_recordings.return_value = [{"id": "new-rec"}]
    new_sink = TTTRecordingSink(new_client, "cam")
    await new_sink.published(
        str(group), "https://youtu.be/trackedvid1", datetime(2026, 6, 1)
    )
    new_client.auto_match_video.assert_not_called()
    await new_sink.recording_found(str(group), [_file()])
    await new_sink.published(
        str(group), "https://youtu.be/trackedvid1", datetime(2026, 6, 1)
    )
    assert new_client.auto_match_video.call_args.kwargs["recording_id"] == "new-rec"


@pytest.mark.asyncio
async def test_registration_errors_are_swallowed(tmp_path):
    client = _client()
    client.register_recordings.side_effect = RuntimeError("503")
    await TTTRecordingSink(client, "cam").recording_found(
        str(_group(tmp_path)), [_file()]
    )


@pytest.mark.asyncio
async def test_publication_rechecks_team_access(tmp_path):
    client = _client()
    sink = TTTRecordingSink(client, "cam")
    group = str(_group(tmp_path))
    await sink.recording_found(group, [_file()])
    client.get_team_assignments.return_value = [{"team_id": "team-2"}]
    await sink.published(group, "https://youtu.be/v", datetime(2026, 6, 1))
    client.auto_match_video.assert_not_called()


@pytest.mark.asyncio
async def test_multiple_teams_require_a_choice_and_late_files_keep_their_team(tmp_path):
    group = _group(tmp_path)
    client = _client()
    client.get_team_assignments.return_value = [
        {"team_id": "team-1"},
        {"team_id": "team-2"},
    ]
    await TTTRecordingSink(client, "cam").recording_found(str(group), [_file()])
    client.register_recordings.assert_not_called()

    primary = TTTRecordingSink(client, "cam", team_id="team-2")
    await primary.recording_found(str(group), [_file()])
    assert client.register_recordings.call_args.args[1] == "team-2"

    after_switch = TTTRecordingSink(client, "cam", team_id="team-1")
    await after_switch.recording_found(str(group), [_file("late.mp4")])
    assert client.register_recordings.call_args.args[1] == "team-2"
    registration_count = client.register_recordings.call_count
    await TTTRecordingSink(client, "changed-camera", team_id="team-1").recording_found(
        str(group), [_file("different-camera.mp4")]
    )
    assert client.register_recordings.call_count == registration_count
    await after_switch.published(str(group), "https://youtu.be/v", datetime(2026, 6, 1))
    assert client.auto_match_video.call_args.args[0] == "team-2"

    new_folder = tmp_path / "2026.06.01-12.00.00"
    new_folder.mkdir()
    await after_switch.recording_found(str(new_folder), [_file("next.mp4")])
    assert client.register_recordings.call_args.args[1] == "team-1"


@pytest.mark.asyncio
async def test_a_removed_selected_team_does_not_fall_back_to_another(tmp_path):
    client = _client()
    group = _group(tmp_path)
    sink = TTTRecordingSink(client, "cam", team_id="team-removed")
    await sink.recording_found(str(group), [_file()])
    await sink.published(str(group), "https://youtu.be/v", datetime(2026, 6, 1))
    client.register_recordings.assert_not_called()
    client.auto_match_video.assert_not_called()


# -- progress -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_progress_updates_the_registered_recording(tmp_path):
    client = _client()
    report = StepReport(
        step_id="upload",
        step_type="upload",
        label="YouTube Upload",
        status="complete",
        artifacts={"youtube_video_id": "v"},
        pipeline_preset="homegrown",
    )
    delivered = await TTTRecordingSink(client, "cam").progress(
        str(_group(tmp_path, recording_id="rec-9")), report
    )
    assert delivered is True
    args, kwargs = client.update_recording_step.call_args
    assert args == ("rec-9",)
    assert kwargs["status"] == "complete"
    assert kwargs["artifacts"] == {"youtube_video_id": "v"}
    assert kwargs["pipeline_preset"] == "homegrown"


@pytest.mark.asyncio
async def test_progress_without_a_registered_recording_does_nothing(tmp_path):
    """Not delivered (False): TTT may take it once the recording is
    registered."""
    client = _client()
    delivered = await TTTRecordingSink(client, "cam").progress(
        str(_group(tmp_path)), StepReport("download", "download", "Download", "running")
    )
    assert delivered is False
    client.update_recording_step.assert_not_called()


@pytest.mark.asyncio
async def test_progress_of_a_multi_camera_recording_has_no_destination(tmp_path):
    """None, not False: TTT has no step for mixed camera footage, so there is
    nothing to report again later."""
    group = _group(tmp_path, recording_id="r")
    state = DirectoryState(str(group))
    start = datetime(2026, 6, 1, 10)
    for camera in ("north", "south"):
        await state.add_file(
            f"/x/{camera}.mp4",
            RecordingFile(
                start, start, f"/x/{camera}.mp4", metadata={"camera_name": camera}
            ),
        )
    client = _client()
    delivered = await TTTRecordingSink(client, "cam").progress(
        str(group), StepReport("upload", "upload", "YouTube Upload", "failed")
    )
    assert delivered is None
    client.update_recording_step.assert_not_called()


@pytest.mark.asyncio
async def test_progress_errors_are_swallowed(tmp_path):
    client = _client()
    client.update_recording_step.side_effect = RuntimeError("boom")
    delivered = await TTTRecordingSink(client, "cam").progress(
        str(_group(tmp_path, recording_id="r")),
        StepReport("download", "download", "Download", "failed"),
    )
    assert delivered is False


# -- published ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_published_attaches_to_the_matched_ttt_game(tmp_path):
    group = _group(tmp_path)
    (group / "match_info.ini").write_text("[MATCH]\nttt_game_id = g-42\n")
    client = _client()
    await TTTRecordingSink(client, "cam", timezone="America/New_York").published(
        str(group), "https://youtu.be/v", datetime(2026, 6, 1, 10, 0)
    )
    args, kwargs = client.auto_match_video.call_args
    assert args == ("team-1", "https://youtu.be/v", "2026-06-01T10:00:00-04:00")
    assert kwargs == {
        "game_id": "g-42",
        "full_field_video_url": None,
        "recording_group_dir": "2026.06.01-10.00.00",
    }


def _type_details(group: Path) -> None:
    enter_match_info(
        str(group),
        str(group.parent),
        my_team_name="Hawks",
        opponent_team_name="Tigers 100%",
        location="Home",
        start_time_offset="00:00:00",
    )


@pytest.mark.asyncio
async def test_published_reports_the_opponent_someone_typed(tmp_path):
    group = _group(tmp_path)
    _type_details(group)
    client = _client()
    await TTTRecordingSink(client, "cam").published(
        str(group), "https://youtu.be/v", datetime(2026, 6, 1, 10, 0)
    )
    assert client.auto_match_video.call_args.kwargs["entered_opponent"] == "Tigers 100%"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scheduled", "game_id"), [("Falcons", None), ("Tigers 100%%", "g-1")]
)
@pytest.mark.parametrize("full_capture", [False, True])
async def test_the_scheduled_game_is_not_reported_for_another_typed_opponent(
    tmp_path, scheduled, game_id, full_capture
):
    # TTT attaches to a reported game without looking at the opponent.
    group = _group(tmp_path)
    client = _client()
    destination = f"full_capture = true\nttt_team_id = team-1\nttt_endpoint = {client.api_base_url}\n"
    (group / "match_info.ini").write_text(
        f"[MATCH]\nopponent_team_name = {scheduled}\nttt_game_id = g-1\n"
        + (destination if full_capture and game_id is None else "")
    )
    _type_details(group)
    # The schedule is asked again later: it doesn't bring its game back.
    MatchInfo.update_team_info(
        str(group), {"opponent_team_name": "Falcons", "ttt_game_id": "g-2"}
    )
    sink = TTTRecordingSink(client, "cam", storage_path=str(tmp_path))
    assert await sink.prepare_publication(str(group))
    await sink.published(str(group), "https://youtu.be/v", datetime(2026, 6, 1, 10, 0))
    sent = client.auto_match_video.call_args.kwargs
    assert (sent["game_id"], sent["entered_opponent"]) == (game_id, "Tigers 100%")
    assert "exact_game" not in sent


@pytest.mark.asyncio
async def test_a_typed_opponent_survives_a_retried_report(tmp_path):
    group = _group(tmp_path)
    _type_details(group)
    client = _client(signed_in=False)
    sink = TTTRecordingSink(client, "cam", storage_path=str(tmp_path))
    await sink.published(str(group), "https://youtu.be/v", datetime(2026, 6, 1, 10, 0))
    client.auto_match_video.assert_not_called()
    client.ensure_signed_in.return_value = True
    await sink.retry_publications()
    assert client.auto_match_video.call_args.kwargs["entered_opponent"] == "Tigers 100%"


@pytest.mark.asyncio
@pytest.mark.parametrize("scheduled", [True, False])
async def test_an_opponent_nobody_typed_is_not_reported_as_typed(tmp_path, scheduled):
    group = _group(tmp_path)
    if scheduled:
        (group / "match_info.ini").write_text(
            "[MATCH]\nmy_team_name = Hawks\nopponent_team_name = Falcons\n"
        )
    # Processed as a test: "Practice", or the schedule's name, stays in the details.
    fill_test_match_info(str(group), str(tmp_path))
    client = _client()
    await TTTRecordingSink(client, "cam").published(
        str(group), "https://youtu.be/v", datetime(2026, 6, 1, 10, 0)
    )
    assert "entered_opponent" not in client.auto_match_video.call_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "local, expected",
    [
        ("2026-01-15T14:00:00", "2026-01-15T14:00:00-05:00"),
        ("2026-07-15T14:00:00", "2026-07-15T14:00:00-04:00"),
        ("2026-11-01T01:30:00", "2026-11-01T01:30:00-04:00"),
        ("2026-03-08T02:30:00", "2026-03-08T02:30:00-05:00"),
        ("2026-11-01T01:30:00-05:00", "2026-11-01T01:30:00-05:00"),
    ],
)
async def test_published_without_a_matched_game_lets_ttt_match_on_time(
    tmp_path, local, expected
):
    client = _client()
    config = SimpleNamespace(
        app=SimpleNamespace(timezone="America/New_York"),
        ttt=SimpleNamespace(enabled=True),
    )
    sink = TTTRecordingSink.from_context(
        IntegrationContext(config, str(tmp_path), {"ttt": client})
    )
    await sink.published(
        str(_group(tmp_path)), "https://youtu.be/v", datetime.fromisoformat(local)
    )
    args, kwargs = client.auto_match_video.call_args
    assert args[2] == expected
    assert kwargs["game_id"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("timezone", [None, "", "Invalid/Camera_Zone", "/invalid/zone"])
async def test_published_with_unavailable_zone_uses_pc_time_on_recording_date(
    tmp_path, timezone
):
    group = _group(tmp_path)
    (group / "match_info.ini").write_text("[MATCH]\nttt_game_id = g-42\n")
    client = _client()
    local = datetime(2026, 7, 15, 14)
    await TTTRecordingSink(client, "cam", timezone=timezone).published(
        str(group), "url", local
    )
    args, kwargs = client.auto_match_video.call_args
    assert datetime.fromisoformat(args[2]) == local.astimezone()
    assert kwargs["game_id"] == "g-42"


@pytest.mark.asyncio
async def test_published_reports_both_videos_of_the_recording(tmp_path):
    """The processed video and the full-field video go in one report, with the
    recording's folder name so both are linked to that recording."""
    client = _client()
    await TTTRecordingSink(client, "cam", timezone="America/New_York").published(
        str(_group(tmp_path)),
        "https://youtu.be/processed1",
        datetime(2026, 6, 1, 10, 0),
        full_field_video_url="https://youtu.be/fullfield1",
    )
    args, kwargs = client.auto_match_video.call_args
    assert args == (
        "team-1",
        "https://youtu.be/processed1",
        "2026-06-01T10:00:00-04:00",
    )
    assert kwargs["full_field_video_url"] == "https://youtu.be/fullfield1"
    assert kwargs["recording_group_dir"] == "2026.06.01-10.00.00"


@pytest.mark.asyncio
async def test_published_preserves_trimmed_timing_across_a_camera_clock_change(
    tmp_path,
):
    client = _client()
    await TTTRecordingSink(client, "cam", timezone="America/New_York").published(
        str(_group(tmp_path)),
        None,
        datetime(2026, 11, 1, 1, 59, 50),
        full_field_video_url="https://youtu.be/fullfield1",
        playback_spans={
            "full_field": [
                {
                    "file_start": "2026-11-01T01:59:50",
                    "source_offset": 30,
                    "video_start": 0.2,
                    "duration": 120,
                }
            ]
        },
    )
    assert client.auto_match_video.call_args.kwargs["full_field_playback_timeline"] == {
        "spans": [
            {
                "wall_start": "2026-11-01T06:00:20+00:00",
                "video_start": 0.2,
                "duration": 120,
            }
        ]
    }


@pytest.mark.asyncio
async def test_published_with_only_the_full_field_video(tmp_path):
    """A recording that wasn't processed still reports its full-field video."""
    client = _client()
    await TTTRecordingSink(client, "cam").published(
        str(_group(tmp_path)),
        None,
        datetime(2026, 6, 1, 10, 0),
        full_field_video_url="https://youtu.be/fullfield1",
    )
    args, kwargs = client.auto_match_video.call_args
    assert args[1] is None
    assert kwargs["full_field_video_url"] == "https://youtu.be/fullfield1"


@pytest.mark.asyncio
@pytest.mark.parametrize("connection", ["offline", "signed_out", "changed_endpoint"])
async def test_registered_publication_survives_restart_and_group_archive(
    tmp_path, connection
):
    group = _group(tmp_path)
    client = _client()
    sink = TTTRecordingSink(
        client, "cam", storage_path=str(tmp_path), timezone="America/New_York"
    )
    await sink.recording_found(str(group), [_file()])
    client.ensure_signed_in.return_value = connection != "signed_out"
    if connection == "changed_endpoint":
        client.api_base_url = "http://127.0.0.1:24681"
    client.auto_match_video.side_effect = ConnectionError("TTT temporarily offline")
    (group / "match_info.ini").write_text(
        "[MATCH]\nttt_game_id = game-7\n", encoding="utf-8"
    )
    await sink.published(
        str(group),
        "https://youtu.be/trackedvid1",
        datetime(2026, 6, 1, 10),
        full_field_video_url="https://youtu.be/fullfield1",
        playback_spans={
            "tracked": [
                {
                    "file_start": "2026-06-01T10:00:00",
                    "source_offset": 15,
                    "video_start": 0.0,
                    "duration": 90,
                }
            ],
            "full_field": [
                {
                    "file_start": "2026-06-01T10:00:00",
                    "source_offset": 10,
                    "video_start": 0.1,
                    "duration": 105,
                }
            ],
        },
    )
    (group / "state.json").unlink()
    (group / "match_info.ini").unlink()
    group.rmdir()

    config = MagicMock()
    config.youtube.enabled = True
    upload_processor = UploadProcessor(str(tmp_path), config)
    upload_processor.add_work = AsyncMock()
    recovery = UploadRecoveryProcessor(str(tmp_path), config, upload_processor)

    other_endpoint = _client()
    other_endpoint.api_base_url = "http://127.0.0.1:24681"
    upload_processor.recordings = TTTRecordingSink(
        other_endpoint, "cam", storage_path=str(tmp_path)
    )
    await recovery.discover_work()
    other_endpoint.auto_match_video.assert_not_called()

    other_team = _client()
    other_team.get_team_assignments.return_value = [{"team_id": "team-2"}]
    upload_processor.recordings = TTTRecordingSink(
        other_team, "cam", storage_path=str(tmp_path)
    )
    await recovery.discover_work()
    other_team.auto_match_video.assert_not_called()

    reconnected = _client()
    reconnected.get_team_assignments.return_value = [
        {"team_id": "team-2"},
        {"team_id": "team-1"},
    ]
    reconnected.auto_match_video.return_value = {"matched": False}
    upload_processor.recordings = TTTRecordingSink(
        reconnected, "cam", storage_path=str(tmp_path), timezone="UTC"
    )
    config.youtube.enabled = False
    await recovery.discover_work()
    await recovery.discover_work()
    upload_processor.add_work.assert_not_awaited()
    reconnected.auto_match_video.assert_called_once_with(
        "team-1",
        "https://youtu.be/trackedvid1",
        "2026-06-01T10:00:00-04:00",
        game_id="game-7",
        full_field_video_url="https://youtu.be/fullfield1",
        recording_group_dir=group.name,
        recording_id="rec-1",
        tracked_playback_timeline={
            "spans": [
                {
                    "wall_start": "2026-06-01T14:00:15+00:00",
                    "video_start": 0.0,
                    "duration": 90,
                }
            ],
        },
        full_field_playback_timeline={
            "spans": [
                {
                    "wall_start": "2026-06-01T14:00:10+00:00",
                    "video_start": 0.1,
                    "duration": 105,
                }
            ],
        },
    )
    if connection == "offline":
        assert (
            reconnected.auto_match_video.call_args == client.auto_match_video.call_args
        )
    else:
        client.auto_match_video.assert_not_called()


@pytest.mark.asyncio
async def test_scheduled_report_retries_exact_game_after_archive(tmp_path, monkeypatch):
    group = _group(tmp_path)
    client = TTTApiClient("http://127.0.0.1:24680", str(tmp_path))
    monkeypatch.setattr(client, "_ensure_auth", lambda: None)
    monkeypatch.setattr(client, "ensure_signed_in", lambda: True)
    monkeypatch.setattr(client, "get_team_assignments", lambda: [{"team_id": "team-1"}])
    monkeypatch.setattr(client, "register_recordings", lambda *_: [{"id": "rec-1"}])
    monkeypatch.setattr(
        client,
        "get_camera_recording",
        lambda _: {
            "id": "rec-1",
            "team_id": "team-1",
            "camera_id": "cam",
            "file_group": group.name,
        },
    )
    calls = []
    migrated = False

    def respond(request):
        calls.append((request.url.path, json.loads(request.content)))
        if request.url.path == "/api/internal/device-link/auto-match-video":
            return httpx.Response(200, json={"matched": True, "game_id": "wrong-game"})
        return (
            httpx.Response(200, json={"matched": False})
            if migrated
            else httpx.Response(404)
        )

    client._http.close()
    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        monkeypatch.setattr(client, "_http", http)
        sink = TTTRecordingSink(client, "cam", storage_path=str(tmp_path))
        await sink.recording_found(str(group), [_file()])
        (group / "match_info.ini").write_text(
            "[MATCH]\nttt_game_id = chosen-game\nttt_team_id = team-1\n"
            f"ttt_endpoint = {client.api_base_url}\n",
            encoding="utf-8",
        )
        assert await sink.prepare_publication(str(group))
        (group / "match_info.ini").unlink()
        sink = TTTRecordingSink(client, "cam", storage_path=str(tmp_path))
        assert await sink.prepare_publication(str(group))
        await sink.published(
            str(group),
            "https://youtu.be/trackedvid1",
            datetime(2026, 6, 1, 10),
            full_field_video_url="https://youtu.be/fullfield01",
        )
        pending = tmp_path / "ttt" / "recording-publications.json"
        assert json.loads(pending.read_text())
        (group / "state.json").unlink()
        group.rmdir()

        sink = TTTRecordingSink(client, "cam", storage_path=str(tmp_path))
        await sink.retry_publications()
        assert json.loads(pending.read_text())
        migrated = True
        await sink.retry_publications()
        assert json.loads(pending.read_text()) == {}
        await sink.retry_publications()

    assert len(calls) == 3
    assert calls[0] == calls[1] == calls[2]
    path, body = calls[0]
    assert path == "/api/internal/device-link/auto-match-video/exact-game"
    assert body["team_id"] == "team-1"
    assert body["game_id"] == "chosen-game"
    assert body["recording_id"] == "rec-1"
    assert body["video_url"] == "https://youtu.be/trackedvid1"
    assert body["full_field_video_url"] == "https://youtu.be/fullfield01"


@pytest.mark.asyncio
async def test_published_with_no_video_reports_nothing(tmp_path):
    client = _client()
    sent = await TTTRecordingSink(client, "cam").published(
        str(_group(tmp_path)), None, datetime(2026, 6, 1)
    )
    client.auto_match_video.assert_not_called()
    assert sent is None  # never: nothing to send again


@pytest.mark.asyncio
async def test_published_never_takes_mixed_camera_footage(tmp_path):
    """None, not False: TTT will never take it, so the upload does not keep
    the group open to send it again."""
    group = _group(tmp_path)
    state = DirectoryState(str(group))
    start = datetime(2026, 6, 1, 10)
    for camera in ("north", "south"):
        await state.add_file(
            f"/x/{camera}.mp4",
            RecordingFile(
                start, start, f"/x/{camera}.mp4", metadata={"camera_name": camera}
            ),
        )
    client = _client()
    sent = await TTTRecordingSink(client, "cam").published(
        str(group), "https://youtu.be/v", start
    )
    client.auto_match_video.assert_not_called()
    assert sent is None


@pytest.mark.asyncio
async def test_published_signed_out_may_be_sent_later(tmp_path):
    client = _client(signed_in=False)
    sent = await TTTRecordingSink(client, "cam").published(
        str(_group(tmp_path)), "https://youtu.be/v", datetime(2026, 6, 1)
    )
    assert sent is False


@pytest.mark.asyncio
async def test_retry_ignores_a_replaced_publication_from_an_older_snapshot(tmp_path):
    client = _client()
    sink = TTTRecordingSink(client, "cam", storage_path=str(tmp_path))
    first = _group(tmp_path)
    second = tmp_path / "2026.06.01-12.00.00"
    second.mkdir()
    client.register_recordings.side_effect = [[{"id": "rec-1"}], [{"id": "rec-2"}]]
    await sink.recording_found(str(first), [_file("first.mp4")])
    await sink.recording_found(str(second), [_file("second.mp4")])
    start = datetime(2026, 6, 1, 10)
    client.ensure_signed_in.return_value = False
    await sink.published(str(first), "https://youtu.be/waitingvid1", start)
    await sink.published(str(second), "https://youtu.be/oldvid00001", start)

    client.ensure_signed_in.return_value = True
    sending_first = asyncio.Event()
    finish_first = asyncio.Event()
    sent = []

    async def send(request):
        if request["recording_id"] == "rec-1":
            sending_first.set()
            await finish_first.wait()
        sent.append(request["video_url"])
        return {"matched": False}

    sink._send_publication = send
    poll = asyncio.create_task(sink.retry_publications())
    try:
        await asyncio.wait_for(sending_first.wait(), timeout=3)
        await sink.published(str(second), "https://youtu.be/newvid00001", start)
    finally:
        finish_first.set()
        await poll
    assert sent == ["https://youtu.be/newvid00001", "https://youtu.be/waitingvid1"]


@pytest.mark.asyncio
async def test_nothing_is_called_while_signed_out(tmp_path):
    client = _client(signed_in=False)
    sink = TTTRecordingSink(client, "cam")
    group = str(_group(tmp_path, recording_id="r"))
    await sink.published(group, "https://youtu.be/v", datetime(2026, 6, 1))
    assert await sink.progress(group, StepReport("x", "x", "X", "running")) is False
    assert await sink.phases(group, {"times": {"kickoff": 1.0}}) is False
    client.auto_match_video.assert_not_called()
    client.update_recording_step.assert_not_called()
    client.update_game_session_phases.assert_not_called()


# -- phases -------------------------------------------------------------------


def test_phase_fields_mapping():
    fields = phases_to_session_fields(
        {
            "times": {
                "kickoff": 10,
                "halftime": 2700.5,
                "second_half": 3600,
                "end": 6300,
            },
            "ok": False,
            "source": "human",
            "truncated_start": True,
        }
    )
    assert fields == {
        "phase_kickoff_offset": 10.0,
        "phase_halftime_offset": 2700.5,
        "phase_second_half_offset": 3600.0,
        "phase_end_offset": 6300.0,
        "phase_source": "human",
        "phase_ok": False,
        "phase_truncated_start": True,
    }
    assert phases_to_session_fields({"times": {}}) == {}
    assert phases_to_session_fields(None) == {}
    assert phases_to_session_fields({"times": {"kickoff": 1}})["phase_source"] == (
        "phase_fused"
    )


@pytest.mark.asyncio
async def test_phases_write_the_session_in_the_original_team(tmp_path):
    client = _client()
    group = _group(tmp_path)
    await TTTRecordingSink(client, "cam").recording_found(str(group), [_file()])
    client.get_team_assignments.return_value = [
        {"team_id": "team-2"},
        {"team_id": "team-1"},
    ]
    ok = await TTTRecordingSink(client, "cam", team_id="team-2").phases(
        str(group), {"times": {"kickoff": 45.0}, "source": "human"}
    )
    assert ok is True
    client.get_game_sessions.assert_called_once_with(
        team_id="team-1", recording_group_dir=group.name
    )
    args, kwargs = client.update_game_session_phases.call_args
    assert args == ("sess-1",)
    assert kwargs["phase_kickoff_offset"] == 45.0


@pytest.mark.asyncio
async def test_phases_without_a_session_or_times_write_nothing(tmp_path):
    client = _client()
    sink = TTTRecordingSink(client, "cam")
    assert await sink.phases("grp", {"times": {}}) is False
    client.get_game_sessions.return_value = []
    assert await sink.phases("grp", {"times": {"end": 5.0}}) is False
    client.update_game_session_phases.assert_not_called()


@pytest.mark.asyncio
async def test_phase_verdicts(tmp_path):
    client = _client()
    sink = TTTRecordingSink(client, "cam")
    assert await sink.phase_verified("grp", "halftime", "correct") is True
    assert client.update_game_session_phases.call_args.kwargs == {
        "phase_halftime_verified": "correct"
    }
    assert await sink.phase_verified("grp", "nonsense", "correct") is False
    assert await sink.phase_verified("grp", "end", "maybe") is False


@pytest.mark.asyncio
async def test_session_errors_are_swallowed():
    client = _client()
    client.update_game_session_phases.side_effect = RuntimeError("500")
    assert (
        await TTTRecordingSink(client, "cam").phases("grp", {"times": {"end": 1.0}})
        is False
    )


@pytest.mark.asyncio
async def test_recordings_are_reported_under_the_camera_that_recorded_them(tmp_path):
    from video_grouper.integrations.ttt_cameras import TTTCameraIds

    cameras = TTTCameraIds(None, "typed")
    cameras.update({"front": "c-front", "back": "c-back"})
    client = _client()
    sink = TTTRecordingSink(client, cameras=cameras)
    await sink.recording_found(str(_group(tmp_path)), [_file()], camera="back")
    assert client.register_recordings.call_args.args[0] == "c-back"


@pytest.mark.asyncio
async def test_a_camera_ttt_refused_is_not_reported_under_another_id(tmp_path, caplog):
    import logging

    from video_grouper.integrations.ttt_cameras import TTTCameraIds

    cameras = TTTCameraIds(None, "typed")
    cameras.update({"front": "c-front"})  # "back" was refused at registration
    client = _client()
    sink = TTTRecordingSink(client, cameras=cameras)
    with caplog.at_level(logging.INFO):
        for _ in range(3):
            await sink.recording_found(str(tmp_path), [_file()], camera="back")
    client.register_recordings.assert_not_called()
    logged = [r for r in caplog.records if "has no TTT camera id" in r.message]
    assert len(logged) == 1 and "back" in logged[0].message


# -- an expired access token is refreshed, not read as signed out -------------


@pytest.mark.asyncio
async def test_an_expired_token_is_refreshed_and_phases_are_written(expired_ttt):
    expired_ttt.routes[("GET", "/api/device-link/me")] = [{"team_id": "team-1"}]
    expired_ttt.routes[("GET", "/api/game-sessions")] = [{"id": "sess-1"}]
    expired_ttt.routes[("PATCH", "/api/internal/game-sessions/sess-1/phases")] = {}
    sink = TTTRecordingSink(expired_ttt.client, camera_id="cam-1")
    payload = {"times": {"kickoff": 12.0}, "ok": True}
    assert await sink.phases("/s/grp-1", payload) is True
    (patch,) = expired_ttt.calls("PATCH", "/api/internal/game-sessions/sess-1/phases")
    assert json.loads(patch.content)["phase_kickoff_offset"] == 12.0
    assert expired_ttt.refreshes == 1


@pytest.mark.asyncio
async def test_registers_files_under_this_installs_id(tmp_path):
    """The install that downloads a recording holds its footage; TTT gives it the
    reels cut from it."""
    group = _group(tmp_path)
    client = _client()
    sink = TTTRecordingSink(client, "cam-1", machine_id="m-1")
    await sink.recording_found(str(group), [_file()])
    assert client.register_recordings.call_args.args[3] == "m-1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, shared_step, publishes",
    [
        ("pipeline_complete", False, True),  # past the schedule step before sharing
        ("pipeline_complete", True, False),  # sharing decides it: waits for a choice
        ("combined", False, False),  # at the schedule step now: waits
        ("pending", False, False),  # not there yet: waits
    ],
)
async def test_turning_on_shared_routing_does_not_strand_a_group_already_routed(
    tmp_path, status, shared_step, publishes
):
    """Holistic review F1: a group past the schedule step when shared routing was
    turned on keeps the destination it got then; it isn't left waiting forever for
    a choice that is only made at that step."""
    from video_grouper.models import DirectoryState, RecordingFile

    group = _group(tmp_path)
    client = _client()
    client.get_camera_recording.return_value = {
        "id": "rec-1",
        "team_id": "team-1",
        "camera_id": "cam",
        "file_group": group.name,
    }
    (group / "match_info.ini").write_text(
        f"[MATCH]\nfull_capture = true\nttt_game_id = game-id\n"
        f"ttt_team_id = team-1\nttt_endpoint = {client.api_base_url}\n",
        encoding="utf-8",
    )
    state = DirectoryState(str(group))
    file = RecordingFile(datetime(2026, 6, 1, 10), datetime(2026, 6, 1, 11), "a.mp4")
    await state.add_file(file.file_path, file)
    await state.update_group_status(status)
    if shared_step:
        state.mark_shared_routing()
    sink = TTTRecordingSink(
        client,
        "cam",
        team_id="team-1",
        storage_path=str(tmp_path),
        shared_routing=True,
    )
    assert await sink.prepare_publication(str(group)) is publishes


@pytest.mark.asyncio
async def test_an_unregistered_recordings_publication_waits_in_the_retry_queue(
    tmp_path,
):
    """Holistic review F4: a group TTT never registered (it was unreachable) used
    to send its publication directly and drop it on failure, then complete and be
    archived without it. It is queued and sent once TTT answers."""
    client = _client()
    sink = TTTRecordingSink(client, "cam", storage_path=str(tmp_path))
    group = _group(tmp_path)  # no ttt_recording_id / scope
    client.ensure_signed_in.return_value = False
    await sink.published(
        str(group), "https://youtu.be/abcdefghijk", datetime(2026, 6, 1, 10)
    )
    client.auto_match_video.assert_not_called()
    queue = tmp_path / "ttt" / "recording-publications.json"
    assert len(json.loads(queue.read_text())) == 1

    client.ensure_signed_in.return_value = True
    await sink.retry_publications()
    assert client.auto_match_video.call_args.args[:2] == (
        "team-1",
        "https://youtu.be/abcdefghijk",
    )
    assert json.loads(queue.read_text()) == {}
