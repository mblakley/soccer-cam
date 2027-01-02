"""Tests for ScheduleService — TTT schedule cache and recording auto-match."""

import json
from datetime import datetime
from unittest.mock import MagicMock

import pytest

from video_grouper.models import DirectoryState, RecordingFile
from video_grouper.task_processors.services.schedule_service import ScheduleService
from video_grouper.utils.recording_timeline import save_media_spans


def _mk_client(team_id="team-1", schedule=None):
    client = MagicMock()
    client.get_team_assignments.return_value = [{"team_id": team_id}]
    client.get_schedule.return_value = schedule or []
    return client


def _mk_service(tmp_path, client=None, config=None):
    if client is None:
        client = _mk_client()
    if config is None:
        config = MagicMock()
        config.ttt.team_name = ""
    if not isinstance(config.ttt.team_id, str):
        config.ttt.team_id = ""
    return ScheduleService(str(tmp_path), config, client)


# ---------------------------------------------------------------------------
# refresh()
# ---------------------------------------------------------------------------


def test_refresh_writes_json_and_returns_true(tmp_path):
    games = [
        {
            "id": "g1",
            "start_time": "2026-06-01T10:00:00",
            "end_time": "2026-06-01T12:00:00",
            "opponent_name": "Rivals",
        }
    ]
    client = _mk_client(team_id="team-1", schedule=games)
    svc = _mk_service(tmp_path, client)

    result = svc.refresh()

    assert result is True
    cache = tmp_path / "ttt" / "schedule_team-1.json"
    assert cache.exists()
    saved = json.loads(cache.read_text())
    assert saved == games


def test_refresh_returns_false_on_client_error(tmp_path):
    client = _mk_client()
    client.get_schedule.side_effect = Exception("network failure")
    svc = _mk_service(tmp_path, client)

    result = svc.refresh()  # must not raise

    assert result is False


def test_refresh_returns_false_when_no_team_id(tmp_path):
    client = MagicMock()
    client.get_team_assignments.return_value = []
    svc = _mk_service(tmp_path, client)

    result = svc.refresh()

    assert result is False
    client.get_schedule.assert_not_called()


def test_schedule_uses_the_configured_team_independently_of_assignment_order(tmp_path):
    client = _mk_client()
    client.get_team_assignments.return_value = [
        {"team_id": "team-1", "team_name": "First"},
        {"team_id": "team-2", "team_name": "Selected"},
    ]
    assert not _mk_service(tmp_path, client).refresh()
    client.get_schedule.assert_not_called()

    config = MagicMock()
    config.ttt.team_id = "team-2"
    assert _mk_service(tmp_path, client, config).refresh()
    assert client.get_schedule.call_args.args == ("team-2",)

    client.get_team_assignments.return_value = [{"team_id": "team-1"}]
    client.get_schedule.reset_mock()
    assert not _mk_service(tmp_path, client, config).refresh()
    client.get_schedule.assert_not_called()


def test_schedule_does_not_match_another_teams_registered_group(tmp_path):
    client = _mk_client(team_id="new-team")
    client.api_base_url = "http://127.0.0.1:59836"
    client.get_schedule.return_value = [
        {
            "id": "new-teams-game",
            "start_time": "2026-06-01T10:00:00",
            "end_time": "2026-06-01T12:00:00",
        }
    ]
    service = _mk_service(tmp_path, client)
    assert service.refresh()
    old_group = tmp_path / "2026.06.01-10.00.00"
    old_group.mkdir()
    (old_group / "state.json").write_text(
        json.dumps(
            {
                "files": {},
                "ttt_recording_id": "old-recording",
                "ttt_recording_scope": {
                    "team_id": "old-team",
                    "camera_id": "cam",
                    "endpoint": client.api_base_url,
                },
            }
        )
    )
    start = datetime(2026, 6, 1, 10)
    end = datetime(2026, 6, 1, 12)
    assert service.find_game_for_recording(start, end, group_dir=str(old_group)) is None
    assert service.find_game_for_recording(start, end)["id"] == "new-teams-game"

    client.current_user_id.return_value = "different-user"
    client.get_team_assignments.side_effect = ConnectionError("offline")
    assert service.find_game_for_recording(start, end) is None


def test_a_group_registered_with_the_previous_team_matches_that_teams_schedule(
    tmp_path,
):
    """Review (2026-12-04): the recording team changed after a group was registered
    with the old one. While the manager still manages the old team, the group is
    matched against the old team's schedule instead of being stranded."""
    client = _mk_client(team_id="new-team")
    client.api_base_url = "http://127.0.0.1:59836"
    client.get_team_assignments.return_value = [
        {"team_id": "new-team", "team_name": "New"},
        {"team_id": "old-team", "team_name": "Old"},
    ]
    schedules = {
        "old-team": [
            {
                "id": "old-teams-game",
                "start_time": "2026-06-01T10:00:00",
                "end_time": "2026-06-01T12:00:00",
            }
        ],
        "new-team": [],
    }
    client.get_schedule.side_effect = lambda team, **_: schedules[team]
    config = MagicMock()
    config.ttt.team_name = ""
    config.ttt.team_id = "new-team"
    service = _mk_service(tmp_path, client, config)
    group = tmp_path / "2026.06.01-10.00.00"
    group.mkdir()
    (group / "state.json").write_text(
        json.dumps(
            {
                "files": {},
                "ttt_recording_id": "rec",
                "ttt_recording_scope": {
                    "team_id": "old-team",
                    "camera_id": "cam",
                    "endpoint": client.api_base_url,
                },
            }
        )
    )
    game = service.find_game_for_recording(
        datetime(2026, 6, 1, 10), datetime(2026, 6, 1, 12), group_dir=str(group)
    )
    assert game["id"] == "old-teams-game"
    assert game["team_name"] == "Old"


@pytest.mark.asyncio
async def test_unattended_matching_uses_footage_instead_of_the_group_clock_bounds(
    tmp_path,
):
    group = tmp_path / "2026.06.01-10.00.00"
    group.mkdir()
    state = DirectoryState(str(group), str(tmp_path))
    start = datetime(2026, 6, 1, 10)
    end = datetime(2026, 6, 1, 12, 10)
    for name, lo, hi, skip in [
        ("before.mp4", start, datetime(2026, 6, 1, 10, 10), False),
        ("skipped.mp4", datetime(2026, 6, 1, 11), datetime(2026, 6, 1, 11, 30), True),
        ("after.mp4", datetime(2026, 6, 1, 12), end, False),
    ]:
        file = RecordingFile(lo, hi, name, skip=skip)
        await state.add_file(name, file)
    combined = group / "combined.mp4"
    combined.write_bytes(b"fixture")
    save_media_spans(
        str(combined),
        [
            {
                "file_name": "before.mp4",
                "source_offset": 0.0,
                "video_start": 0.0,
                "duration": 600.0,
            },
            {
                "file_name": "after.mp4",
                "source_offset": 0.0,
                "video_start": 600.0,
                "duration": 600.0,
            },
        ],
    )
    client = _mk_client()
    client.api_base_url = "http://127.0.0.1:59836"
    client.get_team_assignments.return_value = [
        {"team_id": "team-1", "team_name": "First"}
    ]
    client.get_schedule.return_value = [
        {
            "game_id": "gap-game",
            "start_time": "2026-06-01T11:00:00Z",
            "end_time": "2026-06-01T11:30:00Z",
        }
    ]
    config = MagicMock()
    config.app.timezone = "UTC"
    config.recording.min_duration = 60
    service = _mk_service(tmp_path, client, config)
    options = {"group_dir": str(group), "require_unique_overlap": True}
    assert service.find_game_for_recording(start, end, **options) is None
    client.get_schedule.return_value = [
        {
            "game_id": "captured-game",
            "start_time": "2026-06-01T12:01:00Z",
            "end_time": "2026-06-01T12:02:00Z",
        }
    ]
    matched = service.find_game_for_recording(start, end, **options)
    assert matched is not None and matched["game_id"] == "captured-game"
    config.recording.min_duration = 1201
    assert service.find_game_for_recording(start, end, **options) is None


@pytest.mark.asyncio
async def test_shared_camera_checks_every_schedule_and_keeps_review_required(tmp_path):
    group = tmp_path / "2026.06.01-10.00.00"
    group.mkdir()
    state = DirectoryState(str(group), str(tmp_path))
    start, end = datetime(2026, 6, 1, 10), datetime(2026, 6, 1, 11)
    await state.add_file("camera.mp4", RecordingFile(start, end, "camera.mp4"))
    await state.update_group_status("combined")
    combined = group / "combined.mp4"
    combined.write_bytes(b"fixture")
    save_media_spans(
        str(combined),
        [
            {
                "file_name": "camera.mp4",
                "source_offset": 0.0,
                "video_start": 0.0,
                "duration": 3600.0,
            }
        ],
    )
    client = _mk_client()
    client.api_base_url = "http://127.0.0.1:59836"
    client.get_team_assignments.return_value = [
        {"team_id": "team-1", "team_name": "First"},
        {"team_id": "team-2", "team_name": "Second"},
        {"team_id": "not-selected", "team_name": "Unrelated"},
    ]
    game = {
        "game_id": "derby",
        "start_time": "2026-06-01T14:00:00Z",
        "end_time": "2026-06-01T15:00:00Z",
    }
    outcomes = {"team-1": [game], "team-2": ConnectionError("unavailable")}

    def schedule(team, **_):
        result = outcomes[team]
        if isinstance(result, Exception):
            raise result
        return result

    client.get_schedule.side_effect = schedule
    config = MagicMock()
    config.app.timezone = "America/New_York"
    config.recording.min_duration = 60
    config.ttt.shared_team_ids = ["team-1", "team-2"]
    service = _mk_service(tmp_path, client, config)

    assert service.select_shared_game(str(group)) is None
    assert not DirectoryState(str(group)).ttt_shared_game
    assert [item.args[0] for item in client.get_schedule.call_args_list] == [
        "team-1",
        "team-2",
    ]

    outcomes["team-2"] = [game]
    assert service.select_shared_game(str(group)) is None
    assert DirectoryState(str(group)).ttt_game_review_required
    assert {g["ttt_team_id"] for g in service.shared_games_for_review(str(group))} == {
        "team-1",
        "team-2",
    }

    outcomes["team-1"] = []
    assert service.select_shared_game(str(group)) is None
    assert (
        service.select_shared_game(
            str(group), reviewed_team="team-1", reviewed_game="derby"
        )
        is None
    )
    chosen = service.select_shared_game(
        str(group), reviewed_team="team-2", reviewed_game="derby"
    )
    assert chosen["ttt_team_id"] == "team-2"
    assert chosen["game_id"] == "derby"

    client.get_schedule.reset_mock(side_effect=True)
    client.get_schedule.side_effect = ConnectionError("offline after choosing")
    restarted = _mk_service(tmp_path, client, config)
    assert restarted.select_shared_game(str(group)) == chosen
    client.get_schedule.assert_not_called()


# ---------------------------------------------------------------------------
# find_game_for_recording()
# ---------------------------------------------------------------------------


def _seed_cache(tmp_path, team_id, games):
    ttt_dir = tmp_path / "ttt"
    ttt_dir.mkdir(parents=True, exist_ok=True)
    (ttt_dir / f"schedule_{team_id}.json").write_text(json.dumps(games))


def test_find_game_returns_overlapping_game(tmp_path):
    games = [
        {
            "id": "g1",
            "start_time": "2026-06-01T10:00:00",
            "end_time": "2026-06-01T12:00:00",
            "opponent_name": "Rivals",
            "location": "Home",
        }
    ]
    _seed_cache(tmp_path, "team-1", games)
    client = _mk_client(team_id="team-1")
    svc = _mk_service(tmp_path, client)

    # Recording from 10:30 to 11:30 — well within the game window
    result = svc.find_game_for_recording(
        datetime(2026, 6, 1, 10, 30),
        datetime(2026, 6, 1, 11, 30),
    )

    assert result is not None
    assert result["id"] == "g1"
    assert result["source"] == "TTT"
    assert result["team_name"] == ""  # no team_name in config mock


def test_find_game_returns_none_when_no_overlap(tmp_path):
    games = [
        {
            "id": "g1",
            "start_time": "2026-06-01T10:00:00",
            "end_time": "2026-06-01T12:00:00",
            "opponent_name": "Rivals",
        }
    ]
    _seed_cache(tmp_path, "team-1", games)
    client = _mk_client(team_id="team-1")
    svc = _mk_service(tmp_path, client)

    # Recording at 15:30–16:00 — game midpoint is 11:00, distance ~4.5h > 2h guard
    result = svc.find_game_for_recording(
        datetime(2026, 6, 1, 15, 30),
        datetime(2026, 6, 1, 16, 0),
    )

    assert result is None


def test_find_game_returns_none_when_no_cache(tmp_path):
    client = _mk_client(team_id="team-1")
    svc = _mk_service(tmp_path, client)

    result = svc.find_game_for_recording(
        datetime(2026, 6, 1, 10, 30),
        datetime(2026, 6, 1, 11, 30),
    )

    assert result is None


def test_find_game_tags_team_name_from_config(tmp_path):
    games = [
        {
            "id": "g1",
            "start_time": "2026-06-01T10:00:00",
            "end_time": "2026-06-01T12:00:00",
        }
    ]
    _seed_cache(tmp_path, "team-1", games)
    client = _mk_client(team_id="team-1")
    config = MagicMock()
    config.ttt.team_name = "Flash"
    config.ttt.team_id = ""
    svc = ScheduleService(str(tmp_path), config, client)

    result = svc.find_game_for_recording(
        datetime(2026, 6, 1, 10, 30),
        datetime(2026, 6, 1, 11, 30),
    )

    assert result is not None
    assert result["team_name"] == "Flash"


def test_find_game_tags_team_name_from_assignment(tmp_path):
    """The /device-link/me assignment carries team_name; it wins over config."""
    games = [
        {
            "id": "g1",
            "start_time": "2026-06-01T10:00:00",
            "end_time": "2026-06-01T12:00:00",
        }
    ]
    _seed_cache(tmp_path, "team-1", games)
    client = MagicMock()
    client.get_team_assignments.return_value = [
        {"team_id": "team-1", "team_name": "Heat"}
    ]
    config = MagicMock()
    config.ttt.team_name = "ConfigOverride"
    config.ttt.team_id = ""
    svc = ScheduleService(str(tmp_path), config, client)

    result = svc.find_game_for_recording(
        datetime(2026, 6, 1, 10, 30),
        datetime(2026, 6, 1, 11, 30),
    )

    assert result is not None
    assert result["team_name"] == "Heat"  # assignment wins over config fallback


def test_find_game_converts_utc_to_camera_timezone(tmp_path):
    """Regression: TTT serialises game times as UTC (TIMESTAMPTZ); recording times
    are naive camera-local. A 14:00 EDT game arrives as 18:00Z and must be
    converted to 14:00 local — NOT stripped to a naive 18:00 (4h off → never
    matches within the 2-hour proximity guard)."""
    games = [
        {
            "game_id": "g-utc",
            "start_time": "2026-06-01T18:00:00+00:00",  # 14:00 EDT (UTC-4 in June)
            "end_time": "2026-06-01T20:00:00+00:00",  # 16:00 EDT
            "opponent_name": "Rivals",
        }
    ]
    _seed_cache(tmp_path, "team-1", games)
    client = _mk_client(team_id="team-1")
    config = MagicMock()
    config.ttt.team_name = ""
    config.ttt.team_id = ""
    config.app.timezone = "America/New_York"
    svc = ScheduleService(str(tmp_path), config, client)

    # Recording 14:30–15:30 LOCAL — inside the game once the UTC time is
    # converted to EDT. With the old naive strip this returned None.
    result = svc.find_game_for_recording(
        datetime(2026, 6, 1, 14, 30),
        datetime(2026, 6, 1, 15, 30),
    )
    assert result is not None
    assert result["game_id"] == "g-utc"


# ---------------------------------------------------------------------------
# _resolve_team_id()
# ---------------------------------------------------------------------------


def test_resolve_team_id_caches_result(tmp_path):
    client = _mk_client(team_id="team-1")
    svc = _mk_service(tmp_path, client)

    id1 = svc._resolve_team_id()
    id2 = svc._resolve_team_id()

    assert id1 == "team-1"
    assert id2 == "team-1"
    # Should only call the API once
    client.get_team_assignments.assert_called_once()


def test_resolve_team_id_returns_none_on_error(tmp_path):
    client = MagicMock()
    client.get_team_assignments.side_effect = Exception("network error")
    svc = _mk_service(tmp_path, client)

    result = svc._resolve_team_id()

    assert result is None


def test_resolve_team_id_returns_none_when_no_assignments(tmp_path):
    client = MagicMock()
    client.get_team_assignments.return_value = []
    svc = _mk_service(tmp_path, client)

    result = svc._resolve_team_id()

    assert result is None


@pytest.mark.asyncio
async def test_a_combined_video_without_a_timing_sidecar_uses_the_files_times(tmp_path):
    """Review (2026-12-04): a group combined by a version that wrote no timing
    sidecar (or stopped before saving it) is matched on its files' own camera
    times instead of waiting forever for review."""
    group = tmp_path / "2026.06.01-10.00.00"
    group.mkdir()
    state = DirectoryState(str(group), str(tmp_path))
    start, end = datetime(2026, 6, 1, 10), datetime(2026, 6, 1, 11)
    await state.add_file("camera.mp4", RecordingFile(start, end, "camera.mp4"))
    (group / "combined.mp4").write_bytes(b"fixture")  # no .timeline.json
    client = _mk_client()
    client.api_base_url = "http://127.0.0.1:59836"
    client.get_team_assignments.return_value = [{"team_id": "team-1"}]
    client.get_schedule.return_value = [
        {
            "game_id": "the-game",
            "start_time": "2026-06-01T10:15:00Z",
            "end_time": "2026-06-01T10:45:00Z",
        }
    ]
    config = MagicMock()
    config.app.timezone = "UTC"
    config.recording.min_duration = 60
    service = _mk_service(tmp_path, client, config)
    matched = service.find_game_for_recording(
        start, end, group_dir=str(group), require_unique_overlap=True
    )
    assert matched is not None and matched["game_id"] == "the-game"


@pytest.mark.asyncio
async def test_several_games_during_a_recording_are_seen_without_a_request(tmp_path):
    group = tmp_path / "2026.06.01-10.00.00"
    group.mkdir()
    state = DirectoryState(str(group), str(tmp_path))
    start, end = datetime(2026, 6, 1, 10), datetime(2026, 6, 1, 13)
    await state.add_file("camera.mp4", RecordingFile(start, end, "camera.mp4"))
    (group / "combined.mp4").write_bytes(b"fixture")
    games = [
        {"game_id": "1", "start_time": "2026-06-01T10:15:00Z"},  # two hours
        {"game_id": "2", "start_time": "2026-06-01T12:30:00Z"},
        {"game_id": "3", "start_time": "2026-06-01T15:00:00Z"},
    ]
    client = _mk_client(schedule=games)
    client.api_base_url = "http://127.0.0.1:59836"
    config = MagicMock()
    config.app.timezone = "UTC"
    config.recording.min_duration = 60
    service = _mk_service(tmp_path, client, config)
    assert not service.several_games(str(group))  # no schedule yet
    service.refresh()
    asked = len(client.mock_calls)
    assert service.several_games(str(group))
    assert len(client.mock_calls) == asked

    games.pop(1)
    service.refresh(force=True)
    assert not service.several_games(str(group))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("recorded", "several"),
    [
        (("11:20", "12:45"), False),
        (("09:50", "11:25"), False),
        (("09:50", "12:45"), True),
    ],
)
async def test_the_game_before_is_over_when_the_next_one_starts(
    tmp_path, recorded, several
):
    """Two kickoffs close together without an end, and the camera stopped in between."""
    group = tmp_path / "2026.06.01-09.50.00"
    group.mkdir()
    state = DirectoryState(str(group), str(tmp_path))
    start, end = (datetime.fromisoformat(f"2026-06-01T{t}") for t in recorded)
    await state.add_file("camera.mp4", RecordingFile(start, end, "camera.mp4"))
    (group / "combined.mp4").write_bytes(b"fixture")
    client = _mk_client(
        schedule=[
            {"game_id": "1", "start_time": "2026-06-01T10:00:00Z"},
            {"game_id": "2", "start_time": "2026-06-01T11:30:00Z"},
            {"game_id": "3", "start_time": "2026-06-01T11:30:00Z"},  # listed twice
        ]
    )
    client.api_base_url = "http://127.0.0.1:59836"
    config = MagicMock()
    config.app.timezone = "UTC"
    config.recording.min_duration = 60
    service = _mk_service(tmp_path, client, config)
    service.refresh()
    assert service.several_games(str(group)) is several


def test_no_selectable_team_is_not_retried_until_the_setting_changes(tmp_path):
    """Several managed teams and none configured: TTT answered, so asking again every few
    minutes can't help (each ask is a TTT API call). Wait for the team setting to change."""
    client = MagicMock()
    client.get_team_assignments.return_value = [{"team_id": "a"}, {"team_id": "b"}]
    client.get_schedule.return_value = []
    svc = _mk_service(tmp_path, client=client)

    assert svc.refresh() is False
    assert svc.refresh_due() is False
    assert client.get_team_assignments.call_count == 1

    svc._config.ttt.team_id = "b"
    assert svc.refresh_due() is True
    assert svc.refresh() is True
    client.get_schedule.assert_called_once()


def test_unreachable_ttt_is_retried_with_backoff(tmp_path):
    client = MagicMock()
    client.get_team_assignments.side_effect = RuntimeError("offline")
    svc = _mk_service(tmp_path, client=client)
    assert svc.refresh() is False
    assert svc.refresh_due() is False  # backing off, not hammering
