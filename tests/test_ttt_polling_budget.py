"""An install with nothing to do runs around the clock, so what it asks TTT
while idle is a budget: a recording with no scheduled game is looked up less and
less often, and a reel this install can't render is not fetched again on every
work poll."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest

from video_grouper.integrations.work.fake import FakeWorkSource
from video_grouper.task_processors.highlight_reel_processor import (
    HighlightReelProcessor,
)
from video_grouper.task_processors.services import schedule_service
from video_grouper.task_processors.services.match_info_service import MatchInfoService
from video_grouper.task_processors.services.schedule_service import ScheduleService
from video_grouper.task_processors.tasks.ttt.highlight_reel_task import (
    HighlightReelTask,
)


def _reel_processor(tmp_path, clips):
    work = FakeWorkSource(details={"r1": {"clips": clips}})
    processor = HighlightReelProcessor(
        str(tmp_path), MagicMock(), work=work, youtube_uploader=MagicMock()
    )
    clock = [0.0]
    processor._clock = lambda: clock[0]
    return processor, work, clock


async def _run(processor, **payload):
    # The fields TTT's pending-reel listing carries (it has no updated_at).
    reel = {"id": "r1", "retry_count": 0, "rerender_requested": False, **payload}
    await processor.process_item(HighlightReelTask(ttt_id="r1", payload=reel))


@pytest.mark.asyncio
async def test_a_reel_with_no_local_footage_is_not_fetched_every_tick(tmp_path):
    clip = {"id": "k1", "recording_group_dir": None}
    processor, work, clock = _reel_processor(tmp_path, [clip])
    for _ in range(5):
        await _run(processor)
    assert len(work.called("details")) == 1
    assert len(work.called("blocked")) == 1

    await _run(processor, retry_count=1)  # the reel was retried
    assert len(work.called("details")) == 2

    clock[0] += processor.unrenderable_recheck_seconds
    await _run(processor, retry_count=1)
    assert len(work.called("details")) == 3


@pytest.mark.asyncio
async def test_a_reel_is_fetched_as_soon_as_its_footage_turns_up(tmp_path, monkeypatch):
    clip = {"id": "k1", "recording_group_dir": "2026.01.01-10.00.00"}
    processor, work, _ = _reel_processor(tmp_path, [clip])
    sources = [None]
    monkeypatch.setattr(processor, "_clip_source", lambda c: sources[0])
    await _run(processor)
    await _run(processor)
    assert len(work.called("details")) == 1
    sources[0] = "game-raw.mp4"
    await _run(processor)
    assert len(work.called("details")) == 2


@pytest.mark.asyncio
async def test_periodic_lookups_for_a_recording_with_no_game_back_off(
    tmp_path, monkeypatch
):
    service = MatchInfoService([], MagicMock())
    clock = [0.0]
    service._clock = lambda: clock[0]
    end = datetime.now()
    timespan = [(end - timedelta(hours=1), end)]
    monkeypatch.setattr(service, "_get_recording_timespan", lambda d: timespan[0])
    lookups = []
    monkeypatch.setattr(service, "find_game", lambda *a, **k: lookups.append(clock[0]))

    # A day of the state audit's once-a-minute calls: hourly, not 1440 times.
    for _ in range(24 * 60):
        await service.populate_match_info_from_apis(str(tmp_path), periodic=True)
        clock[0] += 60
    assert lookups[:5] == [0, 60, 180, 420, 900]
    assert len(lookups) <= 30

    before = len(lookups)
    await service.populate_match_info_from_apis(str(tmp_path))  # not periodic
    assert len(lookups) == before + 1
    # More footage changes the timespan: ask again at once.
    timespan[0] = (timespan[0][0], end + timedelta(minutes=5))
    await service.populate_match_info_from_apis(str(tmp_path), periodic=True)
    assert len(lookups) == before + 2


@pytest.mark.asyncio
async def test_an_old_recording_with_no_game_is_asked_about_daily(
    tmp_path, monkeypatch
):
    service = MatchInfoService([], MagicMock())
    clock = [0.0]
    service._clock = lambda: clock[0]
    end = datetime.now() - timedelta(days=90)
    monkeypatch.setattr(
        service, "_get_recording_timespan", lambda d: (end - timedelta(hours=1), end)
    )
    lookups = []
    monkeypatch.setattr(service, "find_game", lambda *a, **k: lookups.append(clock[0]))
    for _ in range(7 * 24 * 60):
        await service.populate_match_info_from_apis(str(tmp_path), periodic=True)
        clock[0] += 60
    assert len(lookups) <= 12  # 1h, 2h, 4h ... then daily, over 7 days


class _Client:
    """A signed-in TTT client with one managed team, counting requests."""

    api_base_url = "https://ttt.example"

    def __init__(self):
        self.calls = []
        self.games = []

    def current_user_id(self):
        return "u1"

    def get_team_assignments(self):
        self.calls.append("me")
        return [{"team_id": "t1", "team_name": "Team", "role": "camera_manager"}]

    def get_schedule(self, team_id, **_):
        self.calls.append("schedule")
        return list(self.games)


def _schedule(tmp_path, monkeypatch, games=()):
    """A schedule service and a lookup for one recording in it."""
    # conftest's autouse mock_file_system patches parts of os; the directory
    # state is faked rather than written.
    state = MagicMock()
    state.ttt_recording_scope = None
    monkeypatch.setattr(
        schedule_service, "DirectoryState", lambda *args, **kwargs: state
    )
    (tmp_path / "ttt").mkdir()
    client = _Client()
    client.games = list(games)
    config = MagicMock()
    config.ttt.team_id = ""
    config.app.timezone = "America/New_York"
    service = ScheduleService(str(tmp_path), config, client)
    window = (
        datetime(2026, 1, 1, 15, tzinfo=UTC),
        datetime(2026, 1, 1, 16, tzinfo=UTC),
    )
    service._recording_windows = lambda state: [window]

    def find(unique):
        return service.find_game_for_recording(
            datetime(2026, 1, 1, 10),
            datetime(2026, 1, 1, 11),
            group_dir=str(tmp_path / "2026.01.01-10.00.00"),
            require_unique_overlap=unique,
        )

    return client, find, service


_GAME = {
    "game_id": "g1",
    "start_time": "2026-01-01T15:00:00+00:00",
    "end_time": "2026-01-01T16:00:00+00:00",
}


def test_a_unique_overlap_lookup_asks_for_the_teams_once(tmp_path, monkeypatch):
    client, find, _ = _schedule(tmp_path, monkeypatch, games=[_GAME])
    assert find(True)["game_id"] == "g1"
    assert client.calls == ["me", "schedule"]


@pytest.mark.asyncio
async def test_reels_no_longer_listed_are_forgotten(tmp_path):
    clip = {"id": "k1", "recording_group_dir": None}
    processor, _, clock = _reel_processor(tmp_path, [clip])
    processor._remember_unrenderable({"id": "gone"}, [clip])
    clock[0] += processor.unrenderable_recheck_seconds
    await _run(processor)
    assert list(processor._unrenderable) == ["r1"]


@pytest.mark.asyncio
async def test_a_lookup_that_could_not_be_answered_is_retried_soon(
    tmp_path, monkeypatch
):
    source = MagicMock(enabled=True, exclusive=False, priority=0, lookup_failed=True)
    source.name = "TTT"
    source.find_game_for_group.return_value = None
    service = MatchInfoService([source], MagicMock())
    clock = [0.0]
    service._clock = lambda: clock[0]
    end = datetime.now()
    monkeypatch.setattr(
        service, "_get_recording_timespan", lambda d: (end - timedelta(hours=1), end)
    )
    for _ in range(3 * 60):
        await service.populate_match_info_from_apis(str(tmp_path), periodic=True)
        clock[0] += 60
    # 1, 2, 4, 8 minutes, then every ten.
    assert source.find_game_for_group.call_count >= 20


def test_an_unreachable_schedule_is_not_reported_as_no_game(tmp_path, monkeypatch):
    client, find, service = _schedule(tmp_path, monkeypatch)
    assert find(True) is None
    assert service.lookup_failed is False
    client.get_schedule = MagicMock(side_effect=OSError("timed out"))
    assert find(True) is None
    assert service.lookup_failed is True
