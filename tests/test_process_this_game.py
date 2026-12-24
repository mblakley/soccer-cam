""" "Process this game": a recording without a known game goes on with the details
someone gives on the status page, once, whatever arrives later."""

import asyncio
import configparser
import json
from datetime import datetime, time, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from video_grouper.models import MatchInfo
from video_grouper.schedule.base import ScheduledGame
from video_grouper.task_processors import phase_game_start
from video_grouper.task_processors.ntfy_processor import NtfyProcessor
from video_grouper.task_processors.services.match_info_service import MatchInfoService
from video_grouper.task_processors.services.ntfy_service import NtfyService
from video_grouper.task_processors.tasks.ntfy import GameStartTask
from video_grouper.task_processors.tasks.video import TrimTask
from video_grouper.task_processors.video_processor import VideoProcessor
from video_grouper.tray import waiting_games
from video_grouper.utils.config import (
    Config,
    NtfyConfig,
    StorageConfig,
    TTTConfig,
    save_config,
)
from video_grouper.web import game_details
from video_grouper.web.auth_server import create_app

LOCAL = "http://localhost:8765"
GROUP = "2026.10.03-09.41.00"
OTHER = "2026.10.04-12.00.00"
FORM = {"my_team": "Hawks", "opponent": "Falcons", "location": "Away", "kickoff": ""}


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real files: this is about what is saved where."""
    yield


def _recording(
    storage: Path, name: str = GROUP, minutes: tuple[int, ...] = (30, 30)
) -> Path:
    group = storage / name
    group.mkdir()
    start = game_details.group_start(name)
    files = {}
    for i, length in enumerate(minutes):
        end = start + timedelta(minutes=length)
        path = f"{name}/{i}.mp4"
        files[path] = {
            "file_path": path,
            "start_time": start.isoformat(),
            "end_time": end.isoformat(),
            "status": "downloaded",
        }
        start = end
    (group / "state.json").write_text(
        json.dumps({"status": "combined", "files": files})
    )
    (group / "combined.mp4").write_bytes(b"video")
    return group


def _status(group: Path, status: str) -> None:
    state = json.loads((group / "state.json").read_text("utf-8"))
    (group / "state.json").write_text(json.dumps({**state, "status": status}))


def _config(storage: Path, *, trim_end: bool = False) -> Config:
    config = Config(storage=StorageConfig(path=str(storage)))
    config.setup.onboarding_completed = True
    config.processing.trim_end_enabled = trim_end
    config.ntfy = NtfyConfig(enabled=True, topic="t")
    return config


def _client(storage: Path, resume=None, cancel=None, ttt=None) -> TestClient:
    path = storage / "config.ini"
    save_config(_config(storage), path)
    app = create_app(
        ttt or TTTConfig(),
        str(storage),
        config_path=path,
        resume_recording=resume,
        cancel_questions=cancel,
    )
    return TestClient(app, base_url=LOCAL, headers={"origin": LOCAL})


def _send(client: TestClient, name: str = GROUP, **changes):
    return client.post(
        f"/recordings/{name}/details", data=FORM | changes, follow_redirects=False
    )


def _match(group: Path) -> MatchInfo:
    info = MatchInfo.from_file(str(group / "match_info.ini"))
    assert info
    return info


def _video(storage: Path, *, trim_end: bool = False) -> VideoProcessor:
    video = VideoProcessor(
        str(storage), _config(storage, trim_end=trim_end), MagicMock()
    )
    video.save_state = AsyncMock(return_value=True)
    return video


def _queued(video: VideoProcessor) -> list[TrimTask]:
    return [item for _, _, item in video._items_by_key.values()]


class _Schedule:
    """A schedule whose answer can be held back."""

    name, priority, enabled, exclusive, authoritative = "s", 1, True, False, False
    lookup_failed = False

    def __init__(self, during=lambda: None):
        self.during = during

    def find_game_for_group(self, start, end, group_dir):
        self.during()
        return ScheduledGame(
            source="s", team_name="Hawks", opponent="Tigers", location="Field 3"
        )


# ---- No schedule, no phone ------------------------------------------------------


@pytest.mark.parametrize("trim_end", [False, True])
def test_without_a_kickoff_the_whole_recording_is_processed(tmp_path, trim_end):
    group = _recording(tmp_path)
    video = _video(tmp_path, trim_end=trim_end)
    with _client(tmp_path, video._on_combine_complete) as client:
        page = client.get("/").text
        assert f'href="/recordings/{GROUP}/details">Process this game' in page
        assert page.index("Process this game") < page.index("Process as a test")
        assert "Process this game" in client.get(f"/recordings/{GROUP}/details").text
        assert _send(client).status_code == 303
        assert "Process this game" not in client.get("/").text
    (task,) = _queued(video)
    assert (task.start_time, task.end_time) == ("00:00:00", None)
    info = _match(group)
    assert (info.my_team_name, info.opponent_team_name) == ("Hawks", "Falcons")
    assert info.location == "Away" and not info.full_capture


def test_a_kickoff_starts_the_video_a_minute_earlier(tmp_path):
    group = _recording(tmp_path)
    with _client(tmp_path) as client:
        assert _send(client, kickoff="10:00").status_code == 303
    assert _match(group).start_time_offset == "00:18:00"


def test_team_and_opponent_are_needed(tmp_path):
    group = _recording(tmp_path)
    with _client(tmp_path) as client:
        for missing in ({"opponent": " "}, {"my_team": ""}, {"opponent": "unknown"}):
            answer = _send(client, **missing)
            assert answer.status_code == 422
            assert "Enter your team and the opponent" in answer.text
    assert not (group / "match_info.ini").exists()


def test_names_are_kept_as_typed(tmp_path):
    group = _recording(tmp_path)
    with _client(tmp_path) as client:
        _send(client, my_team="100%  Łódź", opponent='<b>"São"</b>')
        assert "<b>" not in client.get("/").text
    info = _match(group)
    assert info.my_team_name == "100% Łódź"
    assert info.opponent_team_name == '<b>"São"</b>'


@pytest.mark.parametrize(
    ("encoding", "name"), [("cp1252", "São"), ("utf-8", "S\ufffdo")]
)
def test_a_file_from_an_older_version_is_still_read(tmp_path, encoding, name):
    path = tmp_path / "match_info.ini"
    path.write_bytes("[MATCH]\nmy_team_name = São\n".encode("cp1252"))
    with patch("locale.getencoding", return_value=encoding):
        info = MatchInfo.from_file(str(path))
    assert info and info.my_team_name == name


# ---- The kickoff time -----------------------------------------------------------


@pytest.mark.parametrize("kickoff", ["09:40", "10:42", "22:00"])
def test_a_time_outside_the_recording_is_explained(tmp_path, kickoff):
    group = _recording(tmp_path)
    resume = AsyncMock()
    with _client(tmp_path, resume) as client:
        answer = _send(client, kickoff=kickoff)
    assert answer.status_code == 422
    assert "isn&#x27;t in this recording" in answer.text
    assert 'value="Falcons"' in answer.text  # nothing to type again
    assert not (group / "match_info.ini").exists()
    resume.assert_not_awaited()


@pytest.mark.parametrize(
    ("kickoff", "offset"),
    [("23:45", "00:14:00"), ("00:10", "00:39:00"), ("00:59", "01:28:00")],
)
def test_a_recording_over_midnight(tmp_path, kickoff, offset):
    group = _recording(tmp_path, "2026.10.03-23.30.00", (60, 30))
    with _client(tmp_path) as client:
        assert (
            "23:30&ndash;01:00" in client.get(f"/recordings/{group.name}/details").text
        )
        assert _send(client, group.name, kickoff=kickoff).status_code == 303
    assert _match(group).start_time_offset == offset


def test_a_pause_in_the_recording_is_not_counted():
    day = datetime(2026, 10, 3)
    spans = [
        (day.replace(hour=9), day.replace(hour=9, minute=30), 0.0),
        (day.replace(hour=10), day.replace(hour=11), 1800.0),
    ]
    assert game_details.start_offset(spans, time(10, 10)) == "00:39:00"
    assert game_details.start_offset(spans, time(9, 45)) == "00:29:00"


def test_the_minute_the_recording_began_counts():
    start = datetime(2026, 10, 3, 9, 41, 30)
    spans = [(start, start + timedelta(hours=1), 0.0)]
    assert game_details.start_offset(spans, time(9, 41)) == "00:00:00"


def test_without_file_times_the_videos_length_is_used(tmp_path):
    group = _recording(tmp_path, minutes=())
    length = AsyncMock(return_value=3600.0)
    with (
        patch("video_grouper.utils.ffmpeg_utils.get_video_duration", length),
        _client(tmp_path) as client,
    ):
        assert _send(client, kickoff="12:00").status_code == 422
        assert _send(client, kickoff="10:00").status_code == 303
    assert _match(group).start_time_offset == "00:18:00"


# ---- A schedule -----------------------------------------------------------------


def test_a_schedule_that_came_first_fills_the_form(tmp_path):
    group = _recording(tmp_path)
    service = MatchInfoService([_Schedule()], MagicMock())
    asyncio.run(service.populate_match_info_from_apis(str(group)))
    with _client(tmp_path) as client:
        page = client.get(f"/recordings/{GROUP}/details").text
    for known in ("Hawks", "Tigers", "Field 3"):
        assert f'value="{known}"' in page


def test_the_last_games_team_is_offered(tmp_path):
    _recording(tmp_path)
    old = _recording(tmp_path, "2026.09.26-09.00.00")
    (old / "match_info.ini").write_text("[MATCH]\nmy_team_name = Hawks\n")
    test = _recording(tmp_path, "2026.10.01-09.00.00")
    (test / "match_info.ini").write_text("[MATCH]\nmy_team_name = Camera Test\n")
    with _client(tmp_path) as client:
        assert 'value="Hawks"' in client.get(f"/recordings/{GROUP}/details").text


def test_a_schedule_answering_after_the_form_changes_nothing(tmp_path):
    group = _recording(tmp_path)
    with _client(tmp_path) as client:

        def form_first():
            assert _send(client, kickoff="10:00").status_code == 303

        service = MatchInfoService([_Schedule(form_first)], MagicMock())
        asyncio.run(service.populate_match_info_from_apis(str(group)))
        asyncio.run(service.populate_match_info_from_apis(str(group)))
    info = _match(group)
    assert (info.opponent_team_name, info.location) == ("Falcons", "Away")
    assert info.start_time_offset == "00:18:00"


@pytest.mark.parametrize(("opponent", "kept"), [("Tigers", "g-1"), ("Falcons", "")])
def test_another_opponent_is_another_game(tmp_path, opponent, kept):
    group = _recording(tmp_path)
    (group / "match_info.ini").write_text(
        "[MATCH]\nopponent_team_name = Tigers\nttt_game_id = g-1\nttt_team_id = t\n"
    )
    with _client(tmp_path) as client:
        _send(client, opponent=opponent)
    assert _match(group).ttt_game_id == kept


def test_shared_teams_keep_choose_game(tmp_path):
    _recording(tmp_path)
    ttt = TTTConfig(enabled=True, shared_team_ids=["a", "b"])
    with _client(tmp_path, ttt=ttt) as client:
        assert "Process this game" not in client.get("/").text
        assert _send(client).status_code == 409
        assert client.get("/api/waiting-games").json() == {"waiting": []}


# ---- The phone ------------------------------------------------------------------


@pytest.fixture
def phone(tmp_path):
    """The real question queue, with what it sends in ``sent``."""
    config = _config(tmp_path)
    service = NtfyService(config.ntfy, str(tmp_path))
    service.sent = []

    async def send(**message):
        service.sent.append(message)
        return True

    service.send_notification = send
    video = _video(tmp_path)
    matches = MatchInfoService([], service)
    processor = NtfyProcessor(str(tmp_path), config, service, matches, 30, video)
    service.completion_callback = processor._check_match_info_completion
    return processor


def _question(phone: NtfyProcessor, group: Path) -> GameStartTask:
    return GameStartTask(
        str(group), phone.config, phone.ntfy_service, "none.mp4", "05:00", 300
    )


async def _asked(phone: NtfyProcessor, count: int) -> None:
    async with asyncio.timeout(5):
        while len(phone.ntfy_service.sent) < count or not phone._response_events:
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("route", ["details", "test-recording"])
@pytest.mark.asyncio
async def test_a_late_phone_answer_changes_nothing(tmp_path, phone, route):
    group, other = _recording(tmp_path), _recording(tmp_path, OTHER)
    first = asyncio.create_task(phone.process_item(_question(phone, group)))
    await _asked(phone, 1)
    old_yes = phone.ntfy_service.sent[0]["actions"][0]["body"]

    with _client(tmp_path, None, phone.cancel_questions) as client:
        answer = client.post(
            f"/recordings/{GROUP}/{route}", data=FORM, follow_redirects=False
        )
        assert answer.status_code == 303
    await asyncio.wait_for(first, 5)  # the next game's question can be asked
    assert not phone.ntfy_service.is_waiting_for_input(str(group))
    saved = (group / "match_info.ini").read_text("utf-8")

    second = asyncio.create_task(phone.process_item(_question(phone, other)))
    await _asked(phone, 2)
    await phone.ntfy_service.process_response(old_yes)
    assert (group / "match_info.ini").read_text("utf-8") == saved
    assert not (other / "match_info.ini").exists()  # nor is it the other game's
    assert phone.ntfy_service.is_waiting_for_input(str(other))
    assert not _queued(phone.video_processor)

    await phone.ntfy_service.process_response(
        phone.ntfy_service.sent[1]["actions"][0]["body"]
    )
    assert _match(other).start_time_offset == "01:00"
    phone.cancel_questions(str(other))
    await asyncio.wait_for(second, 5)


@pytest.mark.asyncio
async def test_a_question_still_in_the_queue_is_not_asked(tmp_path, phone):
    group = _recording(tmp_path)
    with _client(tmp_path, None, phone.cancel_questions) as client:
        _send(client)
    await phone.process_item(_question(phone, group))
    assert phone.ntfy_service.sent == []


@pytest.mark.asyncio
async def test_a_whistle_found_later_does_not_cut_the_game(tmp_path, phone):
    group = _recording(tmp_path)
    (group / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Hawks\nopponent_team_name = Tigers\nlocation = Home\n"
    )

    async def detect(*args, **kwargs):
        with _client(tmp_path, None, phone.cancel_questions) as client:
            _send(client)
        return {"ko_trustworthy": True, "times": {"kickoff": 1200.0}}

    with (
        patch.object(phase_game_start, "phase_game_start_enabled", lambda c: True),
        patch.object(phase_game_start, "_run_detector", detect),
    ):
        await phone.request_match_info_for_directory(
            str(group), str(group / "combined.mp4"), force=True
        )
    assert _match(group).start_time_offset == "00:00:00"
    assert not _queued(phone.video_processor)
    assert not phone.ntfy_service.is_waiting_for_input(str(group))


# ---- Once -----------------------------------------------------------------------


def test_a_restart_while_the_form_is_open(tmp_path):
    group = _recording(tmp_path)
    with _client(tmp_path) as before:
        assert before.get(f"/recordings/{GROUP}/details").status_code == 200
    resume = AsyncMock()
    with _client(tmp_path, resume) as after:
        assert _send(after).status_code == 303
    resume.assert_awaited_once_with(str(group.resolve()))


def test_sending_the_form_twice_processes_it_once(tmp_path):
    group = _recording(tmp_path)
    resume = AsyncMock()
    with _client(tmp_path, resume) as client:
        _send(client)
        again = _send(client, opponent="Tigers")
        assert again.status_code == 409 and "see its progress" in again.text
        assert client.get(f"/recordings/{GROUP}/details").status_code == 409
        _status(group, "trimmed")
        assert _send(client).status_code == 409
    resume.assert_awaited_once()
    assert _match(group).opponent_team_name == "Falcons"


@pytest.mark.asyncio
async def test_a_game_that_is_cut_is_not_cut_again(tmp_path):
    group = _recording(tmp_path)
    with _client(tmp_path) as client:
        _send(client)
    video = _video(tmp_path)
    task = TrimTask.from_match_info(str(group), _match(group))
    with patch.object(TrimTask, "execute", AsyncMock(return_value=False)) as cut:
        for status, cuts in [
            ("combined", 1),
            ("trimmed", 1),
            ("complete", 1),
            ("combined", 2),  # restarted from Trim on the status page
        ]:
            _status(group, status)
            await video.process_item(task)
            assert cut.await_count == cuts, status


def test_a_bad_name_is_refused(tmp_path):
    with _client(tmp_path) as client:
        assert _send(client, "2026.10.03").status_code == 400
        assert _send(client, "2026.01.01-00.00.00").status_code == 404


def test_an_unreadable_file_is_explained(tmp_path):
    group = _recording(tmp_path)
    (group / "match_info.ini").write_text("[MATCH]\na = 1\n[MATCH]\nb = 2\n")
    with _client(tmp_path) as client:
        answer = _send(client)
    assert answer.status_code == 422 and "match_info.ini" in answer.text


def test_the_file_can_be_read_by_the_other_readers(tmp_path):
    group = _recording(tmp_path)
    with _client(tmp_path) as client:
        _send(client, my_team="50% Łódź")
    parser = configparser.ConfigParser()
    parser.read(group / "match_info.ini", encoding="utf-8")
    assert parser["MATCH"]["my_team_name"] == "50% Łódź"


# ---- The tray -------------------------------------------------------------------


def test_the_tray_asks_which_games_wait(tmp_path):
    _recording(tmp_path)
    done = _recording(tmp_path, OTHER)
    _status(done, "complete")
    with _client(tmp_path) as client:
        assert client.get("/api/waiting-games").json() == {"waiting": [GROUP]}
        _send(client)
        assert client.get("/api/waiting-games").json() == {"waiting": []}


def test_each_recording_is_told_once_even_after_a_restart(tmp_path):
    said: list[list[str]] = []

    def tray(*answers):
        poller = waiting_games.WaitingGamesPoller(
            lambda: "", said.append, tmp_path / "told" / "games.json"
        )
        for answer in answers:
            poller.look(answer)

    tray([GROUP])  # the schedule may still find it
    assert said == []
    tray([GROUP], [GROUP], [GROUP])
    assert said == [[GROUP]]
    tray([GROUP], [GROUP], [GROUP, OTHER], [GROUP, OTHER], [], [GROUP], [GROUP])
    assert said == [[GROUP], [OTHER]]


def test_the_message_names_the_recording_and_opens_its_form():
    title, text, page = waiting_games.message([GROUP])
    assert title == "A game is waiting for details"
    assert "Saturday 3 October, 09:41" in text
    assert page == f"/recordings/{GROUP}/details"
    assert waiting_games.message([GROUP, OTHER])[2] == "/#games"
