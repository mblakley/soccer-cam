"""The games a person confirmed at Team Tech Tools: asked about rarely, and followed."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from video_grouper.api_integrations.ttt_api import TTTApiError
from video_grouper.integrations.device_link import SCHEDULE, RemoteChanges
from video_grouper.integrations.recordings.sources.ttt import TTTRecordingSink
from video_grouper.models import DirectoryState, MatchInfo
from video_grouper.task_processors.ntfy_processor import NtfyProcessor
from video_grouper.task_processors.services import split_recording
from video_grouper.task_processors.services.confirmed_games import (
    ConfirmedGamesService,
)
from video_grouper.task_processors.services.match_info_service import MatchInfoService
from video_grouper.utils.config import TTTConfig
from video_grouper.utils.recording_timeline import save_media_spans
from video_grouper.web import game_details
from video_grouper.web.auth_server import create_app

URL = "https://ttt.example"
SCOPE = {"endpoint": URL, "team_id": "team-1", "camera_id": "cam-1"}
GROUP = "2026.10.03-09.00.00"
START = datetime(2026, 10, 3, 9)  # New York: 13:00 UTC
FILE_SECONDS = 1800


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real files."""
    yield


def _game(number: int, opponent: str, start: str | None, end: str | None) -> dict:
    return {
        "game_id": f"g{number}",
        "start": f"2026-10-03T{start}:00+00:00" if start else None,
        "end": f"2026-10-03T{end}:00+00:00" if end else None,
        "team_name": "Hawks",
        "opponent_name": opponent,
        "location": "Field 3",
    }


ONE = {"version": 1, "games": [_game(1, "Falcons", None, None)]}
TWO = {
    "version": 7,
    "games": [
        _game(1, "Falcons", "13:10", "14:10"),
        _game(2, "Otters", "14:30", "15:30"),
    ],
}


class _TTT:
    """Team Tech Tools, as agreed."""

    api_base_url = URL

    def __init__(self, confirmed=None, knows=True):
        self.confirmed, self.knows = confirmed, knows
        self.reads = 0
        self.sent: list[list[dict]] = []
        self.refuse: Exception | None = None
        self.now: dict[str, str | None] = {}  # games changed since

    def ensure_signed_in(self):
        return True

    def get_camera_recording(self, recording_id):
        self.reads += 1
        if isinstance(self.confirmed, Exception):
            raise self.confirmed
        row = {"id": recording_id, "file_group": GROUP}
        return {**row, "confirmed_games": self.confirmed} if self.knows else row

    def register_recordings(self, camera_id, team_id, rows, machine_id=None):
        assert (camera_id, team_id) == ("cam-1", "team-1")
        if self.refuse:
            raise self.refuse
        self.sent.append(rows)
        part = rows[0]["split_from"]
        game = self.now.get(part["game_id"], part["game_id"])
        return [
            {
                "id": f"{row['file_group']}/{i}",
                "split_from": {"recording_id": part["recording_id"], "game_id": game},
            }
            for i, row in enumerate(rows)
        ]


def _recording(storage: Path) -> Path:
    group = storage / GROUP
    group.mkdir()
    files, spans = {}, []
    for i in range(6):
        start = START + timedelta(seconds=i * FILE_SECONDS)
        files[f"{GROUP}/{i}.mp4"] = {
            "file_path": f"{GROUP}/{i}.mp4",
            "start_time": start.isoformat(),
            "end_time": (start + timedelta(seconds=FILE_SECONDS)).isoformat(),
            "status": "downloaded",
        }
        spans.append(
            {
                "file_name": f"{i}.mp4",
                "source_offset": 0.0,
                "video_start": float(i * FILE_SECONDS),
                "duration": float(FILE_SECONDS),
            }
        )
    state = {
        "status": "combined",
        "files": files,
        "ttt_recording_id": "rec-1",
        "ttt_recording_scope": SCOPE,
        "ttt_registered_files": [f"{i}.mp4" for i in range(6)],
    }
    (group / "state.json").write_text(json.dumps(state))
    (group / "combined.mp4").write_bytes(b"video")
    save_media_spans(str(group / "combined.mp4"), spans)
    return group


class _Install:
    def __init__(self, storage: Path, ttt: _TTT, *, cutting=False, several=False):
        self.changes = RemoteChanges()
        self.changes.note(1, 1)
        self.resume = AsyncMock()
        self.several = several
        self.phone = MagicMock(tell=AsyncMock(return_value=True))
        self.sink = TTTRecordingSink(
            ttt, storage_path=str(storage), machine_id="pc", timezone="America/New_York"
        )
        self.service = ConfirmedGamesService(
            storage,
            self.sink,
            self.changes,
            timezone="America/New_York",
            resume=self.resume,
            cutting=lambda group_dir: cutting,
            several=lambda group_dir: self.several,
            cancel_questions=self.phone.cancel_questions,
            allow_questions=self.phone.allow_questions,
            notify=self.phone.tell,
        )

    def resumed(self) -> list[str]:
        return [Path(call.args[0]).name for call in self.resume.await_args_list]


def _match(group: Path) -> MatchInfo:
    info = MatchInfo.from_file(str(group / "match_info.ini"))
    assert info
    return info


def _others(storage: Path) -> list[Path]:
    return sorted(
        d
        for d in storage.iterdir()
        if d.name != GROUP and game_details.GROUP_NAME.fullmatch(d.name)
    )


@pytest.mark.asyncio
async def test_two_confirmed_games_become_two_recordings(tmp_path):
    group, ttt = _recording(tmp_path), _TTT(TWO)
    install = _Install(tmp_path, ttt)
    assert await install.service.follow(str(group))
    (second,) = _others(tmp_path)
    assert second.name == "2026.10.03-10.29.00"  # a minute before the kickoff
    assert install.resumed() == [GROUP, second.name]

    first_match, second_match = _match(group), _match(second)
    assert first_match.start_time_offset == "00:09:00"
    assert first_match.total_duration == "01:02:00"
    assert second_match.start_time_offset == "01:29:00"
    assert [m.ttt_game_id for m in (first_match, second_match)] == ["g1", "g2"]
    assert second_match.end_entered and second_match.opponent_team_name == "Otters"

    first_rows, second_rows = ttt.sent
    assert {r["file_group"] for r in first_rows} == {GROUP}
    assert [r["file_name"] for r in first_rows] == ["0.mp4", "1.mp4", "2.mp4"]
    assert first_rows[0]["recording_start"] == "2026-10-03T09:00:00-04:00"
    assert first_rows[0]["split_from"] == {
        "recording_id": "rec-1",
        "version": 7,
        "game_id": "g1",
        "start": "2026-10-03T09:09:00-04:00",
        "end": "2026-10-03T10:11:00-04:00",
    }
    # What was cut for the second game, in the files it came from.
    assert [
        (r["file_name"], r["recording_start"][11:19], r["recording_end"][11:19])
        for r in second_rows
    ] == [
        ("2.mp4", "10:29:00", "10:30:00"),
        ("3.mp4", "10:30:00", "11:00:00"),
        ("4.mp4", "11:00:00", "11:30:00"),
        ("5.mp4", "11:30:00", "11:31:00"),
    ]
    state = DirectoryState(str(second))
    assert state.ttt_recording_id == f"{second.name}/0"
    assert state.ttt_recording_scope == SCOPE
    # Its publication registers nothing more, and goes to its own recording.
    names = {Path(f.file_path).name for f in state.files.values()}
    assert names <= (state.ttt_registered_files() or set())


@pytest.mark.asyncio
async def test_the_minute_beside_a_game_does_not_reach_into_the_next(tmp_path):
    group = _recording(tmp_path)
    games = [
        _game(1, "Falcons", "13:00", "14:00"),
        _game(2, "Otters", "14:01", "15:00"),
        _game(3, "Crows", "15:00", "15:59"),
    ]
    install = _Install(tmp_path, _TTT({"version": 1, "games": games}))
    assert await install.service.follow(str(group))
    cuts = []
    for folder in (group, *_others(tmp_path)):
        match = _match(folder)
        cuts.append((match.start_time_offset, match.total_duration))
    assert cuts == [
        ("00:00:00", "01:01:00"),
        ("01:01:00", "00:59:00"),
        ("02:00:00", "01:00:00"),
    ]


@pytest.mark.asyncio
async def test_one_confirmed_game_keeps_the_whole_recording(tmp_path):
    group, ttt = _recording(tmp_path), _TTT(ONE)
    install = _Install(tmp_path, ttt)
    assert await install.service.follow(str(group))
    match = _match(group)
    assert (match.start_time_offset, match.end_entered) == ("00:00:00", False)
    assert (match.ttt_game_id, match.ttt_team_id) == ("g1", "team-1")
    assert not ttt.sent and not _others(tmp_path)
    assert install.resumed() == [GROUP]


@pytest.mark.asyncio
async def test_the_game_in_the_answer_counts(tmp_path):
    group, ttt = _recording(tmp_path), _TTT(TWO)
    ttt.now = {"g1": "g9", "g2": None}  # another game chosen; canceled
    await _Install(tmp_path, ttt).service.follow(str(group))
    (second,) = _others(tmp_path)
    assert _match(group).ttt_game_id == "g9"
    assert _match(second).ttt_game_id == ""
    assert _match(second).opponent_team_name == "Otters"


@pytest.mark.asyncio
async def test_a_recording_is_read_once_until_the_counter_moves(tmp_path):
    group, ttt = _recording(tmp_path), _TTT()
    install = _Install(tmp_path, ttt)
    for _ in range(5):
        assert not await install.service.follow(str(group))
    assert ttt.reads == 1
    install.changes.note(2, 1)  # other work changed
    await install.service.follow(str(group))
    assert ttt.reads == 1
    ttt.confirmed = ONE
    install.changes.note(2, 2)
    assert await install.service.follow(str(group))
    assert ttt.reads == 2
    for _ in range(3):
        assert not await install.service.follow(str(group))
    assert ttt.reads == 2


@pytest.mark.asyncio
async def test_nothing_is_read_before_the_first_check_in(tmp_path):
    group, ttt = _recording(tmp_path), _TTT()
    install = _Install(tmp_path, ttt)
    install.service._changes = changes = RemoteChanges()
    assert not await install.service.follow(str(group))
    assert ttt.reads == 0
    changes.note(1, 1)
    await install.service.follow(str(group))
    await install.service.follow(str(group))
    assert ttt.reads == 1


@pytest.mark.asyncio
async def test_a_failed_read_waits_before_the_next(tmp_path):
    group, ttt = _recording(tmp_path), _TTT(OSError("offline"))
    install = _Install(tmp_path, ttt)
    for _ in range(5):
        assert not await install.service.follow(str(group))
    assert ttt.reads == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [TTTApiError("old", status_code=409), OSError("x")])
async def test_games_that_could_not_be_registered_are_read_again(tmp_path, error):
    group, ttt = _recording(tmp_path), _TTT(TWO)
    ttt.refuse = error
    install = _Install(tmp_path, ttt)
    for _ in range(4):
        # Confirmed: no schedule or phone answer may take the recording meanwhile.
        assert await install.service.follow(str(group))
    assert ttt.reads == 1
    assert not _others(tmp_path) and not (group / "match_info.ini").exists()
    ttt.refuse = None
    install.service._watches[GROUP]._retry_at = 0.0
    assert await install.service.follow(str(group))
    assert ttt.reads == 2
    assert [d.name for d in _others(tmp_path)] == ["2026.10.03-10.29.00"]


@pytest.mark.asyncio
async def test_games_outside_the_recording_wait_for_another_answer(tmp_path):
    group = _recording(tmp_path)
    games = [TWO["games"][0], _game(2, "Otters", "20:00", "21:00")]
    ttt = _TTT()
    install = _Install(tmp_path, ttt, several=True)
    assert await install.service.follow(str(group))
    install.phone.tell.reset_mock()
    ttt.confirmed = {"version": 1, "games": games}
    install.changes.note(2, 2)
    for _ in range(3):
        assert await install.service.follow(str(group))
    assert ttt.reads == 2 and not ttt.sent and not _others(tmp_path)

    # The person hears about it once, and can set the games here instead.
    assert split_recording.held(group)["why"] == split_recording.REFUSED
    install.phone.tell.assert_awaited_once()
    said = install.phone.tell.await_args.args[1]
    assert said.startswith("Game 2 ") and "Status page" in said
    page = _client(tmp_path, install).get(f"/recordings/{GROUP}/details").text
    assert "couldn&#x27;t use the games from Team Tech Tools. Game 2 " in page
    assert _send(tmp_path, install).status_code == 303
    assert ttt.reads == 2 and not ttt.sent and len(_others(tmp_path)) == 1


@pytest.mark.asyncio
async def test_a_recording_without_its_camera_files_is_not_tried_forever(tmp_path):
    group, ttt = _recording(tmp_path), _TTT(TWO)
    state = json.loads((group / "state.json").read_text())
    (group / "state.json").write_text(json.dumps(state | {"files": {}}))
    service = _Install(tmp_path, ttt).service
    service._watches[GROUP] = service._changes.watch(SCHEDULE)
    for _ in range(3):
        service._watches[GROUP]._retry_at = 0.0
        assert await service.follow(str(group))
    assert split_recording.held(group)["why"] == split_recording.UNDATED
    assert ttt.reads == 1


@pytest.mark.asyncio
async def test_several_scheduled_games_wait_for_a_person(tmp_path):
    """The nearest game, a whistle or the phone would make one game of them."""
    group, ttt = _recording(tmp_path), _TTT()
    install = _Install(tmp_path, ttt, several=True)
    install.service._changes = RemoteChanges()  # also before the first check-in
    for _ in range(3):
        assert await install.service.follow(str(group))
    install.phone.tell.assert_awaited_once()
    install.phone.cancel_questions.assert_called_once()

    # An answer that was on its way fills in the details, and decides nothing.
    (group / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Hawks\nopponent_team_name = Falcons\n"
        "location = Home\nstart_time_offset = 00:12:00\n"
    )
    video = MagicMock(add_work=AsyncMock())
    phone = NtfyProcessor.__new__(NtfyProcessor)
    phone.match_info_service = MagicMock()
    phone.video_processor, phone._response_events = video, {}
    await phone._check_match_info_completion(str(group))
    video.add_work.assert_not_awaited()
    assert await install.service.follow(str(group))

    assert game_details.is_waiting(group, tmp_path)
    page = _client(tmp_path, install).get(f"/recordings/{GROUP}/details").text
    assert "More than one game was on the schedule" in page
    assert _send(tmp_path, install).status_code == 303
    assert not await install.service.follow(str(group))
    assert not split_recording.held(group)


@pytest.mark.asyncio
async def test_a_corrected_schedule_lets_the_others_decide_again(tmp_path):
    group = _recording(tmp_path)
    install = _Install(tmp_path, _TTT(), several=True)
    assert await install.service.follow(str(group))
    install.several = False
    assert not await install.service.follow(str(group))
    install.phone.allow_questions.assert_called_once_with(str(group))
    assert not split_recording.held(group)


@pytest.mark.asyncio
async def test_a_game_cut_again_keeps_its_start(tmp_path):
    """Starting again from the cut makes the recording "joined" once more."""
    group = _recording(tmp_path)
    (group / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Hawks\nopponent_team_name = Falcons\n"
        "location = Home\nstart_time_offset = 00:12:00\n"
    )
    assert not await _Install(tmp_path, _TTT(), several=True).service.follow(str(group))
    assert await _Install(tmp_path, _TTT(ONE)).service.follow(str(group))
    match = _match(group)
    assert (match.start_time_offset, match.ttt_game_id) == ("00:12:00", "g1")


@pytest.mark.asyncio
async def test_confirmed_games_are_still_held_after_a_restart(tmp_path):
    group, ttt = _recording(tmp_path), _TTT(TWO)
    ttt.refuse = OSError("offline")
    assert await _Install(tmp_path, ttt).service.follow(str(group))

    again = _Install(tmp_path, ttt)
    again.service._changes = RemoteChanges()
    assert await again.service.follow(str(group)) and ttt.reads == 1
    client = _client(tmp_path, again)
    one = {"my_team": "Hawks", "opponent": "Falcons"}
    answer = client.post(f"/recordings/{GROUP}/details", data=one)
    assert answer.status_code == 422 and "already in Team Tech Tools" in answer.text
    assert client.post(f"/recordings/{GROUP}/test-recording").status_code == 409
    assert not (group / "match_info.ini").exists()


@pytest.mark.asyncio
async def test_a_hold_says_why_and_ends_with_team_tech_tools_turned_off(tmp_path):
    group, ttt = _recording(tmp_path), _TTT(TWO)
    ttt.refuse = OSError("offline")
    install = _Install(tmp_path, ttt)
    assert await install.service.follow(str(group))
    url = f"/recordings/{GROUP}/details"
    assert "signed in to Team Tech Tools" in _client(tmp_path, install).get(url).text

    install.service = None  # type: ignore[assignment]
    client = _client(tmp_path, install)
    assert "already in Team Tech Tools" not in client.get(url).text
    one = {"my_team": "Hawks", "opponent": "Falcons"}
    assert client.post(url, data=one, follow_redirects=False).status_code == 303
    assert _match(group).opponent_team_name == "Falcons"


@pytest.mark.asyncio
async def test_several_games_are_told_about_once_whatever_the_counter_does(tmp_path):
    group, ttt = _recording(tmp_path), _TTT()
    install = _Install(tmp_path, ttt, several=True)
    for version in (1, 2, 3):
        install.changes.note(version, version)
        assert await install.service.follow(str(group))
    after_a_restart = _Install(tmp_path, ttt, several=True)
    assert await after_a_restart.service.follow(str(group))
    assert ttt.reads == 4
    install.phone.tell.assert_awaited_once()
    after_a_restart.phone.tell.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_team_tech_tools_that_cannot_split_is_sent_nothing(tmp_path):
    group, ttt = _recording(tmp_path), _TTT(knows=False)
    install = _Install(tmp_path, ttt)
    assert not await install.service.follow(str(group))
    games = [split_recording.Game("a", 0, 600), split_recording.Game("b", 900, 1800)]
    times = split_recording.times_of([(START, START + timedelta(hours=3), 0.0)], games)
    assert await install.service.report(group, games, [tmp_path / "x"], times) == games
    assert not ttt.sent


@pytest.mark.asyncio
async def test_details_and_a_cut_under_way_are_left_alone(tmp_path):
    group, ttt = _recording(tmp_path), _TTT(TWO)
    assert not await _Install(tmp_path, ttt, cutting=True).service.follow(str(group))
    (group / "match_info.ini").write_text("[MATCH]\nentered = true\n")
    assert not await _Install(tmp_path, ttt).service.follow(str(group))
    assert ttt.reads == 0


def test_a_folder_left_by_a_stop_halfway_is_used_again(tmp_path):
    group = _recording(tmp_path)
    at = START + timedelta(minutes=90)
    (left,) = split_recording.prepare(group, tmp_path, [at])
    assert split_recording.prepare(group, tmp_path, [at]) == [left]
    (left / "state.json").write_text("{}")  # taken
    (other,) = split_recording.prepare(group, tmp_path, [at])
    assert other.name == "2026.10.03-10.30.01"


def _client(storage: Path, install: _Install) -> TestClient:
    app = create_app(TTTConfig(), str(storage), confirmed_games=install.service)
    return TestClient(
        app,
        base_url="http://localhost:8765",
        headers={"origin": "http://localhost:8765"},
    )


def _send(storage: Path, install: _Install):
    games = [
        {"opponent": "Falcons", "start": 600, "end": 4200},
        {"opponent": "Otters", "start": 5400, "end": 9000},
    ]
    return _client(storage, install).post(
        f"/recordings/{GROUP}/details",
        data={"my_team": "Hawks", "location": "Away", "games": json.dumps(games)},
        follow_redirects=False,
    )


def test_games_set_here_are_registered_without_a_version(tmp_path):
    _recording(tmp_path)
    ttt = _TTT()
    assert _send(tmp_path, _Install(tmp_path, ttt)).status_code == 303
    assert [rows[0]["split_from"]["version"] for rows in ttt.sent] == [None, None]
    assert ttt.reads == 1
    (second,) = _others(tmp_path)
    assert DirectoryState(str(second)).ttt_recording_id == f"{second.name}/0"


def test_games_confirmed_there_win_over_games_set_here(tmp_path):
    group = _recording(tmp_path)
    install = _Install(tmp_path, _TTT(TWO))
    one = {"my_team": "Hawks", "opponent": "Falcons"}
    url = f"/recordings/{GROUP}/details"
    for answer in (
        _send(tmp_path, install),
        _client(tmp_path, install).post(url, data=one),
    ):
        assert answer.status_code == 422
        assert "already in Team Tech Tools" in answer.text
    assert game_details.is_waiting(group, tmp_path) and not _others(tmp_path)


def test_without_team_tech_tools_the_games_are_made_all_the_same(tmp_path):
    _recording(tmp_path)
    assert _send(tmp_path, _Install(tmp_path, _TTT(OSError("x")))).status_code == 303
    assert len(_others(tmp_path)) == 1


def test_a_changed_schedule_ends_the_wait_for_a_game(tmp_path):
    service = MatchInfoService([], MagicMock())
    now = datetime.now(UTC)
    version = [None]
    service.schedule_version = lambda: version[0]
    waits = {"g": ((now, now), 1e12, 60.0)}
    service._no_game = dict(waits)
    for value, kept in ((None, True), (1, True), (1, True), (2, False)):
        version[0] = value
        service._forget_waits_on_change()
        assert bool(service._no_game) is kept


@pytest.mark.asyncio
async def test_the_app_asks_for_joined_recordings_and_says_so(tmp_path):
    """Both places that go on with a joined recording ask, and the check-in tells Team
    Tech Tools that this install can."""
    from types import SimpleNamespace

    from video_grouper.task_processors.device_link_processor import DeviceLinkProcessor
    from video_grouper.task_processors.state_auditor import StateAuditor
    from video_grouper.task_processors.tasks.video import TrimTask
    from video_grouper.task_processors.video_processor import VideoProcessor
    from video_grouper.utils.config import Config, StorageConfig
    from video_grouper.video_grouper_app import SoccerCamApp

    group, ttt = _recording(tmp_path), _TTT(TWO)
    config = Config(storage=StorageConfig(path=str(tmp_path)))
    config.app.timezone = "America/New_York"
    config.recording.min_duration = 0
    install = _Install(tmp_path, ttt)
    video = VideoProcessor(str(tmp_path), config, MagicMock())
    video.save_state = AsyncMock(return_value=True)
    link = MagicMock(spec=DeviceLinkProcessor)
    app = SimpleNamespace(
        storage_path=str(tmp_path),
        config=config,
        integrations=SimpleNamespace(recordings=install.sink),
        remote_changes=install.changes,
        ntfy_processor=None,
        _schedule_service=MagicMock(several_games=lambda group_dir: False),
        video_processor=video,
        state_auditor=StateAuditor(str(tmp_path), config, video_processor=video),
        device_link_processor=link,
    )
    SoccerCamApp._follow_confirmed_games(app)  # type: ignore[arg-type]
    assert link.can_split_recordings is True

    await app.state_auditor._audit_directory(str(group))
    cuts = sorted(
        (Path(item.group_dir).name, item.start_time, item.end_time)
        for _, _, item in video._items_by_key.values()
        if isinstance(item, TrimTask)
    )
    assert cuts == [
        (GROUP, "00:09:00", "01:02:00"),
        ("2026.10.03-10.29.00", "01:29:00", "01:02:00"),
    ]
    assert video.is_cutting(str(group))
    await app.state_auditor._audit_directory(str(group))
    assert ttt.reads == 1 and len(ttt.sent) == 2


@pytest.mark.parametrize("can", [True, False])
def test_the_check_in_says_whether_this_install_can(tmp_path, can):
    from video_grouper.task_processors.device_link_processor import DeviceLinkProcessor

    processor = DeviceLinkProcessor.__new__(DeviceLinkProcessor)
    processor.error_tracker = None
    processor.can_split_recordings = can
    assert processor._health().can_split_recordings is (can or None)
