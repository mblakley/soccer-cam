"""Two games in one recording: two folders, two videos, and nothing of the time between."""

import json
import os
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from video_grouper.models import DirectoryState, MatchInfo
from video_grouper.pipeline.reprocess import apply_restart
from video_grouper.task_processors import corrupt_recovery
from video_grouper.task_processors.camera_poller import (
    CameraPoller,
    find_group_directory,
)
from video_grouper.task_processors.services import split_recording
from video_grouper.task_processors.services.split_recording import Game
from video_grouper.task_processors.tasks.video import TrimTask
from video_grouper.utils.config import TTTConfig
from video_grouper.utils.recording_timeline import camera_spans, save_media_spans
from video_grouper.web import game_details, games_picker
from video_grouper.web.auth_server import create_app

LOCAL = "http://localhost:8765"
GROUP = "2026.10.03-09.00.00"
START = datetime(2026, 10, 3, 9)
TWO = [
    {"opponent": "Falcons", "start": 600, "end": 4200},
    {"opponent": "Otters", "start": 5400, "end": 9000},
]
FILE_SECONDS = 1800


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real files: this is about folders and what is in them."""
    yield


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """Real videos."""
    yield


def _recording(storage: Path, files: int = 6) -> Path:
    """Three hours in half-hour files, joined."""
    group = storage / GROUP
    group.mkdir()
    entries, spans = {}, []
    for i in range(files):
        start = START + timedelta(seconds=i * FILE_SECONDS)
        entries[f"{GROUP}/{i}.mp4"] = {
            "file_path": f"{GROUP}/{i}.mp4",
            "start_time": start.isoformat(),
            "end_time": (start + timedelta(seconds=FILE_SECONDS)).isoformat(),
            "status": "downloaded",
            "metadata": {"camera_name": "cam"},
        }
        spans.append(
            {
                "file_name": f"{i}.mp4",
                "source_offset": 0.0,
                "video_start": float(i * FILE_SECONDS),
                "duration": float(FILE_SECONDS),
            }
        )
    state = {"status": "combined", "files": entries, "ttt_recording_id": "rec-1"}
    (group / "state.json").write_text(json.dumps(state))
    (group / "combined.mp4").write_bytes(b"video")
    save_media_spans(str(group / "combined.mp4"), spans)
    return group


def _client(storage: Path, resume=None) -> TestClient:
    app = create_app(TTTConfig(), str(storage), resume_recording=resume)
    return TestClient(app, base_url=LOCAL, headers={"origin": LOCAL})


def _send(client: TestClient, games, **changes):
    data = {"my_team": "Hawks", "location": "Away", "games": json.dumps(games)}
    return client.post(
        f"/recordings/{GROUP}/details", data=data | changes, follow_redirects=False
    )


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


def test_each_game_gets_its_folder_its_title_and_its_cut(tmp_path):
    group, resume = _recording(tmp_path), AsyncMock()
    sent = _send(_client(tmp_path, resume), TWO)
    assert sent.status_code == 303, sent.text
    (second,) = _others(tmp_path)
    assert second.name == "2026.10.03-10.30.00"
    assert [c.args[0] for c in resume.await_args_list] == [str(group), str(second)]

    for folder, opponent, start, length in (
        (group, "Falcons", "00:10:00", "01:00:00"),
        (second, "Otters", "01:30:00", "01:00:00"),
    ):
        match = _match(folder)
        assert (match.my_team_name, match.opponent_team_name) == ("Hawks", opponent)
        assert match.location == "Away"
        assert (
            match.get_youtube_title("processed") == f"Hawks vs {opponent} – 2026-10-03"
        )
        assert DirectoryState(str(folder)).status == "combined"
        for setting in (True, False):
            cut = TrimTask.from_match_info(str(folder), match, trim_end_enabled=setting)
            assert (cut.start_time, cut.end_time) == (start, length)


def test_the_video_is_shared_and_still_knows_when_it_was_filmed(tmp_path):
    group = _recording(tmp_path)
    _send(_client(tmp_path), TWO)
    (second,) = _others(tmp_path)
    assert os.path.samefile(group / "combined.mp4", second / "combined.mp4")
    state = json.loads((second / "state.json").read_text("utf-8"))
    assert state["part_of"] == GROUP
    assert "ttt_recording_id" not in state
    # From a minute before 10:30 to a minute after 11:30.
    assert [Path(name).name for name in state["files"]] == ["2.mp4", "3.mp4", "4.mp4", "5.mp4"]  # fmt: skip
    cut = second / "cut.mp4"
    cut.write_bytes(b"cut")
    save_media_spans(
        str(cut),
        [
            {
                "file_name": "3.mp4",
                "source_offset": 0.0,
                "video_start": 0.0,
                "duration": 1800.0,
            }
        ],
    )
    files = list(DirectoryState(str(second)).files.values())
    assert camera_spans(str(cut), files)[0]["file_start"] == "2026-10-03T10:30:00"


def test_without_hard_links_the_video_is_copied(tmp_path, monkeypatch):
    group = _recording(tmp_path)
    monkeypatch.setattr(os, "link", lambda *a: (_ for _ in ()).throw(OSError("no")))
    assert _send(_client(tmp_path), TWO).status_code == 303
    (second,) = _others(tmp_path)
    copy = second / "combined.mp4"
    assert copy.read_bytes() == b"video"
    assert not os.path.samefile(group / "combined.mp4", copy)
    all_files = list(DirectoryState(str(group)).files.values())
    assert len(camera_spans(str(copy), all_files)) == 6  # its note still matches


def test_a_full_drive_leaves_everything_as_it_was(tmp_path, monkeypatch):
    group = _recording(tmp_path)

    def full(*args):
        raise OSError("no space left")

    monkeypatch.setattr(os, "link", full)
    monkeypatch.setattr(shutil, "copy2", full)
    answer = _send(_client(tmp_path), TWO)
    assert answer.status_code == 422
    assert "has room" in answer.text
    assert not _others(tmp_path)
    assert game_details.is_waiting(group, tmp_path)


def test_details_that_cannot_be_saved_leave_no_second_game(tmp_path):
    group = _recording(tmp_path)
    (group / "match_info.ini").write_text("no section")
    resume = AsyncMock()
    assert _send(_client(tmp_path, resume), TWO).status_code == 422
    assert not _others(tmp_path)
    resume.assert_not_awaited()


def test_sending_it_twice_makes_the_games_once(tmp_path):
    _recording(tmp_path)
    client = _client(tmp_path)
    assert _send(client, TWO).status_code == 303
    assert _send(client, TWO).status_code == 409
    assert len(_others(tmp_path)) == 1


@pytest.mark.parametrize(
    ("games", "problem"),
    [
        ([{**TWO[0], "opponent": " "}, TWO[1]], "Enter the opponent for game 1."),
        ([TWO[0], {**TWO[1], "start": 4000}], "Games 1 and 2 overlap."),
        ([TWO[1], {**TWO[0], "end": 5401}], "Games 1 and 2 overlap."),
        ([TWO[0], {**TWO[1], "end": 5410}], "Game 2 needs to end at least a minute"),
        (
            [TWO[0], {**TWO[1], "end": 99999}],
            "Game 2 starts or ends outside this recording.",
        ),
        (
            [{**TWO[0], "start": -5}, TWO[1]],
            "Game 1 starts or ends outside this recording.",
        ),
        ([{"opponent": "x"}], "Some game info is missing."),
        ([{**TWO[0], "start": float("inf")}], "Some game info is missing."),
        ([], "Enter between 1 and 10 games."),
        ("nonsense", "Some game info is missing."),
    ],
)
def test_a_mistake_is_explained_and_nothing_is_made(tmp_path, games, problem):
    group = _recording(tmp_path)
    answer = _send(_client(tmp_path), games)
    assert answer.status_code == 422
    assert problem in answer.text
    assert not _others(tmp_path)
    assert not (group / "match_info.ini").exists()


def test_games_entered_in_any_order_are_made_in_order():
    games = split_recording.read_games(json.dumps(TWO[::-1]), 10800)
    assert games == [Game("Falcons", 600, 4200), Game("Otters", 5400, 9000)]


def test_after_a_mistake_the_games_are_still_on_the_page(tmp_path):
    _recording(tmp_path)
    answer = _send(_client(tmp_path), [TWO[0], {**TWO[1], "opponent": ""}])
    assert "Falcons" in answer.text
    assert games_picker.shown_again(json.dumps(TWO))
    assert games_picker.shown_again('[{"opponent": "x", "start": NaN, "end": 1}]') == ""


def test_the_field_size_is_kept_for_every_game(tmp_path):
    group = _recording(tmp_path)
    size = {"field_length": "70", "field_width": "45", "field_unit": "meters"}
    assert _send(_client(tmp_path), TWO, **size).status_code == 303
    answers = [
        json.loads((folder / "field_setup.json").read_text("utf-8"))
        for folder in (group, *_others(tmp_path))
    ]
    assert len(answers) == 2
    assert answers[0]["field_size_m"] == answers[1]["field_size_m"]


def test_the_form_offers_another_game(tmp_path):
    _recording(tmp_path)
    page = _client(tmp_path).get(f"/recordings/{GROUP}/details").text
    assert "Add another game" in page
    assert 'data-length="10800"' in page


def test_later_files_join_the_recording_not_one_of_its_games(tmp_path):
    group = _recording(tmp_path)
    _send(_client(tmp_path), TWO)
    poller = SimpleNamespace(
        config=SimpleNamespace(cameras=[1]),
        storage_path=str(tmp_path),
        camera=SimpleNamespace(name="cam"),
    )
    groups = CameraPoller._group_directories_for_camera(poller)  # type: ignore[arg-type]
    assert groups == [str(group)]
    for moment in (START + timedelta(hours=2), START + timedelta(hours=3, seconds=2)):
        assert find_group_directory(moment, str(tmp_path), groups) == str(group)


@pytest.mark.parametrize("step", ["combine", "download"])
def test_starting_a_game_again_takes_the_recordings_video(tmp_path, step):
    group = _recording(tmp_path)
    _send(_client(tmp_path), TWO)
    (second,) = _others(tmp_path)
    apply_restart(second, step, None, storage_path=tmp_path, requested_by="t")
    assert (second / "combined.mp4").read_bytes() == b"video"

    (second / "combined.mp4").unlink()
    apply_restart(second, step, None, storage_path=tmp_path, requested_by="t")
    assert (second / "combined.mp4").read_bytes() == b"video"
    assert DirectoryState(str(second)).status == "combined"

    (second / "combined.mp4").unlink()
    (group / "combined.mp4").unlink()
    with pytest.raises(ValueError, match="no longer on the computer"):
        apply_restart(second, step, None, storage_path=tmp_path, requested_by="t")


@pytest.mark.asyncio
async def test_damaged_footage_is_looked_for_in_the_recordings_files(
    tmp_path, monkeypatch
):
    group = _recording(tmp_path)
    (group / "0.mp4").write_bytes(b"x")
    _send(_client(tmp_path), TWO)
    (second,) = _others(tmp_path)
    looked = []
    monkeypatch.setattr(
        "video_grouper.utils.ffmpeg_utils.detect_video_decode_corruption",
        lambda sources: looked.extend(sources) or [],
    )
    await corrupt_recovery.recover_pipeline_input(
        str(second), str(tmp_path), "in.mp4", config=None
    )
    assert looked == [str(group / "0.mp4")]


def _real_video(path: Path, seconds: int, first: int) -> None:
    """One picture a second; its brightness says which second of the recording it is."""
    import av
    import numpy as np

    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=1)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.gop_size = 1
        for i in range(first, first + seconds):
            picture = np.full((48, 64, 3), 10 + i // 2, np.uint8)
            frame = av.VideoFrame.from_ndarray(picture, format="rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


@pytest.mark.asyncio
async def test_two_real_videos_without_the_time_between(tmp_path):
    import av

    from video_grouper.utils.ffmpeg_utils import combine_videos

    group = tmp_path / GROUP
    group.mkdir()
    files = {}
    for i in range(2):
        _real_video(group / f"{i}.mp4", 200, i * 200)
        start = START + timedelta(seconds=i * 200)
        files[f"{GROUP}/{i}.mp4"] = {
            "file_path": f"{GROUP}/{i}.mp4",
            "start_time": start.isoformat(),
            "end_time": (start + timedelta(seconds=200)).isoformat(),
            "status": "downloaded",
        }
    combined = group / "combined.mp4"
    assert await combine_videos([str(group / f"{i}.mp4") for i in range(2)], str(combined))  # fmt: skip
    (group / "state.json").write_text(
        json.dumps({"status": "combined", "files": files})
    )
    games = [
        {"opponent": "Falcons", "start": 20, "end": 120},
        {"opponent": "Otters", "start": 260, "end": 380},
    ]
    client = _client(tmp_path)
    still = client.get(f"/recordings/{GROUP}/still?at=260")
    assert still.headers["content-type"] == "image/jpeg"
    assert _send(client, games).status_code == 303
    (second,) = _others(tmp_path)
    assert second.name == "2026.10.03-09.04.20"

    for folder, first, last in ((group, 20, 120), (second, 260, 380)):
        cut = TrimTask.from_match_info(
            str(folder), _match(folder), trim_end_enabled=False
        )
        cut.storage_path = str(tmp_path)  # type: ignore[attr-defined]
        assert await cut.execute()
        assert DirectoryState(str(folder)).status == "trimmed"
        video = Path(cut.get_output_path())
        with av.open(str(video)) as container:
            shown = [
                (frame.to_ndarray(format="rgb24").mean() - 10) * 2
                for frame in container.decode(video=0)
            ]
        assert abs(len(shown) - (last - first)) <= 2
        assert abs(shown[0] - first) < 6
        assert abs(shown[-1] - last) < 6
        filmed = camera_spans(
            str(video), list(DirectoryState(str(folder)).files.values())
        )
        began = datetime.fromisoformat(filmed[0]["file_start"]) + timedelta(
            seconds=filmed[0]["source_offset"]
        )
        assert abs((began - START).total_seconds() - first) <= 2
