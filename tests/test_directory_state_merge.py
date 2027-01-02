"""Two copies of one group's state: a save keeps what the other copy wrote."""

import asyncio
import json
import threading
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from video_grouper.models import DirectoryState, RecordingFile
from video_grouper.pipeline.reprocess import write_group_status
from video_grouper.task_processors.tasks.ntfy.was_there_a_match_task import (
    WasThereAMatchTask,
)
from video_grouper.utils.locking import FileLock

START = datetime(2026, 12, 31, 18, 45, 50)


async def _add(state: DirectoryState, number: int) -> str:
    path = f"{state.directory_path}/clip{number}.mp4"
    start = START + timedelta(minutes=number)
    clip = RecordingFile(
        start, start + timedelta(minutes=1), path, metadata={"size": 1}
    )
    await state.add_file(path, clip)
    return path


@pytest.mark.asyncio
async def test_files_found_during_a_download_stay(tmp_path):
    group = tmp_path / "2026.12.31-18.45.50"
    group.mkdir()
    first = await _add(DirectoryState(str(group)), 0)

    downloader = DirectoryState(str(group))  # held for the whole download
    poller = DirectoryState(str(group))
    found = [await _add(poller, n) for n in (1, 2)]
    await downloader.update_file_state(first, status="downloaded")

    saved = DirectoryState(str(group))
    assert all(saved.is_file_in_state(path) for path in found)
    assert saved.files[first].status == "downloaded"
    assert set(downloader.files) == {first, *found}


@pytest.mark.asyncio
async def test_a_save_changes_only_its_own_files(tmp_path):
    group = tmp_path / "2026.12.31-18.45.50"
    group.mkdir()
    state = DirectoryState(str(group))
    first, second = await _add(state, 0), await _add(state, 1)

    downloader = DirectoryState(str(group))
    await DirectoryState(str(group)).update_file_state(second, status="downloaded")
    downloader.files[first].metadata["note"] = "kept"  # in place, no update call
    await downloader.save_state()

    saved = DirectoryState(str(group))
    assert saved.files[second].status == "downloaded"
    assert saved.files[first].metadata == {"size": 1, "note": "kept"}


async def _group_of_two(tmp_path) -> tuple[str, str, str]:
    group = tmp_path / "2026.12.31-18.45.50"
    group.mkdir()
    state = DirectoryState(str(group))
    return str(group), await _add(state, 0), await _add(state, 1)


@pytest.mark.asyncio
async def test_two_copies_changing_one_file_keep_both_changes(tmp_path):
    group, first, _ = await _group_of_two(tmp_path)

    downloader = DirectoryState(group)
    await DirectoryState(group).update_file_state(first, failed_attempts=3)
    await downloader.update_file_state(first, status="downloaded")

    saved = DirectoryState(group).files[first]
    assert (saved.status, saved.failed_attempts) == ("downloaded", 3)


@pytest.mark.asyncio
async def test_a_value_set_on_purpose_wins_even_if_this_copy_already_had_it(tmp_path):
    group, first, _ = await _group_of_two(tmp_path)

    held = DirectoryState(group)
    other = DirectoryState(group)
    await other.update_file_state(first, status="downloading")
    await other.update_group_status("combined")
    await held.update_file_state(first, status="pending")
    await held.update_group_status("pending")

    saved = DirectoryState(group)
    assert (saved.status, saved.files[first].status) == ("pending", "pending")


@pytest.mark.asyncio
async def test_a_file_save_does_not_put_the_group_status_back(tmp_path):
    group, first, _ = await _group_of_two(tmp_path)
    await DirectoryState(group).update_group_status("combine_failed", "disk full")

    downloader = DirectoryState(group)
    write_group_status(Path(group), "downloaded")  # a restart from the dashboard
    await downloader.update_file_state(first, status="downloaded")

    saved = DirectoryState(group)
    assert (saved.status, saved.error_message) == ("downloaded", None)
    assert downloader.status == "downloaded"


@pytest.mark.asyncio
async def test_adding_a_file_another_copy_already_has_keeps_its_progress(tmp_path):
    group, _, _ = await _group_of_two(tmp_path)

    stale = DirectoryState(group)
    other = DirectoryState(group)
    await other.update_file_state(await _add(other, 2), status="downloaded")
    path = await _add(stale, 2)

    assert DirectoryState(group).files[path].status == "downloaded"


@pytest.mark.asyncio
async def test_an_entry_from_an_older_version_takes_newer_fields(tmp_path):
    """Fields the old entry lacks are not changes made by the copy that read it."""
    group, first, _ = await _group_of_two(tmp_path)
    state_file = Path(group) / "state.json"
    data = json.loads(state_file.read_text())
    for field in ("failed_attempts", "last_updated"):
        del data["files"][first][field]
    state_file.write_text(json.dumps(data))

    held = DirectoryState(group)
    await DirectoryState(group).update_file_state(
        first, status="download_failed", failed_attempts=2
    )
    await held.save_state()

    saved = DirectoryState(group).files[first]
    assert (saved.status, saved.failed_attempts) == ("download_failed", 2)


@pytest.mark.asyncio
async def test_group_is_not_ready_while_a_file_found_meanwhile_is_missing(tmp_path):
    """The downloader asks its own copy whether the game can be combined."""
    group = tmp_path / "2026.12.31-18.45.50"
    group.mkdir()
    first = await _add(DirectoryState(str(group)), 0)
    Path(first).write_bytes(b"x")

    downloader = DirectoryState(str(group))
    late = await _add(DirectoryState(str(group)), 1)
    await downloader.update_file_state(first, status="downloaded")

    assert not downloader.is_ready_for_combining()
    assert downloader.files[late].status == "pending"


@pytest.mark.asyncio
async def test_a_failed_save_does_not_make_other_changes_this_copys_own(tmp_path):
    group, first, second = await _group_of_two(tmp_path)
    downloader = DirectoryState(group)
    other = DirectoryState(group)
    await other.update_file_state(second, status="download_failed")
    await other.update_group_status("combine_failed", "disk full")
    with (
        patch("os.replace", side_effect=PermissionError("in use")),
        patch("video_grouper.utils.atomic_json.time.sleep"),
    ):
        await downloader.update_file_state(first, status="downloading")

    await DirectoryState(group).update_file_state(second, status="downloaded")
    write_group_status(Path(group), "downloaded")
    await downloader.update_file_state(first, failed_attempts=1)

    saved = DirectoryState(group)
    assert saved.files[second].status == "downloaded"
    assert (saved.status, saved.error_message) == ("downloaded", None)
    first_saved = saved.files[first]
    assert (first_saved.status, first_saved.failed_attempts) == ("downloading", 1)


@pytest.mark.asyncio
async def test_a_restart_keeps_the_files_when_the_state_cannot_be_opened(tmp_path):
    group, first, second = await _group_of_two(tmp_path)
    with (
        patch("builtins.open", side_effect=PermissionError("in use")),
        patch.object(Path, "read_text", side_effect=PermissionError("in use")),
    ):
        write_group_status(Path(group), "downloaded")

    assert set(DirectoryState(group).files) == {first, second}


@pytest.mark.asyncio
async def test_not_a_game_waits_for_a_file_being_added(tmp_path):
    group, first, second = await _group_of_two(tmp_path)
    task = WasThereAMatchTask(group, MagicMock(), MagicMock(), "combined.mp4")
    state_file = Path(group) / "state.json"

    with FileLock(str(state_file)):
        data = json.loads(state_file.read_text())
        answer = threading.Thread(
            target=asyncio.run, args=(task._mark_as_not_a_game(),)
        )
        answer.start()
        answer.join(0.5)
        late = f"{group}/clip2.mp4"
        data["files"][late] = {**data["files"][first], "file_path": late}
        state_file.write_text(json.dumps(data))
    answer.join(10)

    saved = DirectoryState(group)
    assert saved.status == "not_a_game"
    assert set(saved.files) == {first, second, late}


@pytest.mark.asyncio
async def test_a_save_waits_for_a_reader_to_close_the_file(tmp_path):
    """Windows refuses to replace a file that a reader has open."""
    group, first, _ = await _group_of_two(tmp_path)
    reader = (Path(group) / "state.json").open()
    closing = threading.Timer(0.2, reader.close)
    closing.start()
    await DirectoryState(group).update_file_state(first, status="downloaded")
    closing.join()

    assert DirectoryState(group).files[first].status == "downloaded"
