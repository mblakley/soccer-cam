"""Two copies of one group's state: a save keeps what the other copy wrote."""

from datetime import datetime, timedelta

import pytest

from video_grouper.models import DirectoryState, RecordingFile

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
