"""Regression: YoutubeUploadTask must not re-upload a video that already landed.

The task uploads processed + raw and marks the group ``complete`` only
when BOTH succeed. So any failure of the second upload re-ran the first
on the next attempt: a duplicate video on YouTube, and 1,600 wasted
quota units out of a daily allowance of exactly six uploads.

Observed live 2026-08-03: 07.06's processed video went up twice
(YgErRwoODek, then _DahHq3Q3VQ after a mid-raw-upload service restart),
and that wasted unit is what pushed the last raw upload of the night
past the quota with two games still unuploaded.
"""

from __future__ import annotations

import os
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from video_grouper.integrations.recordings.base import PublicationSaveError
from video_grouper.integrations.recordings.sources.ttt import TTTRecordingSink
from video_grouper.models import DirectoryState, RecordingFile
from video_grouper.task_processors.tasks.upload.youtube_upload_task import (
    YoutubeUploadTask,
)
from video_grouper.task_processors.upload_processor import UploadProcessor
from video_grouper.utils.config import YouTubeConfig


@pytest.fixture(autouse=True)
def mock_file_system():
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    yield None


def _make_group(tmp_path):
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
    # get_youtube_paths(storage) expects a credentials file to exist.
    (storage / "client_secret.json").write_text("{}", encoding="utf-8")
    return storage, group


async def _run(tmp_path, already):
    storage, group = _make_group(tmp_path)
    if already:
        st = DirectoryState(str(group), str(storage))
        for kind, vid in already.items():
            st.record_uploaded_video(kind, vid)

    uploaded: list[str] = []

    def fake_upload(
        path, title, description, privacy_status=None, playlist_id=None, **_
    ):
        uploaded.append(os.path.basename(path))
        return "NEWID-" + os.path.basename(path)

    cfg = MagicMock()
    cfg.privacy_status = "unlisted"

    with (
        patch(
            "video_grouper.utils.youtube_upload.get_youtube_paths",
            return_value=(
                str(storage / "client_secret.json"),
                str(storage / "tok.json"),
            ),
        ),
        patch("video_grouper.utils.youtube_upload.YouTubeUploader") as uploader_cls,
        patch.object(
            YoutubeUploadTask,
            "_get_playlist_names",
            return_value=("Processed PL", "Raw PL"),
        ),
    ):
        uploader_cls.return_value.upload_video = fake_upload
        uploader_cls.return_value.get_or_create_playlist = lambda *a, **k: "PLID"
        task = YoutubeUploadTask(group_dir=str(group))
        ok = await task.execute(youtube_config=cfg, storage_path=str(storage))
    return (
        ok,
        uploaded,
        DirectoryState(str(group), str(storage)).get_uploaded_videos(),
        (task.youtube_video_id, task.raw_youtube_video_id),
    )


@pytest.mark.asyncio
async def test_first_run_uploads_both_and_records_ids(tmp_path):
    ok, uploaded, recorded, _ = await _run(tmp_path, already=None)
    assert ok is True
    assert sorted(uploaded) == ["g-raw.mp4", "g.mp4"]
    assert recorded["processed"] == "NEWID-g.mp4"
    assert recorded["raw"] == "NEWID-g-raw.mp4"


@pytest.mark.asyncio
async def test_retry_skips_the_processed_video_already_on_youtube(tmp_path):
    """The exact 2026-08-03 case: processed landed, raw failed on quota."""
    ok, uploaded, _, _ = await _run(tmp_path, already={"processed": "ALREADY"})
    assert uploaded == ["g-raw.mp4"], (
        "processed video was re-uploaded despite already being on YouTube -- "
        "that is a duplicate video and 1/6th of the daily quota"
    )
    assert ok is True


@pytest.mark.asyncio
async def test_retry_with_both_recorded_uploads_nothing(tmp_path):
    ok, uploaded, _, _ = await _run(tmp_path, already={"processed": "A", "raw": "B"})
    assert uploaded == []
    assert ok is True


@pytest.mark.asyncio
async def test_the_task_exposes_both_video_ids_for_reporting(tmp_path):
    """Both videos of the recording are reported, so the task carries both ids:
    the processed (ball-following) one and the full-field one."""
    ok, _, _, ids = await _run(tmp_path, already=None)
    assert ok is True
    assert ids == ("NEWID-g.mp4", "NEWID-g-raw.mp4")


@pytest.mark.asyncio
async def test_ids_already_on_youtube_are_still_exposed(tmp_path):
    """A retry that skips videos already uploaded still reports both."""
    ok, uploaded, _, ids = await _run(tmp_path, already={"processed": "A", "raw": "B"})
    assert ok is True
    assert uploaded == []
    assert ids == ("A", "B")


@pytest.mark.asyncio
async def test_full_capture_with_ttt_game_uploads_without_a_playlist(tmp_path):
    storage, group = _make_group(tmp_path)
    (group / "clips").mkdir()
    with (group / "match_info.ini").open("a", encoding="utf-8") as fh:
        fh.write("ttt_game_id = game-id\nfull_capture = true\n")
    with (
        patch(
            "video_grouper.utils.youtube_upload.get_youtube_paths",
            return_value=(
                str(storage / "client_secret.json"),
                str(storage / "tok.json"),
            ),
        ),
        patch("video_grouper.utils.youtube_upload.YouTubeUploader") as uploader_cls,
    ):
        uploader = uploader_cls.return_value
        uploader.upload_video.side_effect = ["trackedvid1", "fullfield1"]
        task = YoutubeUploadTask(group_dir=group.name)
        assert await task.execute(
            youtube_config=YouTubeConfig(), storage_path=str(storage)
        )
        assert uploader.upload_video.call_count == 2
        assert all(
            call.kwargs["playlist_id"] is None
            for call in uploader.upload_video.call_args_list
        )
        uploader.get_or_create_playlist.assert_not_called()


@pytest.mark.asyncio
async def test_disabling_ttt_keeps_a_scheduled_recording_local(tmp_path):
    storage, group = _make_group(tmp_path)
    with (group / "match_info.ini").open("a", encoding="utf-8") as fh:
        fh.write(
            "ttt_game_id = game-id\nfull_capture = true\nttt_team_id = team-1\n"
            "ttt_endpoint = http://127.0.0.1:59836\n"
        )
    state = DirectoryState(str(group), str(storage))
    await state.update_group_status("pipeline_complete")
    processor = UploadProcessor(str(storage), MagicMock())
    with patch("video_grouper.utils.youtube_upload.ensure_valid_token") as authenticate:
        await processor.process_item(YoutubeUploadTask(group_dir=group.name))
        authenticate.assert_not_called()
    assert DirectoryState(str(group), str(storage)).status == "pipeline_complete"


def test_saved_full_field_video_only_finishes_an_upload_without_a_tracked_output(
    tmp_path,
):
    storage, group = _make_group(tmp_path)
    state = DirectoryState(str(group), str(storage))
    state.record_uploaded_video("raw", "fullfield1")
    assert state.get_youtube_availability()["outcome"] == "unchecked"
    state.mark_youtube_playable(["fullfield1"])  # YouTube said it plays

    assert not YoutubeUploadTask(group_dir=group.name).restore_completed_upload(
        str(storage)
    )
    tracked = next(group.glob("*/g.mp4"))
    tracked.unlink()
    task = YoutubeUploadTask(group_dir=group.name)
    assert task.restore_completed_upload(str(storage))
    assert task.raw_youtube_video_id == "fullfield1"
    assert task.youtube_video_id is None


@pytest.mark.asyncio
async def test_upload_keeps_group_until_publication_can_be_saved(tmp_path):
    storage, group = _make_group(tmp_path)
    state = DirectoryState(str(group), str(storage))
    start = datetime(2026, 7, 11, 10, 56, 44)
    file = RecordingFile(start, datetime(2026, 7, 11, 11, 56, 44), "camera.mp4")
    await state.add_file(file.file_path, file)
    await state.update_group_status("pipeline_complete")

    client = MagicMock()
    client.api_base_url = "http://127.0.0.1:24680"
    client.ensure_signed_in.return_value = True
    client.get_team_assignments.return_value = [{"team_id": "team-1"}]
    client.register_recordings.return_value = [{"id": "rec-1"}]
    client.auto_match_video.side_effect = ConnectionError("TTT temporarily offline")
    sink = TTTRecordingSink(client, "cam", storage_path=str(storage), timezone="UTC")
    await sink.recording_found(str(group), [file])

    archive = MagicMock()
    archive.add_work = AsyncMock()
    config = MagicMock()
    config.youtube.enabled = True
    config.youtube.use_mock = False
    config.youtube.privacy_status = "unlisted"
    processor = UploadProcessor(str(storage), config, archive_processor=archive)
    processor.recordings = sink
    publication_dir = storage / "ttt"
    publication_dir.mkdir(exist_ok=True)
    outbox = publication_dir / "recording-publications.json"
    outbox.write_text("{incomplete", encoding="utf-8")
    with (
        patch(
            "video_grouper.utils.youtube_upload.get_youtube_paths",
            return_value=(
                str(storage / "client_secret.json"),
                str(storage / "tok.json"),
            ),
        ),
        patch(
            "video_grouper.utils.youtube_upload.ensure_valid_token",
            return_value=(True, "ok"),
        ) as ensure_youtube_token,
        patch("video_grouper.utils.youtube_upload.YouTubeUploader") as uploader_cls,
        patch.object(
            YoutubeUploadTask,
            "_get_playlist_names",
            return_value=("Processed PL", "Raw PL"),
        ),
    ):
        uploader = uploader_cls.return_value
        uploader.upload_video.side_effect = ["trackedvid1", "fullfield1"]
        with pytest.raises(PublicationSaveError):
            await processor.process_item(YoutubeUploadTask(group_dir=group.name))
        assert DirectoryState(str(group), str(storage)).status == "pipeline_complete"
        archive.add_work.assert_not_awaited()
        client.auto_match_video.assert_not_called()
        assert outbox.read_text(encoding="utf-8") == "{incomplete"

        outbox.unlink()
        config.youtube.enabled = False
        await processor.process_item(YoutubeUploadTask(group_dir=group.name))
        assert uploader.upload_video.call_count == 2
        ensure_youtube_token.assert_called_once()
    assert DirectoryState(str(group), str(storage)).status == "complete"
    assert outbox.is_file()
    client.auto_match_video.assert_called_once()
    archive.add_work.assert_awaited_once()


@pytest.mark.asyncio
async def test_retry_saves_a_provider_receipt_that_failed_to_write(tmp_path):
    storage, group = _make_group(tmp_path)
    task = YoutubeUploadTask(group_dir=group.name)
    config = MagicMock()
    config.privacy_status = "unlisted"
    real_record = DirectoryState.record_uploaded_video

    def fail_receipt_write(state, kind, video_id, spans, **kwargs):
        if kind == "raw":
            raise OSError("temporary write failure")
        real_record(state, kind, video_id, spans, **kwargs)

    with (
        patch(
            "video_grouper.utils.youtube_upload.get_youtube_paths",
            return_value=(
                str(storage / "client_secret.json"),
                str(storage / "tok.json"),
            ),
        ),
        patch("video_grouper.utils.youtube_upload.YouTubeUploader") as uploader_cls,
        patch.object(
            YoutubeUploadTask,
            "_get_playlist_names",
            return_value=("Processed PL", "Raw PL"),
        ),
        patch.object(DirectoryState, "record_uploaded_video", fail_receipt_write),
    ):
        uploader_cls.return_value.upload_video.side_effect = [
            "trackedvid1",
            "fullfield1",
        ]
        with pytest.raises(PublicationSaveError):
            await task.execute(youtube_config=config, storage_path=str(storage))

    state = DirectoryState(str(group), str(storage))
    assert state.get_uploaded_videos() == {"processed": "trackedvid1"}
    assert state.status != "complete"
    # The retry saves the receipt it kept, but nothing is restored as published:
    # YouTube hasn't been asked whether these uploads play yet.
    assert not task.restore_completed_upload(str(storage))
    assert state.get_uploaded_videos() == {
        "processed": "trackedvid1",
        "raw": "fullfield1",
    }
    assert state.get_youtube_availability()["outcome"] == "unchecked"


def test_an_upload_saved_before_the_upgrade_is_checked_before_publishing(tmp_path):
    """Codex review round 13: an older version saved upload ids with no availability
    record. They were never confirmed playable, so they aren't restored as
    published: execute() asks YouTube first."""
    import json as _json

    storage, group = _make_group(tmp_path)
    state_file = group / "state.json"
    data = (
        _json.loads(state_file.read_text(encoding="utf-8"))
        if state_file.exists()
        else {}
    )
    data["uploaded_videos"] = {"raw": "old-raw", "processed": "old-processed"}
    state_file.write_text(_json.dumps(data), encoding="utf-8")
    task = YoutubeUploadTask(group_dir=group.name)
    assert not task.restore_completed_upload(str(storage))
    # Marked unchecked, so execute() only re-checks the saved ids (no local files
    # or match info needed), like after a fresh upload (codex round 14).
    from video_grouper.task_processors.tasks.upload.youtube_upload_task import (
        _only_recheck_needed,
        _waiting_on_youtube,
    )

    assert _waiting_on_youtube(str(group)) and _only_recheck_needed(str(group))

    DirectoryState(str(group), str(storage)).mark_youtube_playable(
        ["old-raw", "old-processed"]
    )
    assert YoutubeUploadTask(group_dir=group.name).restore_completed_upload(
        str(storage)
    )


def test_a_legacy_full_field_only_upload_without_local_files_is_rechecked(tmp_path):
    """Codex review round 15: a saved full-field id, no tracked output and the local
    video deleted: nothing is left to upload, so the group only re-checks YouTube."""
    import json as _json
    import shutil as _shutil

    from video_grouper.task_processors.tasks.upload.youtube_upload_task import (
        _only_recheck_needed,
        _waiting_on_youtube,
    )

    storage, group = _make_group(tmp_path)
    for sub in [p for p in group.iterdir() if p.is_dir()]:
        _shutil.rmtree(sub)
    state_file = group / "state.json"
    data = (
        _json.loads(state_file.read_text(encoding="utf-8"))
        if state_file.exists()
        else {}
    )
    data["uploaded_videos"] = {"raw": "legacy-raw"}
    state_file.write_text(_json.dumps(data), encoding="utf-8")
    assert not YoutubeUploadTask(group_dir=group.name).restore_completed_upload(
        str(storage)
    )
    assert _waiting_on_youtube(str(group)) and _only_recheck_needed(str(group))


def test_a_tracked_video_still_to_upload_is_found_without_its_raw_file(tmp_path):
    """Codex review round 16: the full-field video uploaded and its local file
    deleted, the tracked one not uploaded yet: the group isn't done."""
    from video_grouper.task_processors.tasks.upload.youtube_upload_task import (
        _only_recheck_needed,
    )

    storage, group = _make_group(tmp_path)
    DirectoryState(str(group), str(storage)).record_uploaded_video("raw", "raw-id")
    for raw in group.glob("*/*-raw.mp4"):
        raw.unlink()
    assert list(group.glob("*/*.mp4")), "the tracked video is still on disk"
    assert not _only_recheck_needed(str(group))
