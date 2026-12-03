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

import json
import os
from unittest.mock import MagicMock, patch

import pytest

from video_grouper.models import DirectoryState
from video_grouper.task_processors.tasks.upload.youtube_upload_task import (
    YoutubeUploadTask,
)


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


async def _run(tmp_path, already, status=None, during_upload=None):
    storage, group = _make_group(tmp_path)
    if status is not None:
        (group / "state.json").write_text(
            json.dumps({"status": status, "files": {}}), encoding="utf-8"
        )
    if already:
        st = DirectoryState(str(group), str(storage))
        for kind, vid in already.items():
            st.record_uploaded_video(kind, vid)

    uploaded: list[str] = []

    def fake_upload(path, title, description, privacy_status=None, playlist_id=None):
        uploaded.append(os.path.basename(path))
        if during_upload is not None:
            during_upload(group)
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


def _status(tmp_path):
    return DirectoryState(str(tmp_path / "2026.07.11-10.56.44"), str(tmp_path)).status


@pytest.mark.asyncio
async def test_failed_processing_uploads_only_the_full_field_video(tmp_path):
    """Processing failed: the full-field video still goes up. The file at the
    processed path (a partial render, possibly) does not, and the group stays
    ``pipeline_failed`` so it can be retried and is not archived."""
    ok, uploaded, recorded, ids = await _run(
        tmp_path, already=None, status="pipeline_failed"
    )
    assert ok is True
    assert uploaded == ["g-raw.mp4"]
    assert recorded == {"raw": "NEWID-g-raw.mp4"}
    assert ids == (None, "NEWID-g-raw.mp4")
    assert _status(tmp_path) == "pipeline_failed"


@pytest.mark.asyncio
async def test_a_successful_retry_uploads_the_processed_video_once(tmp_path):
    """After a retry completes processing, only the processed video is new."""
    ok, uploaded, recorded, _ = await _run(
        tmp_path, already={"raw": "FULLFIELD"}, status="pipeline_complete"
    )
    assert ok is True
    assert uploaded == ["g.mp4"]
    assert recorded == {"raw": "FULLFIELD", "processed": "NEWID-g.mp4"}
    assert _status(tmp_path) == "complete"


@pytest.mark.parametrize("status", ["pipeline_queued_reprocess", "pipeline_cancelled"])
@pytest.mark.asyncio
async def test_a_queued_or_cancelled_run_uploads_only_the_full_field_video(
    tmp_path, status
):
    """A retry queued before this upload starts moves the group off
    ``pipeline_failed``, but its render is not done: the file at the processed
    path is still the failed run's. Only the full-field video goes up, and the
    status is left for the retry."""
    ok, uploaded, recorded, _ = await _run(tmp_path, already=None, status=status)
    assert ok is True
    assert uploaded == ["g-raw.mp4"]
    assert "processed" not in recorded
    assert _status(tmp_path) == status


@pytest.mark.asyncio
async def test_a_running_pipeline_uploads_only_the_full_field_video(tmp_path):
    def running(_group):
        return True

    with patch("video_grouper.pipeline.reprocess.is_pipeline_running", running):
        ok, uploaded, _, _ = await _run(tmp_path, already=None, status="trimmed")
    assert ok is True
    assert uploaded == ["g-raw.mp4"]
    assert _status(tmp_path) == "trimmed"


@pytest.mark.asyncio
async def test_a_retry_that_finishes_during_the_full_field_upload_is_uploaded(
    tmp_path,
):
    """The retry completes while the hour-long full-field upload runs. Its own
    upload request is dropped (this task holds the queue slot), so this task
    uploads the processed video before it ends."""

    def retry_completes(group):
        state = json.loads((group / "state.json").read_text(encoding="utf-8"))
        if state["status"] == "pipeline_failed":
            state["status"] = "pipeline_complete"
            (group / "state.json").write_text(json.dumps(state), encoding="utf-8")

    ok, uploaded, recorded, ids = await _run(
        tmp_path, already=None, status="pipeline_failed", during_upload=retry_completes
    )
    assert ok is True
    assert uploaded == ["g-raw.mp4", "g.mp4"]
    assert recorded == {"raw": "NEWID-g-raw.mp4", "processed": "NEWID-g.mp4"}
    assert ids == ("NEWID-g.mp4", "NEWID-g-raw.mp4")
    assert _status(tmp_path) == "complete"
