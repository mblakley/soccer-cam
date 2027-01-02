"""A game is published only once YouTube will actually play its videos.

Observed 2026-12-03 (installed build 1309): an upload that YouTube's Content
ID blocked, or that was still transcoding, was reported to TTT as attached
("still transcoding after 180s; treating as uploaded"), the group was marked
complete, and TTT showed a video that does not play.

YouTube is mocked throughout: ``check_availability`` reads canned
``videos.list`` items through the real ``availability_from_item``.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from video_grouper.integrations.recordings.fake import FakeRecordingSink
from video_grouper.models import DirectoryState
from video_grouper.models.directory_state import (
    SETTLED_GROUP_STATUSES,
    UPLOAD_BLOCKED_STATUS,
)
from video_grouper.models.recording_file import RecordingFile
from video_grouper.pipeline.reprocess import apply_restart
from video_grouper.task_processors.tasks.upload import youtube_upload_task as yt_task
from video_grouper.task_processors.tasks.upload.youtube_upload_task import (
    YoutubeUploadTask,
    youtube_recheck_not_due,
)
from video_grouper.task_processors.upload_processor import UploadProcessor
from video_grouper.utils.youtube_upload import (
    YouTubeUploader,
    availability_from_item,
)


@pytest.fixture(autouse=True)
def mock_file_system():
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    yield None


# --- canned videos.list items -------------------------------------------------

PLAYS = {
    "status": {"uploadStatus": "processed"},
    "processingDetails": {"processingStatus": "succeeded"},
    "contentDetails": {},
}
TRANSCODING = {
    "status": {"uploadStatus": "uploaded"},
    "processingDetails": {"processingStatus": "processing"},
}
CLAIMED = {"status": {"uploadStatus": "rejected", "rejectionReason": "claim"}}
BLOCKED_EVERYWHERE = {
    "status": {"uploadStatus": "processed"},
    "processingDetails": {"processingStatus": "succeeded"},
    "contentDetails": {"regionRestriction": {"allowed": []}},
}


# --- availability_from_item ---------------------------------------------------


def test_a_processed_video_plays():
    a = availability_from_item(PLAYS)
    assert a.state == "ready" and a.playable and a.settled


def test_a_video_still_transcoding_is_processing():
    a = availability_from_item(TRANSCODING)
    assert a.state == "processing" and not a.playable and not a.settled


def test_processed_upload_with_processing_details_still_running_is_processing():
    item = {
        "status": {"uploadStatus": "processed"},
        "processingDetails": {"processingStatus": "processing"},
    }
    assert availability_from_item(item).state == "processing"


def test_a_content_id_claim_blocks_it_with_the_reason():
    a = availability_from_item(CLAIMED)
    assert a.state == "blocked" and a.settled
    assert "Content ID" in a.reason


def test_an_unknown_rejection_reason_is_still_named():
    a = availability_from_item(
        {"status": {"uploadStatus": "rejected", "rejectionReason": "newThing"}}
    )
    assert a.state == "blocked" and "newThing" in a.reason


def test_failed_processing_blocks_it():
    a = availability_from_item(
        {
            "status": {"uploadStatus": "uploaded"},
            "processingDetails": {
                "processingStatus": "failed",
                "processingFailureReason": "transcodeFailed",
            },
        }
    )
    assert a.state == "blocked" and "transcodeFailed" in a.reason


def test_a_failed_upload_blocks_it():
    a = availability_from_item(
        {"status": {"uploadStatus": "failed", "failureReason": "codec"}}
    )
    assert a.state == "blocked" and "codec" in a.reason


def test_an_empty_allow_list_blocks_it_everywhere():
    a = availability_from_item(BLOCKED_EVERYWHERE)
    assert a.state == "blocked" and "every country" in a.reason


def test_a_partial_region_block_still_plays_and_says_where():
    item = {**PLAYS, "contentDetails": {"regionRestriction": {"blocked": ["DE"]}}}
    a = availability_from_item(item)
    assert a.state == "ready" and "DE" in a.reason


def test_a_missing_or_deleted_video_is_gone():
    assert availability_from_item(None).state == "gone"
    assert availability_from_item({"status": {"uploadStatus": "deleted"}}).state == (
        "gone"
    )


# --- YouTubeUploader.check_availability (mocked API client) -------------------


def _uploader_with(response=None, error=None):
    uploader = YouTubeUploader.__new__(YouTubeUploader)
    uploader.skip_upload = False
    call = uploader.youtube = MagicMock()
    request = call.videos.return_value.list.return_value
    if error is not None:
        request.execute.side_effect = error
    else:
        request.execute.return_value = response
    return uploader


def test_check_availability_asks_for_processing_and_region_details():
    uploader = _uploader_with({"items": [PLAYS]})
    assert uploader.check_availability("VID").state == "ready"
    kwargs = uploader.youtube.videos.return_value.list.call_args.kwargs
    assert kwargs["id"] == "VID"
    assert set(kwargs["part"].split(",")) == {
        "status",
        "processingDetails",
        "contentDetails",
    }


def test_check_availability_reports_unknown_when_youtube_cannot_be_asked():
    a = _uploader_with(error=RuntimeError("network down")).check_availability("V")
    assert a.state == "unknown" and not a.settled


def test_check_availability_reports_gone_when_youtube_has_no_such_video():
    assert _uploader_with({"items": []}).check_availability("V").state == "gone"


# --- the whole upload, through the processor ---------------------------------


def _make_group(tmp_path):
    storage = tmp_path
    group = storage / "2026.11.29-10.00.00"
    videos = group / "2026.11.29 - Team vs Opp (Venue)"
    videos.mkdir(parents=True)
    (videos / "g-raw.mp4").write_bytes(b"x" * 16)
    (videos / "g.mp4").write_bytes(b"x" * 16)
    (group / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Team\nopponent_team_name = Opp\n"
        "location = Venue\nstart_time_offset = 00:00\ntotal_duration = \n",
        encoding="utf-8",
    )
    (storage / "client_secret.json").write_text("{}", encoding="utf-8")
    return storage, group


async def _prepare_state(group, storage):
    state = DirectoryState(str(group), str(storage))
    start = datetime(2026, 11, 29, 10, 0, 0)
    await state.add_file(
        str(group / "a.dav"),
        RecordingFile(start, start, str(group / "a.dav"), status="trimmed"),
    )
    await state.update_group_status("pipeline_complete")


class _YouTube:
    """Fake YouTubeUploader: uploads succeed, statuses come from ``items``."""

    def __init__(self, items: dict):
        self.items = items
        self.uploads: list[str] = []
        self.checks: list[str] = []

    reject: set = frozenset()  # ids YouTube rejects right after the upload

    def upload_video(self, path, title, description, **kwargs):
        vid = "TRACKED" if not path.endswith("-raw.mp4") else "FULLFIELD"
        self.uploads.append(vid)
        if vid in self.reject:
            from video_grouper.utils.youtube_upload import YouTubeUploadRejectedError

            raise YouTubeUploadRejectedError(f"YouTube rejected {vid}", video_id=vid)
        return vid

    def get_or_create_playlist(self, *args, **kwargs):
        return "PLID"

    def check_availability(self, video_id):
        self.checks.append(video_id)
        return availability_from_item(self.items.get(video_id))


async def _process(storage, group, youtube, ntfy=None, delivered=True):
    """One upload pass. *delivered*: what the sink answers for each step report
    (False: TTT did not take it)."""
    config = MagicMock()
    config.youtube.enabled = True
    config.youtube.use_mock = False
    config.youtube.privacy_status = "unlisted"
    processor = UploadProcessor(str(storage), config, ntfy_service=ntfy)
    sink = processor.recordings = FakeRecordingSink()
    sink.progress_delivered = delivered
    paths = (str(storage / "client_secret.json"), str(storage / "tok.json"))
    with (
        patch(
            "video_grouper.utils.youtube_upload.ensure_valid_token",
            return_value=(True, "ok"),
        ),
        patch(
            "video_grouper.utils.youtube_upload.get_youtube_paths", return_value=paths
        ),
        patch(
            "video_grouper.utils.youtube_upload.YouTubeUploader", return_value=youtube
        ),
        patch.object(
            YoutubeUploadTask,
            "_get_playlist_names",
            return_value=("Processed PL", "Raw PL"),
        ) as playlists,
        patch("video_grouper.web.auth_status.clear_auth_needed"),
    ):
        await processor.process_item(YoutubeUploadTask(group_dir=str(group)))
    return sink, playlists


def _state(group, storage):
    return DirectoryState(str(group), str(storage))


def _upload_steps(sink):
    return [r for _, r in sink.steps if r.step_id == "upload"]


@pytest.mark.asyncio
async def test_videos_that_play_are_published_and_the_group_completes(tmp_path):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": PLAYS, "FULLFIELD": PLAYS})

    sink, _ = await _process(storage, group, youtube)

    assert _state(group, storage).status == "complete"
    assert _upload_steps(sink)[-1].status == "complete"
    assert sink.published_videos[0][1] == "https://youtu.be/TRACKED"
    assert sink.full_field_videos == ["https://youtu.be/FULLFIELD"]
    assert _state(group, storage).get_youtube_availability() is None


class _Crash(BaseException):
    """The process dies (not an error the processor would handle)."""


@pytest.mark.asyncio
async def test_a_restart_between_upload_and_check_still_checks_before_publishing(
    tmp_path,
):
    """Every upload is saved, then the process dies before YouTube is asked. The next
    run must ask YouTube before anything is published (codex review, 2026-12-04)."""
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)

    class _DiesAtTheCheck(_YouTube):
        def check_availability(self, video_id):
            raise _Crash()

    with pytest.raises(_Crash):
        await _process(storage, group, _DiesAtTheCheck({}))
    assert _state(group, storage).get_youtube_availability()["outcome"] == "unchecked"
    assert _state(group, storage).status != "complete"

    youtube = _YouTube({"TRACKED": TRANSCODING, "FULLFIELD": PLAYS})
    sink, _ = await _process(storage, group, youtube)

    assert youtube.uploads == []  # nothing is uploaded again
    assert sorted(youtube.checks) == ["FULLFIELD", "TRACKED"]
    assert sink.published_videos == []
    assert _state(group, storage).status != "complete"


@pytest.mark.asyncio
async def test_a_video_still_transcoding_is_not_published_and_is_rechecked(tmp_path):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": TRANSCODING, "FULLFIELD": PLAYS})

    sink, _ = await _process(storage, group, youtube)

    state = _state(group, storage)
    # Not complete, not published: TTT must not get a link that won't play.
    assert state.status == "pipeline_complete"
    assert "still processing" in state.error_message
    assert sink.published_videos == []
    step = _upload_steps(sink)[-1]
    assert step.status == "running"
    assert "still processing" in step.error
    assert step.artifacts["youtube_status"] == "processing"
    assert "youtube_url" not in step.artifacts
    # Next check is scheduled a few minutes out, and until then the group
    # costs nothing: no YouTube call, no TTT report.
    record = state.get_youtube_availability()
    assert record["outcome"] == "waiting"
    assert record["videos"]["processed"]["state"] == "processing"
    assert youtube_recheck_not_due(str(group))
    sink_again, _ = await _process(storage, group, youtube)
    assert sink_again.steps == []
    assert youtube.checks == ["TRACKED", "FULLFIELD"]

    # YouTube finishes; at the next due check the game publishes, with no
    # second upload and no playlist question.
    youtube.items["TRACKED"] = PLAYS
    state.set_youtube_availability({**record, "next_check": time.time() - 1})
    sink_done, playlists = await _process(storage, group, youtube)
    assert youtube.uploads == ["TRACKED", "FULLFIELD"]
    playlists.assert_not_called()
    assert _state(group, storage).status == "complete"
    assert sink_done.published_videos[0][1] == "https://youtu.be/TRACKED"
    assert sink_done.full_field_videos == ["https://youtu.be/FULLFIELD"]
    assert _upload_steps(sink_done)[-1].status == "complete"


@pytest.mark.asyncio
async def test_a_content_id_block_flags_the_group_and_publishes_only_what_plays(
    tmp_path,
):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": CLAIMED, "FULLFIELD": PLAYS})
    ntfy = MagicMock()
    ntfy.send_notification = AsyncMock()

    sink, _ = await _process(storage, group, youtube, ntfy=ntfy)

    state = _state(group, storage)
    assert state.status == UPLOAD_BLOCKED_STATUS
    assert "ball-following video" in state.error_message
    assert "Content ID" in state.error_message
    step = _upload_steps(sink)[-1]
    assert step.status == "failed"
    assert "Content ID" in step.error
    assert step.artifacts["youtube_status"] == "blocked"
    # Only the full-field video plays, so only it is attached.
    assert [v for _, v, _ in sink.published_videos] == [None]
    assert sink.full_field_videos == ["https://youtu.be/FULLFIELD"]
    ntfy.send_notification.assert_awaited_once()
    assert "Content ID" in ntfy.send_notification.await_args.kwargs["message"]

    # A blocked group is past downloading, and the camera manager is told once.
    assert UPLOAD_BLOCKED_STATUS in SETTLED_GROUP_STATUSES
    record = state.get_youtube_availability()
    state.set_youtube_availability({**record, "next_check": time.time() - 1})
    await _process(storage, group, youtube, ntfy=ntfy)
    ntfy.send_notification.assert_awaited_once()

    # The claim is released (a dispute won): the next check publishes it.
    youtube.items["TRACKED"] = PLAYS
    record = _state(group, storage).get_youtube_availability()
    _state(group, storage).set_youtube_availability(
        {**record, "next_check": time.time() - 1}
    )
    sink_done, _ = await _process(storage, group, youtube, ntfy=ntfy)
    assert _state(group, storage).status == "complete"
    assert sink_done.published_videos[0][1] == "https://youtu.be/TRACKED"
    assert youtube.uploads == ["TRACKED", "FULLFIELD"]


@pytest.mark.asyncio
async def test_a_re_check_that_finds_it_still_blocked_reports_nothing(tmp_path):
    """TTT raises a "recording failed" alert for each "failed" report: a
    re-check every 6 hours that finds the game still blocked must not report
    the upload step again."""
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": CLAIMED, "FULLFIELD": PLAYS})
    sink, _ = await _process(storage, group, youtube)
    assert [s.status for s in _upload_steps(sink)] == ["running", "failed"]

    for _ in range(2):
        _due(group, storage)
        recheck, _ = await _process(storage, group, youtube)
        assert _upload_steps(recheck) == []
        # The full-field video still plays, and is still the game's video.
        assert recheck.full_field_videos == ["https://youtu.be/FULLFIELD"]
    assert youtube.checks.count("TRACKED") == 3
    assert _state(group, storage).status == UPLOAD_BLOCKED_STATUS


@pytest.mark.asyncio
async def test_a_re_check_that_finds_a_different_block_reports_it_once(tmp_path):
    """Still blocked, but not as before: the tracked video plays now and only
    the full-field one is blocked. The upload step must not keep the old error
    naming both; the new state is reported once, then nothing."""
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": CLAIMED, "FULLFIELD": BLOCKED_EVERYWHERE})
    first, _ = await _process(storage, group, youtube)
    assert "ball-following" in _upload_steps(first)[-1].error

    youtube.items["TRACKED"] = PLAYS
    _due(group, storage)
    changed, _ = await _process(storage, group, youtube)
    (step,) = _upload_steps(changed)
    assert step.status == "failed"
    assert "ball-following" not in step.error
    assert "full-field" in step.error.lower()
    assert changed.published_videos[0][1] == "https://youtu.be/TRACKED"

    _due(group, storage)
    unchanged, _ = await _process(storage, group, youtube)
    assert _upload_steps(unchanged) == []


@pytest.mark.asyncio
async def test_a_failed_run_whose_full_field_video_is_blocked_reports_it_once(
    tmp_path,
):
    """Processing failed, so only the full-field video is uploaded, and the
    group keeps its status. Its re-checks are quiet too while it stays
    blocked."""
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    await _state(group, storage).update_group_status("pipeline_failed")
    youtube = _YouTube({"FULLFIELD": BLOCKED_EVERYWHERE})
    first, _ = await _process(storage, group, youtube)
    assert youtube.uploads == ["FULLFIELD"]
    assert [s.status for s in _upload_steps(first)] == ["running", "failed"]

    for _ in range(2):
        _due(group, storage)
        recheck, _ = await _process(storage, group, youtube)
        assert _upload_steps(recheck) == []
    assert youtube.checks.count("FULLFIELD") == 3
    assert _state(group, storage).status == "pipeline_failed"


@pytest.mark.asyncio
async def test_a_re_check_that_finds_it_playable_reports_it_complete_once(tmp_path):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": CLAIMED, "FULLFIELD": PLAYS})
    await _process(storage, group, youtube)

    youtube.items["TRACKED"] = PLAYS  # the claim is released
    _due(group, storage)
    recheck, _ = await _process(storage, group, youtube)

    assert [s.status for s in _upload_steps(recheck)] == ["complete"]
    assert recheck.published_videos[0][1] == "https://youtu.be/TRACKED"
    assert _state(group, storage).status == "complete"


@pytest.mark.asyncio
async def test_a_restart_from_upload_of_a_blocked_game_is_reported(tmp_path):
    """A restart is asked for by someone: its result is reported, and the
    camera manager is told again, even though nothing changed on YouTube."""
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": CLAIMED, "FULLFIELD": PLAYS})
    ntfy = MagicMock()
    ntfy.send_notification = AsyncMock()
    await _process(storage, group, youtube, ntfy=ntfy)

    apply_restart(group, "upload", None, storage_path=storage, requested_by="test")
    # This fixture's video files are placeholders: the restarted pass only
    # asks YouTube, as it does once the videos are uploaded and checked. It
    # does so at once, not at the scheduled re-check hours later.
    restarted, _ = await _process(storage, group, youtube, ntfy=ntfy)

    assert [s.status for s in _upload_steps(restarted)] == ["running", "failed"]
    assert ntfy.send_notification.await_count == 2
    assert _state(group, storage).status == UPLOAD_BLOCKED_STATUS


def _restart_once_during(group, storage, target, name):
    """Patch *target*.*name* so a restart from Upload lands the first time it
    is called (that is, while a pass is under way), then call through."""
    real = getattr(target, name)
    fired = []

    def wrapper(*args, **kwargs):
        if not fired:
            fired.append(True)
            apply_restart(
                group, "upload", None, storage_path=storage, requested_by="test"
            )
        return real(*args, **kwargs)

    return patch.object(target, name, wrapper)


@pytest.mark.asyncio
async def test_a_restart_while_a_re_check_asks_youtube_is_reported(tmp_path):
    """The restart lands while a quiet re-check is waiting on YouTube's answer.
    The pass must not keep the status and schedule it began with: it reports
    the result for the restart (and tells the camera manager again), and the
    group ends upload_blocked. Later re-checks are quiet."""
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": CLAIMED, "FULLFIELD": PLAYS})
    ntfy = MagicMock()
    ntfy.send_notification = AsyncMock()
    await _process(storage, group, youtube, ntfy=ntfy)

    _due(group, storage)
    with _restart_once_during(group, storage, youtube, "check_availability"):
        during, _ = await _process(storage, group, youtube, ntfy=ntfy)
    assert [s.status for s in _upload_steps(during)] == ["failed"]
    assert ntfy.send_notification.await_count == 2
    assert _state(group, storage).status == UPLOAD_BLOCKED_STATUS

    _due(group, storage)
    later, _ = await _process(storage, group, youtube, ntfy=ntfy)
    assert _upload_steps(later) == []


@pytest.mark.asyncio
async def test_a_restart_just_before_a_re_check_saves_its_answer_is_kept(tmp_path):
    """The restart lands after the re-check read the availability record and
    before it saved YouTube's answer: the pass leaves the restart's marks (due
    now, not reported) and the status alone, and reports nothing. The next
    pass asks YouTube at once and reports the restart's result."""
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": CLAIMED, "FULLFIELD": PLAYS})
    ntfy = MagicMock()
    ntfy.send_notification = AsyncMock()
    await _process(storage, group, youtube, ntfy=ntfy)

    _due(group, storage)
    with _restart_once_during(group, storage, DirectoryState, "save_youtube_check"):
        during, _ = await _process(storage, group, youtube, ntfy=ntfy)
    assert _upload_steps(during) == []
    state = _state(group, storage)
    assert state.status == "pipeline_complete"
    record = state.get_youtube_availability()
    assert (record["next_check"], record["reported"]) == (0, False)

    after, _ = await _process(storage, group, youtube, ntfy=ntfy)
    assert [s.status for s in _upload_steps(after)] == ["running", "failed"]
    assert ntfy.send_notification.await_count == 2
    assert _state(group, storage).status == UPLOAD_BLOCKED_STATUS


@pytest.mark.asyncio
async def test_a_restart_from_upload_of_a_failed_run_reports_its_block_once(
    tmp_path,
):
    """Processing failed and the full-field video is blocked. Someone restarts
    from Upload: YouTube is asked at once, and the unchanged block is reported
    once (the step shows the restart's result) without telling the camera
    manager again. Later re-checks are quiet again."""
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    await _state(group, storage).update_group_status("pipeline_failed")
    youtube = _YouTube({"FULLFIELD": BLOCKED_EVERYWHERE})
    ntfy = MagicMock()
    ntfy.send_notification = AsyncMock()
    await _process(storage, group, youtube, ntfy=ntfy)
    assert ntfy.send_notification.await_count == 1

    apply_restart(group, "upload", None, storage_path=storage, requested_by="test")
    restarted, _ = await _process(storage, group, youtube, ntfy=ntfy)

    assert [s.status for s in _upload_steps(restarted)] == ["running", "failed"]
    assert "full-field" in _upload_steps(restarted)[-1].error.lower()
    assert youtube.checks.count("FULLFIELD") == 2
    assert ntfy.send_notification.await_count == 1
    assert _state(group, storage).status == "pipeline_failed"

    _due(group, storage)
    later, _ = await _process(storage, group, youtube, ntfy=ntfy)
    assert _upload_steps(later) == []


@pytest.mark.asyncio
async def test_a_block_report_ttt_did_not_take_is_sent_again_at_the_re_check(
    tmp_path,
):
    """TTT was unreachable when the block was found: the upload step there
    still says "running". The next re-check finds the same block and reports
    it again, without telling the camera manager again; once TTT has it, the
    re-checks are quiet."""
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": CLAIMED, "FULLFIELD": PLAYS})
    ntfy = MagicMock()
    ntfy.send_notification = AsyncMock()
    lost, _ = await _process(storage, group, youtube, ntfy=ntfy, delivered=False)
    assert [s.status for s in _upload_steps(lost)] == ["running", "failed"]

    for _ in range(2):  # still unreachable: sent again each time
        _due(group, storage)
        retried, _ = await _process(storage, group, youtube, ntfy=ntfy, delivered=False)
        assert [s.status for s in _upload_steps(retried)] == ["running", "failed"]

    _due(group, storage)
    repaired, _ = await _process(storage, group, youtube, ntfy=ntfy)
    assert [s.status for s in _upload_steps(repaired)] == ["running", "failed"]
    assert "ball-following" in _upload_steps(repaired)[-1].error

    _due(group, storage)
    quiet, _ = await _process(storage, group, youtube, ntfy=ntfy)
    assert _upload_steps(quiet) == []
    assert ntfy.send_notification.await_count == 1
    assert _state(group, storage).status == UPLOAD_BLOCKED_STATUS


@pytest.mark.asyncio
async def test_nothing_plays_so_nothing_is_published(tmp_path):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": CLAIMED, "FULLFIELD": BLOCKED_EVERYWHERE})

    sink, _ = await _process(storage, group, youtube)

    assert _state(group, storage).status == UPLOAD_BLOCKED_STATUS
    assert sink.published_videos == []
    assert _upload_steps(sink)[-1].status == "failed"


@pytest.mark.asyncio
async def test_a_video_processing_for_a_day_is_flagged(tmp_path):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": TRANSCODING, "FULLFIELD": PLAYS})
    await _process(storage, group, youtube)

    state = _state(group, storage)
    record = state.get_youtube_availability()
    day = yt_task.YOUTUBE_PROCESSING_LIMIT_SECONDS
    state.set_youtube_availability(
        {**record, "since": time.time() - day - 1, "next_check": time.time() - 1}
    )
    sink, _ = await _process(storage, group, youtube)

    state = _state(group, storage)
    assert state.status == UPLOAD_BLOCKED_STATUS
    assert "after 24 hours" in state.error_message
    assert _upload_steps(sink)[-1].status == "failed"
    assert sink.published_videos[0][1] is None  # the full-field one plays
    assert state.get_youtube_availability()["next_check"] > time.time() + 3600


@pytest.mark.asyncio
async def test_recheck_backs_off_after_the_first_hour(tmp_path):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": TRANSCODING, "FULLFIELD": PLAYS})
    await _process(storage, group, youtube)
    state = _state(group, storage)
    record = state.get_youtube_availability()
    first_wait = record["next_check"] - record["checked_at"]
    assert first_wait == yt_task.YOUTUBE_RECHECK_EARLY_SECONDS

    state.set_youtube_availability(
        {**record, "since": time.time() - 2 * 3600, "next_check": time.time() - 1}
    )
    await _process(storage, group, youtube)
    record = _state(group, storage).get_youtube_availability()
    assert record["next_check"] - record["checked_at"] == (
        yt_task.YOUTUBE_RECHECK_SECONDS
    )


def test_an_unreadable_availability_record_never_blocks_the_upload(tmp_path):
    storage, group = _make_group(tmp_path)
    state_file = group / "state.json"
    state_file.write_text(
        json.dumps({"files": {}, "youtube_availability": {"next_check": "soon"}}),
        encoding="utf-8",
    )
    assert youtube_recheck_not_due(str(group)) is False
    assert os.path.exists(state_file)


# --- the state auditor --------------------------------------------------------


def _auditor(storage):
    from video_grouper.task_processors.state_auditor import StateAuditor

    auditor = StateAuditor.__new__(StateAuditor)
    auditor.storage_path = str(storage)
    auditor.config = MagicMock()
    auditor.config.youtube.enabled = True
    auditor.video_processor = MagicMock()
    auditor.video_processor.upload_processor.add_work = AsyncMock()
    return auditor


@pytest.mark.asyncio
async def test_auditor_requeues_a_blocked_group_only_when_a_check_is_due(tmp_path):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    state = _state(group, storage)
    await state.update_group_status(UPLOAD_BLOCKED_STATUS, "YouTube: claimed")
    state.set_youtube_availability(
        {"outcome": "blocked", "next_check": time.time() + 600}
    )
    auditor = _auditor(storage)
    add_work = auditor.video_processor.upload_processor.add_work

    with patch.object(auditor, "_queue_upload", wraps=auditor._queue_upload) as queue:
        await auditor._audit_directory(str(group))
    queue.assert_awaited_once()  # upload_blocked is audited for re-checks...
    add_work.assert_not_awaited()  # ...but nothing is queued before it's due

    state.set_youtube_availability(
        {"outcome": "blocked", "next_check": time.time() - 1}
    )
    await auditor._audit_directory(str(group))
    add_work.assert_awaited_once()


@pytest.mark.asyncio
async def test_auditor_says_an_upload_is_queued_only_when_it_is_added(tmp_path, caplog):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    auditor = _auditor(storage)
    upload = UploadProcessor(str(storage), auditor.config)
    auditor.video_processor.upload_processor = upload
    with caplog.at_level("INFO"):
        for _ in range(3):
            await auditor._audit_directory(str(group))
    assert len([m for m in caplog.messages if "Added item to queue" in m]) == 1
    assert not [m for m in caplog.messages if "Queued YouTube upload" in m]
    assert upload._queue is not None and upload._queue.qsize() == 1


# --- review follow-ups ------------------------------------------------------------


def _due(group, storage, **changes):
    state = _state(group, storage)
    record = state.get_youtube_availability()
    state.set_youtube_availability({**record, "next_check": time.time() - 1, **changes})


@pytest.mark.asyncio
async def test_a_claim_found_during_the_upload_is_blocked_not_reuploaded(tmp_path):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": CLAIMED, "FULLFIELD": PLAYS})
    youtube.reject = {"TRACKED"}

    sink, _ = await _process(storage, group, youtube)

    state = _state(group, storage)
    assert state.status == UPLOAD_BLOCKED_STATUS
    assert state.get_uploaded_videos() == {"processed": "TRACKED", "raw": "FULLFIELD"}
    assert _upload_steps(sink)[-1].status == "failed"
    _due(group, storage)
    await _process(storage, group, youtube)
    assert youtube.uploads == ["TRACKED", "FULLFIELD"]  # never sent twice


@pytest.mark.asyncio
async def test_a_block_is_reported_at_once_while_the_other_video_processes(tmp_path):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": CLAIMED, "FULLFIELD": TRANSCODING})
    ntfy = MagicMock()
    ntfy.send_notification = AsyncMock()

    sink, _ = await _process(storage, group, youtube, ntfy=ntfy)

    state = _state(group, storage)
    assert state.status == UPLOAD_BLOCKED_STATUS
    assert _upload_steps(sink)[-1].status == "failed"
    ntfy.send_notification.assert_awaited_once()
    assert sink.published_videos == []
    record = state.get_youtube_availability()
    # The processing one keeps the quick re-check...
    assert record["next_check"] - record["checked_at"] == (
        yt_task.YOUTUBE_RECHECK_EARLY_SECONDS
    )
    # ...and is published once it plays; the blocked one is not.
    youtube.items["FULLFIELD"] = PLAYS
    _due(group, storage)
    sink2, _ = await _process(storage, group, youtube, ntfy=ntfy)
    assert sink2.published_videos[0][1] is None
    assert sink2.full_field_videos == ["https://youtu.be/FULLFIELD"]
    ntfy.send_notification.assert_awaited_once()


@pytest.mark.asyncio
async def test_status_lookups_failing_for_a_day_do_not_flag_the_game(tmp_path):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": TRANSCODING, "FULLFIELD": PLAYS})
    await _process(storage, group, youtube)

    youtube.check_availability = lambda vid: (
        availability_from_item(youtube.items[vid])
        if vid == "FULLFIELD"
        else yt_task_unknown()
    )
    day = yt_task.YOUTUBE_PROCESSING_LIMIT_SECONDS
    _due(group, storage, since=time.time() - day - 1)
    sink, _ = await _process(storage, group, youtube)

    state = _state(group, storage)
    assert state.status == "pipeline_complete"
    assert _upload_steps(sink)[-1].status == "running"
    assert "could not read" in state.error_message


def yt_task_unknown():
    from video_grouper.utils.youtube_upload import VideoAvailability

    return VideoAvailability("unknown", "could not read its status: network down")


@pytest.mark.asyncio
async def test_a_recheck_needs_no_local_video_files(tmp_path):
    import shutil

    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": TRANSCODING, "FULLFIELD": PLAYS})
    await _process(storage, group, youtube)

    # Disk space was freed: the videos and match info are gone locally.
    for child in group.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
    (group / "match_info.ini").unlink()
    youtube.items["TRACKED"] = PLAYS
    _due(group, storage)
    sink, playlists = await _process(storage, group, youtube)

    assert _state(group, storage).status == "complete"
    assert sink.published_videos[0][1] == "https://youtu.be/TRACKED"
    playlists.assert_not_called()


# --- second review --------------------------------------------------------------


def test_check_availability_signs_in_when_it_has_not_uploaded(monkeypatch):
    uploader = YouTubeUploader.__new__(YouTubeUploader)
    uploader.skip_upload = False
    uploader.youtube = None
    client = MagicMock()
    client.videos.return_value.list.return_value.execute.return_value = {
        "items": [PLAYS]
    }

    def sign_in():
        uploader.youtube = client
        return True

    monkeypatch.setattr(uploader, "_authenticate_headless", sign_in, raising=False)
    assert uploader.check_availability("V").state == "ready"


def test_check_availability_in_smoke_test_mode_reports_ready():
    uploader = YouTubeUploader.__new__(YouTubeUploader)
    uploader.skip_upload = True
    uploader.youtube = None
    assert uploader.check_availability("smoke-abc").playable


@pytest.mark.asyncio
async def test_a_recheck_still_uploads_a_processed_video_that_appeared(tmp_path):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    state = _state(group, storage)
    state.record_uploaded_video("raw", "FULLFIELD")
    state.set_youtube_availability({"outcome": "waiting", "next_check": 0})
    youtube = _YouTube({"TRACKED": PLAYS, "FULLFIELD": PLAYS})

    await _process(storage, group, youtube)

    assert youtube.uploads == ["TRACKED"]  # not skipped by the re-check path
    assert _state(group, storage).status == "complete"


@pytest.mark.asyncio
async def test_failed_lookups_before_processing_do_not_age_the_limit(tmp_path):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": TRANSCODING, "FULLFIELD": PLAYS})
    youtube.check_availability = lambda vid: (
        yt_task_unknown()
        if vid == "TRACKED"
        else availability_from_item(youtube.items[vid])
    )
    await _process(storage, group, youtube)
    day = yt_task.YOUTUBE_PROCESSING_LIMIT_SECONDS
    _due(group, storage, since=time.time() - day - 1)

    # Lookups work again, and YouTube says "processing": a fresh clock.
    youtube.check_availability = lambda vid: availability_from_item(youtube.items[vid])
    await _process(storage, group, youtube)

    state = _state(group, storage)
    assert state.status == "pipeline_complete"
    assert state.get_youtube_availability()["outcome"] == "waiting"


@pytest.mark.asyncio
async def test_a_rejection_seen_during_upload_stays_blocked_if_lookup_fails(tmp_path):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"FULLFIELD": PLAYS})
    youtube.reject = {"TRACKED"}
    youtube.check_availability = lambda vid: (
        yt_task_unknown()
        if vid == "TRACKED"
        else availability_from_item(youtube.items[vid])
    )

    sink, _ = await _process(storage, group, youtube)

    assert _state(group, storage).status == UPLOAD_BLOCKED_STATUS
    assert _upload_steps(sink)[-1].status == "failed"


@pytest.mark.asyncio
async def test_a_cleared_block_leaves_upload_blocked_while_the_other_processes(
    tmp_path,
):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": CLAIMED, "FULLFIELD": TRANSCODING})
    await _process(storage, group, youtube)
    assert _state(group, storage).status == UPLOAD_BLOCKED_STATUS

    youtube.items["TRACKED"] = PLAYS  # claim released; full-field still going
    _due(group, storage)
    await _process(storage, group, youtube)

    state = _state(group, storage)
    assert state.status == "pipeline_complete"
    assert state.get_youtube_availability()["outcome"] == "waiting"


# --- a published video YouTube blocks later -------------------------------------

HOUR = 3600


async def _check_watch(storage, youtube, now, ntfy=None, sink=None):
    """Run the state auditor's published-video check with a fake YouTube."""
    config = MagicMock()
    config.youtube.enabled = True
    processor = UploadProcessor(str(storage), config, ntfy_service=ntfy)
    processor.recordings = sink or FakeRecordingSink()
    paths = (str(storage / "client_secret.json"), str(storage / "tok.json"))
    with (
        patch(
            "video_grouper.utils.youtube_upload.get_youtube_paths", return_value=paths
        ),
        patch(
            "video_grouper.utils.youtube_upload.YouTubeUploader", return_value=youtube
        ),
    ):
        await processor.check_published_videos(now=now)
    return processor.recordings


def _watch(storage):
    from video_grouper.models.published_video_watch import PublishedVideoWatch

    return PublishedVideoWatch(str(storage)).entries()


@pytest.mark.asyncio
async def test_a_published_video_blocked_later_is_reported_unavailable_then_restored(
    tmp_path, monkeypatch
):
    import shutil

    monkeypatch.setattr(FakeRecordingSink, "recording_ref", lambda self, g: "REC-1")
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": PLAYS, "FULLFIELD": PLAYS})
    await _process(storage, group, youtube)
    published_at = time.time()
    entry = _watch(storage)[group.name]
    assert entry["recording_ref"] == "REC-1"
    assert {k: v["id"] for k, v in entry["videos"].items()} == {
        "processed": "TRACKED",
        "raw": "FULLFIELD",
    }
    # Archiving removes the group's folder: the watch does not need it.
    shutil.rmtree(group)
    ntfy = AsyncMock()

    # Not due yet: YouTube is not asked.
    youtube.checks.clear()
    await _check_watch(storage, youtube, published_at + HOUR, ntfy)
    assert youtube.checks == []

    # A Content ID claim six hours later.
    youtube.items["TRACKED"] = CLAIMED
    sink = await _check_watch(storage, youtube, published_at + 6 * HOUR + 1, ntfy)
    assert [(u, ref) for _, u, _, ref in sink.unavailable] == [
        ("https://youtu.be/TRACKED", "REC-1")
    ]
    assert "Content ID claim" in sink.unavailable[0][2]
    assert ntfy.send_notification.await_count == 1
    assert sink.published_videos == []

    # Still claimed at the next check: not reported or notified again.
    sink = await _check_watch(storage, youtube, published_at + 12 * HOUR + 2, ntfy)
    assert sink.unavailable == []
    assert ntfy.send_notification.await_count == 1

    # The claim is released: the mark is undone by recording id (the folder is gone).
    youtube.items["TRACKED"] = PLAYS
    sink = await _check_watch(storage, youtube, published_at + 18 * HOUR + 3, ntfy)
    assert [(u, ref) for _, u, ref in sink.available] == [
        ("https://youtu.be/TRACKED", "REC-1")
    ]
    video = _watch(storage)[group.name]["videos"]["processed"]
    assert video["blocked"] is None and not video["reported"]


@pytest.mark.asyncio
async def test_a_failed_unavailable_report_is_retried_without_notifying_again(
    tmp_path, monkeypatch
):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": PLAYS, "FULLFIELD": PLAYS})
    await _process(storage, group, youtube)
    t0 = time.time()
    youtube.items["FULLFIELD"] = BLOCKED_EVERYWHERE
    ntfy = AsyncMock()

    offline = FakeRecordingSink()
    monkeypatch.setattr(offline, "video_unavailable", AsyncMock(return_value=False))
    await _check_watch(storage, youtube, t0 + 6 * HOUR + 1, ntfy, sink=offline)
    assert ntfy.send_notification.await_count == 1

    sink = await _check_watch(storage, youtube, t0 + 12 * HOUR + 2, ntfy)
    assert [u for _, u, _, _ in sink.unavailable] == ["https://youtu.be/FULLFIELD"]
    assert ntfy.send_notification.await_count == 1


@pytest.mark.asyncio
async def test_still_processing_or_unreadable_is_not_a_late_block(tmp_path):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": PLAYS, "FULLFIELD": PLAYS})
    await _process(storage, group, youtube)
    # The tracked video is being re-processed; the full-field lookup fails.
    youtube.check_availability = lambda vid: (
        availability_from_item(TRANSCODING) if vid == "TRACKED" else yt_task_unknown()
    )
    sink = await _check_watch(storage, youtube, time.time() + 6 * HOUR + 1)
    assert sink.unavailable == []


def test_the_watch_ends_after_a_week_but_not_while_a_video_is_blocked(tmp_path):
    """Holistic review F5: a blocked video may be shown as unavailable in TTT;
    it is watched until it plays again and that is undone, however long."""
    from video_grouper.models.published_video_watch import (
        PUBLISHED_RECHECK_SECONDS,
        PUBLISHED_WATCH_SECONDS,
        PublishedVideoWatch,
    )

    watch = PublishedVideoWatch(str(tmp_path))
    watch.add(str(tmp_path / "a"), {"raw": "A"}, None, None, now=0)
    watch.add(str(tmp_path / "b"), {"raw": "B"}, None, None, now=0)
    watch.apply(
        "b", {"raw": {"id": "B", "published_at": 0, "blocked": "claimed"}}, next_check=0
    )

    grace = PUBLISHED_RECHECK_SECONDS
    assert set(watch.due(PUBLISHED_WATCH_SECONDS + grace + 1)) == {"b"}
    assert set(watch.entries()) == {"b"}
    assert set(watch.due(365 * 24 * 3600)) == {"b"}
    watch.apply(
        "b",
        {"raw": {"id": "B", "published_at": 0, "blocked": None, "reported": False}},
        next_check=0,
    )
    assert watch.due(365 * 24 * 3600) == {}
    assert watch.entries() == {}


def test_the_ttt_sink_marks_the_video_unavailable_by_recording_id():
    from video_grouper.integrations.recordings.sources.ttt import TTTRecordingSink

    sink = TTTRecordingSink.__new__(TTTRecordingSink)
    sink._client = MagicMock()
    sink._client.mark_recording_video_unavailable.return_value = {"marked": 1}
    sink._signed_in = AsyncMock(return_value=True)

    ok = asyncio.run(
        sink.video_unavailable(
            "/gone/group", "https://youtu.be/V", "blocked", recording_ref="REC-9"
        )
    )

    assert ok is True
    sink._client.mark_recording_video_unavailable.assert_called_once_with(
        "REC-9", "https://youtu.be/V", "blocked"
    )


def test_ttt_client_posts_to_the_video_unavailable_endpoint():
    from video_grouper.api_integrations.ttt_api import TTTApiClient

    client = TTTApiClient.__new__(TTTApiClient)
    client.api_base_url = "https://ttt.example"
    client._request = MagicMock(return_value={"marked": 1})

    client.mark_recording_video_unavailable("REC-9", "https://youtu.be/V", "x" * 400)

    method, url = client._request.call_args.args
    assert method == "POST"
    assert url == (
        "https://ttt.example/api/internal/device-link/recordings/REC-9/video-unavailable"
    )
    body = client._request.call_args.kwargs["json"]
    assert body["video_url"] == "https://youtu.be/V" and len(body["reason"]) == 300


@pytest.mark.asyncio
async def test_every_audit_pass_asks_for_the_due_published_video_checks(tmp_path):
    auditor = _auditor(tmp_path)
    auditor._startup_cleanup_done = True
    check = auditor.video_processor.upload_processor.check_published_videos = (
        AsyncMock()
    )

    await auditor.discover_work()
    check.assert_awaited_once()

    auditor.config.youtube.enabled = False
    await auditor.discover_work()
    check.assert_awaited_once()  # YouTube off: nothing to check


@pytest.mark.asyncio
async def test_a_failed_notification_is_sent_again_at_the_next_check(tmp_path):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": PLAYS, "FULLFIELD": PLAYS})
    await _process(storage, group, youtube)
    t0 = time.time()
    youtube.items["TRACKED"] = CLAIMED
    ntfy = AsyncMock()
    ntfy.send_notification.return_value = False  # NTFY was down

    await _check_watch(storage, youtube, t0 + 6 * HOUR + 1, ntfy)
    ntfy.send_notification.return_value = True
    await _check_watch(storage, youtube, t0 + 12 * HOUR + 2, ntfy)
    await _check_watch(storage, youtube, t0 + 18 * HOUR + 3, ntfy)

    assert ntfy.send_notification.await_count == 2  # failed once, sent once


@pytest.mark.asyncio
async def test_a_lookup_that_raises_does_not_stop_the_other_checks(tmp_path):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": PLAYS, "FULLFIELD": PLAYS})
    await _process(storage, group, youtube)
    t0 = time.time()

    def check(vid):
        if vid == "TRACKED":
            raise RuntimeError("token file is corrupt")
        return availability_from_item(BLOCKED_EVERYWHERE)

    youtube.check_availability = check
    sink = await _check_watch(storage, youtube, t0 + 6 * HOUR + 1)

    assert [u for _, u, _, _ in sink.unavailable] == ["https://youtu.be/FULLFIELD"]
    # The unreadable one is asked again soon, not in six hours.
    assert _watch(storage)[group.name]["next_check"] < t0 + 7 * HOUR


def test_a_check_never_overwrites_a_video_published_meanwhile(tmp_path):
    from video_grouper.models.published_video_watch import PublishedVideoWatch

    watch = PublishedVideoWatch(str(tmp_path))
    watch.add(str(tmp_path / "g"), {"processed": "P"}, None, None, now=0)
    snapshot = watch.due(7 * 3600)  # a check reads the entry ...
    assert "g" in snapshot
    # ... the full-field video is published while YouTube is being asked ...
    watch.add(str(tmp_path / "g"), {"raw": "R"}, None, None, now=5)
    # ... and the check saves what it found about the processed one only.
    watch.apply(
        "g",
        {"processed": {"id": "P", "published_at": 0, "blocked": "claimed"}},
        next_check=99,
    )

    videos = watch.entries()["g"]["videos"]
    assert videos["raw"]["id"] == "R" and videos["raw"]["blocked"] is None
    assert videos["processed"]["blocked"] == "claimed"


def test_a_late_block_not_yet_reported_keeps_its_month(tmp_path):
    from video_grouper.models.published_video_watch import (
        PUBLISHED_WATCH_SECONDS,
        PublishedVideoWatch,
    )

    watch = PublishedVideoWatch(str(tmp_path))
    watch.add(str(tmp_path / "g"), {"raw": "R"}, None, None, now=0)
    # Found blocked on day 7, but the sink could not record it yet.
    watch.apply(
        "g",
        {
            "raw": {
                "id": "R",
                "published_at": 0,
                "blocked": "claimed",
                "reported": False,
            }
        },
        0,
    )
    assert "g" in watch.due(PUBLISHED_WATCH_SECONDS + 2 * 24 * 3600)


def test_each_video_is_watched_for_a_week_from_its_own_publication(tmp_path):
    from video_grouper.models.published_video_watch import (
        PUBLISHED_WATCH_SECONDS,
        PublishedVideoWatch,
    )

    day = 24 * 3600
    watch = PublishedVideoWatch(str(tmp_path))
    watch.add(str(tmp_path / "g"), {"processed": "P"}, None, None, now=0)
    watch.add(str(tmp_path / "g"), {"raw": "R"}, None, None, now=6 * day)

    watch.due(PUBLISHED_WATCH_SECONDS + day)
    assert set(watch.entries()["g"]["videos"]) == {"raw"}


def test_ttt_client_posts_to_the_video_available_endpoint():
    from video_grouper.api_integrations.ttt_api import TTTApiClient

    client = TTTApiClient.__new__(TTTApiClient)
    client.api_base_url = "https://ttt.example"
    client._request = MagicMock(return_value={"marked": 1})

    client.mark_recording_video_available("REC-9", "https://youtu.be/V")

    client._request.assert_called_once_with(
        "POST",
        "https://ttt.example/api/internal/device-link/recordings/REC-9/video-available",
        json={"video_url": "https://youtu.be/V"},
    )


def test_the_last_check_after_the_window_still_runs(tmp_path):
    from video_grouper.models.published_video_watch import (
        PUBLISHED_WATCH_SECONDS,
        PublishedVideoWatch,
    )

    watch = PublishedVideoWatch(str(tmp_path))
    watch.add(str(tmp_path / "g"), {"raw": "R"}, None, None, now=0)
    watch.apply("g", {}, next_check=PUBLISHED_WATCH_SECONDS + 60)
    assert "g" in watch.due(PUBLISHED_WATCH_SECONDS + 120)


def test_a_stale_check_never_overwrites_a_republished_same_id_video(tmp_path):
    from video_grouper.models.published_video_watch import PublishedVideoWatch

    watch = PublishedVideoWatch(str(tmp_path))
    watch.add(str(tmp_path / "g"), {"raw": "R"}, None, None, now=0)
    stale = watch.due(7 * 3600)["g"]["videos"]["raw"]
    watch.add(str(tmp_path / "g"), {"raw": "R"}, None, None, now=100)  # republished
    watch.apply(
        "g",
        {"raw": {"id": "R", "published_at": stale["published_at"], "blocked": "x"}},
        next_check=99,
    )
    assert watch.entries()["g"]["videos"]["raw"]["blocked"] is None


@pytest.mark.asyncio
async def test_a_released_claim_is_undone_even_if_the_report_was_not_acknowledged(
    tmp_path, monkeypatch
):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": PLAYS, "FULLFIELD": PLAYS})
    await _process(storage, group, youtube)
    t0 = time.time()
    youtube.items["TRACKED"] = CLAIMED
    lost_ack = FakeRecordingSink()
    monkeypatch.setattr(lost_ack, "video_unavailable", AsyncMock(return_value=False))
    await _check_watch(storage, youtube, t0 + 6 * HOUR + 1, sink=lost_ack)

    youtube.items["TRACKED"] = PLAYS
    sink = await _check_watch(storage, youtube, t0 + 12 * HOUR + 2)

    assert [u for _, u, _ in sink.available] == ["https://youtu.be/TRACKED"]
    assert _watch(storage)[group.name]["videos"]["processed"]["blocked"] is None


def test_the_ttt_sink_counts_nothing_marked_as_not_reported():
    from video_grouper.integrations.recordings.sources.ttt import TTTRecordingSink

    sink = TTTRecordingSink.__new__(TTTRecordingSink)
    sink._client = MagicMock()
    sink._client.mark_recording_video_unavailable.return_value = {"marked": 0}
    sink._signed_in = AsyncMock(return_value=True)

    assert (
        asyncio.run(
            sink.video_unavailable("/g", "https://youtu.be/V", "x", recording_ref="R")
        )
        is False
    )


@pytest.mark.asyncio
async def test_a_block_is_saved_before_the_sink_is_told(tmp_path, monkeypatch):
    """Codex review round 20: the service stops after the sink took the report
    but before the check saved it; a later check still undoes it."""
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": PLAYS, "FULLFIELD": PLAYS})
    await _process(storage, group, youtube)
    t0 = time.time()
    youtube.items["TRACKED"] = CLAIMED
    crashing = FakeRecordingSink()

    async def taken_then_stop(*args, **kwargs):
        raise KeyboardInterrupt  # the sink took it; the process dies here

    monkeypatch.setattr(crashing, "video_unavailable", taken_then_stop)
    with pytest.raises(KeyboardInterrupt):
        await _check_watch(storage, youtube, t0 + 6 * HOUR + 1, sink=crashing)

    youtube.items["TRACKED"] = PLAYS
    sink = await _check_watch(storage, youtube, t0 + 6 * HOUR + 2)
    assert [u for _, u, _ in sink.available] == ["https://youtu.be/TRACKED"]


@pytest.mark.asyncio
async def test_a_video_youtube_no_longer_has_is_uploaded_again(tmp_path):
    """Holistic review F3: YouTube dropped an accepted upload. Two checks in a
    row say it's gone, so its receipt is forgotten and the next run uploads it
    again, instead of the group re-checking a dead id in upload_blocked forever."""
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"FULLFIELD": PLAYS})  # TRACKED: not on YouTube

    def due_now():
        state = _state(group, storage)
        record = state.get_youtube_availability()
        state.set_youtube_availability({**record, "next_check": 0})

    await _process(storage, group, youtube)
    assert _state(group, storage).status == "upload_blocked"
    due_now()
    await _process(storage, group, youtube)  # gone twice: forget the receipt
    assert "processed" not in _state(group, storage).get_uploaded_videos()

    youtube.items["TRACKED"] = PLAYS
    await _process(storage, group, youtube)
    assert youtube.uploads == ["TRACKED", "FULLFIELD", "TRACKED"]
    assert _state(group, storage).status == "complete"


@pytest.mark.asyncio
async def test_a_game_queued_again_after_its_upload_is_not_uploaded_again(tmp_path):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": PLAYS, "FULLFIELD": PLAYS})
    await _process(storage, group, youtube)
    assert _state(group, storage).status == "complete"
    await _process(storage, group, youtube)
    assert youtube.uploads == ["TRACKED", "FULLFIELD"]


@pytest.mark.asyncio
async def test_a_game_queued_again_while_youtube_processes_it_is_not_uploaded_again(
    tmp_path,
):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"TRACKED": TRANSCODING, "FULLFIELD": PLAYS})
    await _process(storage, group, youtube)
    assert _state(group, storage).status == "pipeline_complete"
    await _process(storage, group, youtube)
    state = _state(group, storage)
    state.set_youtube_availability(
        {**state.get_youtube_availability(), "next_check": 0}
    )
    youtube.items["TRACKED"] = PLAYS
    await _process(storage, group, youtube)
    assert _state(group, storage).status == "complete"
    assert youtube.uploads == ["TRACKED", "FULLFIELD"]


@pytest.mark.asyncio
async def test_one_gone_lookup_does_not_upload_again(tmp_path):
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)
    youtube = _YouTube({"FULLFIELD": PLAYS})
    await _process(storage, group, youtube)
    assert _state(group, storage).get_uploaded_videos().get("processed") == "TRACKED"


@pytest.mark.asyncio
async def test_a_stop_right_after_youtube_accepts_a_game_video_does_not_upload_it_again(
    tmp_path,
):
    """Holistic review F2: the id is saved as YouTube returns it, so a stop during
    the processing check or playlist insert doesn't send the video again."""
    storage, group = _make_group(tmp_path)
    await _prepare_state(group, storage)

    class _Stop(BaseException):
        pass

    class _StopsAfterAccepting(_YouTube):
        def upload_video(self, path, title, description, **kwargs):
            vid = super().upload_video(path, title, description, **kwargs)
            kwargs["on_video_id"](vid)
            raise _Stop()

    youtube = _StopsAfterAccepting({"TRACKED": PLAYS, "FULLFIELD": PLAYS})
    with pytest.raises(_Stop):
        await _process(storage, group, youtube)
    assert _state(group, storage).get_uploaded_videos() == {"processed": "TRACKED"}

    youtube = _YouTube({"TRACKED": PLAYS, "FULLFIELD": PLAYS})
    await _process(storage, group, youtube)
    assert youtube.uploads == ["FULLFIELD"]
    assert _state(group, storage).status == "complete"
