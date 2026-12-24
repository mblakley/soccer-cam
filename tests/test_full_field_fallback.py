"""The full-field video while processing runs, and when it fails.

It uploads as soon as the game is trimmed; the tracked video joins it once
processing finishes.

A failed processing step (a detection or render failure) must not hold back
the full-field video: it uploads through the ordinary upload path and is
published on its own, the failure stays visible, and the group stays
retryable. A later successful retry adds the tracked view and keeps the
full-field one.

YouTube is simulated throughout: the uploader returns made-up ids and its
availability answers are scripted. Nothing here calls Google or TTT.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel

import video_grouper.task_processors.tasks.upload.youtube_upload_task as yt_mod
from video_grouper.integrations.recordings.fake import FakeRecordingSink
from video_grouper.models import DirectoryState, RecordingFile
from video_grouper.pipeline import register_step
from video_grouper.pipeline.base import PipelineStep, StepSpec
from video_grouper.pipeline.reprocess import invalidate_pipeline_from
from video_grouper.task_processors.pipeline_processor import PipelineProcessor
from video_grouper.task_processors.tasks.pipeline import PipelineTask
from video_grouper.task_processors.tasks.upload.youtube_upload_task import (
    YoutubeUploadTask,
    full_field_problem,
    tracked_view_pending,
)
from video_grouper.task_processors.upload_processor import UploadProcessor
from video_grouper.task_processors.upload_recovery_processor import (
    UploadRecoveryProcessor,
)
from video_grouper.utils.youtube_upload import VideoAvailability


@pytest.fixture(autouse=True)
def mock_file_system():
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    yield None


# ---------------------------------------------------------------------------
# A render step whose failure the test controls
# ---------------------------------------------------------------------------

RENDER = {"fail": True}


class _Cfg(BaseModel):
    pass


class _FlakyRender(PipelineStep):
    """Writes a partial output, then fails, while RENDER["fail"] is set."""

    name = "t_flaky_render"
    config_model = _Cfg
    produces = ("output_path",)
    runtime = "service"

    async def run(self, manifest, ctx):
        out = Path(manifest.get("output_path"))
        if RENDER["fail"]:
            out.write_bytes(b"partial")
            raise RuntimeError("render: simulated failure (too few field keypoints)")
        out.write_bytes(b"tracked")
        return True


register_step(_FlakyRender.name, _FlakyRender, _Cfg)


def _group(tmp_path: Path) -> tuple[Path, Path, Path]:
    storage = tmp_path
    group = storage / "2026.07.11-10.56.44"
    videos = group / "2026.07.11 - Team vs Opp (Venue)"
    videos.mkdir(parents=True)
    raw = videos / "g-raw.mp4"
    raw.write_bytes(b"x" * 16)
    (group / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Team\nopponent_team_name = Opp\n"
        "location = Venue\nstart_time_offset = 00:00\ntotal_duration = \n",
        encoding="utf-8",
    )
    (storage / "client_secret.json").write_text("{}", encoding="utf-8")
    return storage, group, raw


async def _trimmed_group(tmp_path: Path) -> tuple[Path, Path, Path]:
    storage, group, raw = _group(tmp_path)
    state = DirectoryState(str(group), str(storage))
    start = datetime(2026, 7, 11, 10, 56, 44)
    file = RecordingFile(start, datetime(2026, 7, 11, 11, 56, 44), "camera.mp4")
    await state.add_file(file.file_path, file)
    await state.update_group_status("trimmed")
    return storage, group, raw


class _YouTube:
    """Simulated YouTube: records uploads, answers availability from a script."""

    def __init__(self):
        self.uploads: list[tuple[str, str]] = []
        self.answers: dict[str, VideoAvailability] = {}

    def upload_video(self, path, title, description, privacy_status=None, **_):
        vid = "yt-" + os.path.basename(path).removesuffix(".mp4")
        self.uploads.append((os.path.basename(path), privacy_status))
        return vid

    def check_availability(self, vid):
        return self.answers.get(vid, VideoAvailability("ready"))

    def get_or_create_playlist(self, *a, **k):
        return "PL"


def _config(enabled: bool = True):
    config = MagicMock()
    config.youtube.enabled = enabled
    config.youtube.use_mock = False
    config.youtube.privacy_status = "unlisted"
    config.ttt.enabled = False
    config.pipeline.gpu_concurrency = 1
    config.pipeline.ram_heavy_concurrency = 1
    config.pipeline.ordered_steps.return_value = [
        StepSpec(step_id="render", type=_FlakyRender.name, config={})
    ]
    config.team_for.return_value = None
    return config


def _youtube_patches(storage: Path, youtube: _YouTube):
    return (
        patch(
            "video_grouper.utils.youtube_upload.get_youtube_paths",
            return_value=(str(storage / "client_secret.json"), str(storage / "t")),
        ),
        patch(
            "video_grouper.utils.youtube_upload.ensure_valid_token",
            return_value=(True, "ok"),
        ),
        patch(
            "video_grouper.utils.youtube_upload.YouTubeUploader", return_value=youtube
        ),
        patch.object(
            YoutubeUploadTask, "_get_playlist_names", return_value=("PL", "PL - FF")
        ),
    )


class _Harness:
    def __init__(self, storage: Path, group: Path, raw: Path):
        self.storage, self.group, self.raw = storage, group, raw
        self.sink = FakeRecordingSink()
        self.youtube = _YouTube()
        self.archive = MagicMock()
        self.archive.add_work = AsyncMock()
        self.config = _config()
        self.upload = UploadProcessor(
            str(storage), self.config, archive_processor=self.archive
        )
        self.upload.recordings = self.sink
        self.queued: list[YoutubeUploadTask] = []
        self.upload.add_work = AsyncMock(side_effect=self._queue)  # type: ignore[method-assign]
        self.pipeline = PipelineProcessor(
            storage_path=str(storage),
            config=self.config,
            upload_processor=self.upload,
            runtime="service",
            integrations=SimpleNamespace(entitlements=None, recordings=self.sink),
        )

    async def _queue(self, task, *a, **k):
        self.queued.append(task)
        return True

    def task(self) -> PipelineTask:
        return PipelineTask(
            group_dir=self.group,
            input_path=str(self.raw),
            output_path=str(self.raw).removesuffix("-raw.mp4") + ".mp4",
            storage_path=str(self.storage),
        )

    async def drain_uploads(self) -> None:
        patches = _youtube_patches(self.storage, self.youtube)
        with patches[0], patches[1], patches[2], patches[3]:
            while self.queued:
                await self.upload.process_item(self.queued.pop(0))

    def state(self) -> DirectoryState:
        return DirectoryState(str(self.group), str(self.storage))


@pytest.mark.asyncio
async def test_render_failure_publishes_full_field_and_a_retry_adds_tracked(tmp_path):
    storage, group, raw = await _trimmed_group(tmp_path)
    h = _Harness(storage, group, raw)
    RENDER["fail"] = True

    # 1. Processing fails at render, leaving a partial render behind.
    await h.pipeline.process_item(h.task())
    state = json.loads((group / "state.json").read_text())
    assert state["status"] == "pipeline_failed"
    assert "simulated failure" in state["pipeline_error"]
    assert raw.with_name("g.mp4").read_bytes() == b"partial"
    assert ("render", "failed") in h.sink.step_statuses()
    assert len(h.queued) == 1, "the failed run queues the full-field upload"

    # 2. The ordinary upload path sends only the full-field video.
    await h.drain_uploads()
    assert h.youtube.uploads == [("g-raw.mp4", "unlisted")]
    assert h.sink.published_videos[-1][1] is None  # no tracked view
    assert h.sink.full_field_videos[-1] == "https://youtu.be/yt-g-raw"
    after = h.state()
    assert after.status == "pipeline_failed", "the failure stays visible"
    assert after.get_uploaded_videos() == {"raw": "yt-g-raw"}
    h.archive.add_work.assert_not_awaited()  # the source is kept for a retry
    # The failed step's error is still what the dashboard offers to retry.
    manifest = json.loads((group / "pipeline_state.json").read_text())
    assert any(s.get("status") == "failed" for s in manifest["steps"])

    # 3. A retry from render succeeds and adds the tracked view.
    invalidate_pipeline_from(group, "render", None, requested_by="test")
    RENDER["fail"] = False
    await h.pipeline.process_item(h.task())
    assert h.state().status == "pipeline_complete"
    await h.drain_uploads()
    assert h.youtube.uploads[1:] == [("g.mp4", "unlisted")], (
        "only the tracked video uploads; the full-field one is reused"
    )
    assert h.sink.published_videos[-1][1] == "https://youtu.be/yt-g"
    assert h.sink.full_field_videos[-1] == "https://youtu.be/yt-g-raw"
    assert h.state().status == "complete"
    h.archive.add_work.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_blocked_full_field_video_keeps_the_failed_status(tmp_path):
    storage, group, raw = await _trimmed_group(tmp_path)
    h = _Harness(storage, group, raw)
    RENDER["fail"] = True
    await h.pipeline.process_item(h.task())
    h.youtube.answers["yt-g-raw"] = VideoAvailability("blocked", "Content ID claim")

    await h.drain_uploads()
    state = h.state()
    assert state.status == "pipeline_failed"
    assert "Content ID claim" in (state.error_message or "")
    assert h.sink.published_videos == []  # never a link that does not play
    assert ("upload", "failed") in h.sink.step_statuses()

    # The claim is released: the next check publishes the full-field video.
    h.youtube.answers.pop("yt-g-raw")
    state.set_youtube_availability(
        {**state.get_youtube_availability(), "next_check": 0}
    )
    h.queued.append(YoutubeUploadTask(group_dir=group.name))
    await h.drain_uploads()
    assert len(h.youtube.uploads) == 1, "re-checked, not uploaded again"
    assert h.sink.full_field_videos[-1] == "https://youtu.be/yt-g-raw"
    assert h.state().status == "pipeline_failed"


@pytest.mark.asyncio
async def test_a_processing_full_field_video_is_reported_as_running(tmp_path):
    storage, group, raw = await _trimmed_group(tmp_path)
    h = _Harness(storage, group, raw)
    RENDER["fail"] = True
    await h.pipeline.process_item(h.task())
    h.youtube.answers["yt-g-raw"] = VideoAvailability("processing", "processing")

    await h.drain_uploads()
    assert h.state().status == "pipeline_failed"
    assert h.sink.published_videos == []
    assert h.sink.step_statuses()[-1] == ("upload", "running")


@pytest.mark.asyncio
async def test_a_missing_full_field_video_reports_what_to_do(tmp_path):
    storage, group, raw = await _trimmed_group(tmp_path)
    h = _Harness(storage, group, raw)
    RENDER["fail"] = True
    await h.pipeline.process_item(h.task())
    raw.unlink()

    await h.drain_uploads()
    assert h.youtube.uploads == []
    failed = [
        r for _, r in h.sink.steps if r.status == "failed" and r.step_id == "upload"
    ]
    assert failed and "No full-field video" in failed[-1].error
    assert "Restart the recording from Trim" in failed[-1].error
    state = h.state()
    assert state.status == "pipeline_failed"
    assert "No full-field video" in (state.error_message or "")


@pytest.mark.asyncio
async def test_youtube_off_queues_nothing_after_a_failure(tmp_path):
    storage, group, raw = await _trimmed_group(tmp_path)
    h = _Harness(storage, group, raw)
    h.config.youtube.enabled = False
    RENDER["fail"] = True
    await h.pipeline.process_item(h.task())
    assert h.queued == []


@pytest.mark.asyncio
async def test_a_retry_finishing_during_the_full_field_upload_uploads_tracked(
    tmp_path,
):
    """The retry's own upload request is dropped while this task holds the
    group's queue slot; the processor uploads the tracked video right after."""
    storage, group, raw = await _trimmed_group(tmp_path)
    h = _Harness(storage, group, raw)
    RENDER["fail"] = True
    await h.pipeline.process_item(h.task())

    upload = h.youtube.upload_video

    def upload_then_finish_retry(path, *a, **k):
        vid = upload(path, *a, **k)
        if path.endswith("-raw.mp4"):
            # The retry's run: the render is redone and the run completes.
            raw.with_name("g.mp4").write_bytes(b"tracked")
            _manifest(group, "complete")
            (group / "state.json").write_text(
                json.dumps(
                    {
                        **json.loads((group / "state.json").read_text()),
                        "status": "pipeline_complete",
                    }
                )
            )
        return vid

    h.youtube.upload_video = upload_then_finish_retry  # type: ignore[method-assign]
    await h.drain_uploads()
    assert [name for name, _ in h.youtube.uploads] == ["g-raw.mp4", "g.mp4"]
    assert h.state().status == "complete"
    assert h.sink.published_videos[-1][1] == "https://youtu.be/yt-g"
    assert h.sink.full_field_videos[-1] == "https://youtu.be/yt-g-raw"


# ---------------------------------------------------------------------------
# The full-field video uploads first
# ---------------------------------------------------------------------------


def _video_processor(h: _Harness):
    from video_grouper.task_processors.video_processor import VideoProcessor

    h.config.post_trim_processing_active.return_value = True
    return VideoProcessor(str(h.storage), h.config, upload_processor=h.upload)


@pytest.mark.asyncio
async def test_full_field_uploads_after_the_trim_and_tracked_joins_the_game(tmp_path):
    storage, group, raw = await _trimmed_group(tmp_path)
    h = _Harness(storage, group, raw)
    RENDER["fail"] = False

    await _video_processor(h)._on_trim_complete(str(group))
    assert h.state().status == "trimmed", "processing still picks it up"
    await h.drain_uploads()
    assert h.youtube.uploads == [("g-raw.mp4", "unlisted")]
    assert h.sink.published_videos[-1][1] is None
    assert h.sink.full_field_videos[-1] == "https://youtu.be/yt-g-raw"
    assert h.state().status == "trimmed", "the upload never completes the game"
    assert h.sink.step_statuses()[-1] == ("upload", "pending")
    assert ("upload", "complete") not in h.sink.step_statuses()
    h.archive.add_work.assert_not_awaited()

    # Processing is not skipped, and its upload adds only the tracked video.
    await h.pipeline.process_item(h.task())
    assert h.state().status == "pipeline_complete"
    await h.drain_uploads()
    assert [name for name, _ in h.youtube.uploads] == ["g-raw.mp4", "g.mp4"]
    assert {g for g, *_ in h.sink.published_videos} == {str(group)}
    assert h.sink.published_videos[-1][1] == "https://youtu.be/yt-g"
    assert h.sink.full_field_videos[-1] == "https://youtu.be/yt-g-raw"
    assert h.state().status == "complete"
    assert h.sink.step_statuses()[-1] == ("upload", "complete")
    h.archive.add_work.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_restart_during_processing_keeps_both_uploads(tmp_path):
    """The service stops after the full-field upload, mid-render. A new process
    still tracks the game and never sends the full-field video again."""
    storage, group, raw = await _trimmed_group(tmp_path)
    before = _Harness(storage, group, raw)
    await _video_processor(before)._on_trim_complete(str(group))
    await before.drain_uploads()
    raw.with_name("g.mp4").write_bytes(b"partial")
    _manifest(group, "running")

    after = _Harness(storage, group, raw)
    recovery = UploadRecoveryProcessor(str(storage), after.config, after.upload)
    after.config.post_trim_processing_active.return_value = True
    await recovery.discover_work()
    assert after.queued == [], "the full-field video is already published"
    # An upload task restored from the queue file does not send it again either.
    after.queued.append(YoutubeUploadTask(group_dir=group.name))
    await after.drain_uploads()
    assert after.youtube.uploads == []
    assert after.state().status == "trimmed"

    RENDER["fail"] = False
    await after.pipeline.process_item(after.task())
    await after.drain_uploads()
    assert [name for name, _ in after.youtube.uploads] == ["g.mp4"]
    assert after.sink.full_field_videos[-1] == "https://youtu.be/yt-g-raw"
    assert after.state().status == "complete"


@pytest.mark.asyncio
async def test_recovery_queues_a_trimmed_group_missed_by_a_restart(tmp_path):
    group = tmp_path / "2026.07.11-10.56.44"
    group.mkdir()
    _write_status(group, "trimmed")
    recovery, upload = _recovery(tmp_path)
    recovery.config.post_trim_processing_active.return_value = False
    await recovery.discover_work()
    upload.add_work.assert_not_awaited()  # the state auditor moves it on first

    recovery.config.post_trim_processing_active.return_value = True
    await recovery.discover_work()
    assert upload.add_work.await_count == 1

    # Uploaded; YouTube is asked again when its check is due, not 30 min later.
    availability = {"outcome": "waiting", "videos": {}, "next_check": 9e12}
    _write_status(
        group,
        "trimmed",
        uploaded_videos={"raw": "R"},
        youtube_availability=availability,
    )
    await recovery.discover_work()
    assert upload.add_work.await_count == 1
    _write_status(
        group,
        "trimmed",
        uploaded_videos={"raw": "R"},
        youtube_availability=availability | {"next_check": 0},
    )
    await recovery.discover_work()
    assert upload.add_work.await_count == 2

    # Trimmed again after both views were published: nothing to send.
    _write_status(group, "trimmed", uploaded_videos={"raw": "R", "processed": "T"})
    recovery.RETRY_AFTER_SEC = 0
    await recovery.discover_work()
    assert upload.add_work.await_count == 2


@pytest.mark.asyncio
async def test_trimming_a_published_game_again_keeps_its_tracked_view(tmp_path):
    storage, group, raw = await _trimmed_group(tmp_path)
    h = _Harness(storage, group, raw)
    state = json.loads((group / "state.json").read_text())
    _write_status(group, **{**state, "uploaded_videos": {"raw": "R", "processed": "T"}})
    await _video_processor(h)._on_trim_complete(str(group))
    assert h.queued == []


@pytest.mark.asyncio
async def test_a_failure_after_the_early_upload_publishes_nothing_twice(tmp_path):
    storage, group, raw = await _trimmed_group(tmp_path)
    h = _Harness(storage, group, raw)
    await _video_processor(h)._on_trim_complete(str(group))
    await h.drain_uploads()
    RENDER["fail"] = True
    await h.pipeline.process_item(h.task())
    assert h.state().status == "pipeline_failed"
    assert h.queued == []


@pytest.mark.asyncio
async def test_a_requested_render_follows_the_early_full_field_upload(tmp_path):
    """A stabilized render requested before processing ran: the full-field video
    still goes first, and the requested render's own publication adds the
    tracked view to the same game."""
    from video_grouper.pipeline.stabilization_publication import (
        read_publication,
        render_identity_and_stat,
    )

    storage, group, raw = await _trimmed_group(tmp_path)
    (group / "reprocess_request.json").write_text(
        json.dumps({"request_id": "req-1", "config_preset": "homegrown"})
    )
    h = _Harness(storage, group, raw)
    await _video_processor(h)._on_trim_complete(str(group))
    await h.drain_uploads()
    assert h.youtube.uploads == [("g-raw.mp4", "unlisted")]
    assert read_publication(group) is None

    output = raw.with_name("g.mp4")
    output.write_bytes(b"tracked")
    assert render_identity_and_stat(output)
    await h.pipeline._handle_successful_completion(h.task(), "req-1")
    await h.drain_uploads()
    assert [name for name, _ in h.youtube.uploads] == ["g-raw.mp4", "g.mp4"]
    assert read_publication(group)["status"] == "published"
    assert h.sink.published_videos[-1][1] == "https://youtu.be/yt-g"
    assert h.sink.full_field_videos[-1] == "https://youtu.be/yt-g-raw"
    assert h.state().status == "complete"


class _NumberedYouTube(_YouTube):
    """Gives each upload its own id and keeps what was sent."""

    def __init__(self):
        super().__init__()
        self.sent: dict[str, bytes] = {}

    def upload_video(self, path, title, description, privacy_status=None, **k):
        super().upload_video(path, title, description, privacy_status, **k)
        kind = "raw" if path.endswith("-raw.mp4") else "tracked"
        vid = f"{kind}-{len(self.uploads)}"
        self.sent[vid] = Path(path).read_bytes()
        return vid


async def _settle() -> None:
    """Let the tasks a processor started in the background finish."""
    others = asyncio.all_tasks() - {asyncio.current_task()}
    await asyncio.gather(*others)


async def _combined_game(tmp_path: Path) -> tuple[_Harness, Path]:
    """A game with a real combined.mp4, before its trim."""
    from tests.test_corrupt_recovery import _write_decodable_clip

    storage, group, raw = await _trimmed_group(tmp_path)
    raw.unlink()
    raw.parent.rmdir()
    _write_decodable_clip(group / "combined.mp4", video_seconds=6.0)
    await DirectoryState(str(group), str(storage)).update_group_status("combined")
    h = _Harness(storage, group, raw)
    h.youtube = _NumberedYouTube()
    return h, group


async def _trim(h: _Harness, start: str) -> Path:
    from video_grouper.task_processors.tasks.video import TrimTask

    task = TrimTask(group_dir=str(h.group), start_time=start)
    task.storage_path = str(h.storage)
    await _video_processor(h).process_item(task)
    await _settle()
    return Path(task.get_output_path())


@pytest.mark.asyncio
async def test_a_new_cut_replaces_the_full_field_video_sent_before(tmp_path, caplog):
    """Restart from Trim before tracking finished: the tracked video will come
    from the new cut, so the full-field one beside it must too."""
    from video_grouper.pipeline.reprocess import apply_restart

    h, group = await _combined_game(tmp_path)
    await _trim(h, "00:00:00")
    await h.drain_uploads()
    assert h.state().get_uploaded_videos() == {"raw": "raw-1"}

    apply_restart(group, "trim", None, storage_path=h.storage, requested_by="test")
    raw = await _trim(h, "00:00:03")
    await h.drain_uploads()
    assert h.state().get_uploaded_videos() == {"raw": "raw-2"}
    assert h.youtube.sent["raw-2"] == raw.read_bytes() != h.youtube.sent["raw-1"]
    assert "raw-1" in caplog.text, "the replaced YouTube id is logged"
    assert h.sink.full_field_videos[-1] == "https://youtu.be/raw-2"


@pytest.mark.asyncio
async def test_the_same_cut_again_is_not_uploaded_again(tmp_path):
    from video_grouper.pipeline.reprocess import apply_restart

    h, group = await _combined_game(tmp_path)
    await _trim(h, "00:00:00")
    await h.drain_uploads()
    apply_restart(group, "trim", None, storage_path=h.storage, requested_by="test")
    await _trim(h, "00:00:00")
    await h.drain_uploads()
    assert len(h.youtube.uploads) == 1
    assert h.state().get_uploaded_videos() == {"raw": "raw-1"}


@pytest.mark.asyncio
async def test_a_new_cut_keeps_the_pair_already_published(tmp_path):
    h, group = await _combined_game(tmp_path)
    await _trim(h, "00:00:00")
    state = json.loads((group / "state.json").read_text())
    videos = {"raw": "R", "processed": "T"}
    _write_status(group, **{**state, "status": "combined", "uploaded_videos": videos})
    h.queued.clear()
    await _trim(h, "00:00:03")
    assert h.state().get_uploaded_videos() == videos
    assert h.queued == []


@pytest.mark.asyncio
async def test_trimming_waits_while_the_game_is_uploading(tmp_path):
    """Windows cannot replace a file that is being read. The trim is left for
    the state auditor to queue again, so other games are not held up."""
    from video_grouper.pipeline.reprocess import apply_restart

    h, group = await _combined_game(tmp_path)
    raw = await _trim(h, "00:00:00")
    before = raw.read_bytes()
    uploading, go_on = threading.Event(), threading.Event()
    send = h.youtube.upload_video

    def slow_upload(path, *a, **k):
        with open(path, "rb"):
            uploading.set()
            assert go_on.wait(30)
        return send(path, *a, **k)

    h.youtube.upload_video = slow_upload  # type: ignore[method-assign]
    upload = asyncio.create_task(h.drain_uploads())
    try:
        assert await asyncio.to_thread(uploading.wait, 30)
        apply_restart(group, "trim", None, storage_path=h.storage, requested_by="t")
        from video_grouper.task_processors.tasks.video import TrimTask

        task = TrimTask(group_dir=str(group), start_time="00:00:03")
        task.storage_path = str(h.storage)
        await _video_processor(h).process_item(task)
        assert h.state().status == "combined", "not trim_failed"
        assert raw.read_bytes() == before
    finally:
        go_on.set()
        await upload
    assert h.state().status == "combined", "the old upload does not complete the game"

    await _trim(h, "00:00:03")
    assert h.state().status == "trimmed"
    await h.drain_uploads()
    assert h.state().get_uploaded_videos() == {"raw": "raw-2"}


@pytest.mark.asyncio
async def test_an_upload_queued_before_a_restart_from_trim_waits_for_the_new_cut(
    tmp_path,
):
    """The old cut, and a tracked video a cancelled run left half written, are
    not sent while the game waits to be trimmed again."""
    h, group = await _combined_game(tmp_path)
    raw = await _trim(h, "00:00:00")
    raw.with_name(raw.name.replace("-raw.mp4", ".mp4")).write_bytes(b"partial")
    await h.state().update_group_status("combined")
    await h.drain_uploads()
    assert h.youtube.uploads == []
    assert h.state().status == "combined"


async def _corrupt_game(tmp_path: Path) -> _Harness:
    """A real trimmed game whose second camera file has a damaged stretch."""
    from tests.test_corrupt_recovery import _build_corrupt_pipeline_input

    storage, group, raw = await _trimmed_group(tmp_path)
    raw.unlink()
    raw.parent.rmdir()
    raw = Path(await _build_corrupt_pipeline_input(group))
    h = _Harness(storage, group, raw)
    h.youtube = _NumberedYouTube()
    h.config.processing.trim_end_enabled = False
    h.queued.append(YoutubeUploadTask(group_dir=group.name))
    return h


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["ready", "blocked"])
async def test_a_rebuilt_video_replaces_the_damaged_one_sent_before(
    tmp_path, caplog, answer
):
    h = await _corrupt_game(tmp_path)
    h.youtube.answers["raw-1"] = VideoAvailability(answer, "rejected")
    await h.drain_uploads()
    assert h.state().get_uploaded_videos() == {"raw": "raw-1"}

    assert await h.pipeline._attempt_corruption_recovery(h.task()) is True
    assert len(h.queued) == 1, "uploaded again without waiting for tracking"
    await h.drain_uploads()
    assert h.state().get_uploaded_videos() == {"raw": "raw-2"}
    assert h.youtube.sent["raw-2"] == h.raw.read_bytes() != h.youtube.sent["raw-1"]
    assert "raw-1" in caplog.text, "the replaced YouTube id is logged"
    assert h.sink.full_field_videos[-1] == "https://youtu.be/raw-2"

    # Tracking finishes on the rebuilt video; the first answer has no say.
    RENDER["fail"] = False
    await h.pipeline.process_item(h.task())
    await h.drain_uploads()
    assert h.state().status == "complete"
    assert len(h.youtube.uploads) == 3


@pytest.mark.asyncio
async def test_a_rebuild_that_cannot_replace_the_file_keeps_its_upload(
    tmp_path, monkeypatch
):
    from video_grouper.utils import ffmpeg_utils

    h = await _corrupt_game(tmp_path)
    await h.drain_uploads()
    before = h.state()._load_state()
    replace = os.replace

    def held_open(src, dst):
        if str(dst) == str(h.raw):
            raise PermissionError("in use")
        replace(src, dst)

    monkeypatch.setattr(ffmpeg_utils.os, "replace", held_open)
    assert await h.pipeline._attempt_corruption_recovery(h.task()) is False
    monkeypatch.undo()
    after = h.state()._load_state()
    for field in ("uploaded_videos", "full_field_published"):
        assert after[field] == before[field]


@pytest.mark.asyncio
async def test_a_rebuild_waits_only_for_its_own_game_and_only_to_replace_the_file(
    tmp_path, monkeypatch
):
    from video_grouper.task_processors.full_field_lock import full_field_lock
    from video_grouper.utils import ffmpeg_utils

    h = await _corrupt_game(tmp_path)
    other = str(h.storage / "2026.07.12-10.00.00")
    scan = ffmpeg_utils.detect_video_decode_corruption
    held_during_scan: list[bool] = []

    def scanning(paths):
        held_during_scan.append(lock.locked())
        return scan(paths)

    monkeypatch.setattr(ffmpeg_utils, "detect_video_decode_corruption", scanning)
    lock = full_field_lock(str(h.group), str(h.storage))
    assert full_field_lock(h.group.name, str(h.storage)) is lock
    async with full_field_lock(other, str(h.storage)):
        assert await h.pipeline._attempt_corruption_recovery(h.task()) is True
    assert held_during_scan == [False]

    # While its own game uploads, the rebuilt file waits.
    before = h.raw.read_bytes()
    state = h.state()._load_state()
    state.pop("corrupt_recovery_attempted")
    _write_status(h.group, **state)
    async with lock:
        rebuild = asyncio.create_task(h.pipeline._attempt_corruption_recovery(h.task()))
        while not (h.raw.with_name(h.raw.name + ".tmp")).exists():
            assert not rebuild.done()
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.3)
        assert not rebuild.done()
        assert h.raw.read_bytes() == before
    assert await rebuild is True


@pytest.mark.asyncio
async def test_a_game_uploading_does_not_hold_up_another_games_rebuild(tmp_path):
    h = await _corrupt_game(tmp_path)
    h.queued.clear()
    other = h.storage / "2026.07.12-10.00.00"
    other.mkdir()
    started, go_on = asyncio.Event(), asyncio.Event()

    async def upload(item):
        started.set()
        await go_on.wait()
        return False

    h.upload._upload_to_youtube = upload  # type: ignore[method-assign]
    running = asyncio.create_task(
        h.upload.process_item(YoutubeUploadTask(group_dir=other.name))
    )
    await started.wait()
    try:
        recovered = await asyncio.wait_for(
            h.pipeline._attempt_corruption_recovery(h.task()), 60
        )
        assert recovered is True
    finally:
        go_on.set()
        await running


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["pipeline_cancelled", "pipeline_queued_reprocess"])
async def test_recovery_finishes_an_early_upload_after_a_cancel(tmp_path, status):
    """YouTube was still processing the early upload when tracking stopped."""
    storage, group, raw = await _trimmed_group(tmp_path)
    h = _Harness(storage, group, raw)
    h.youtube.answers["yt-g-raw"] = VideoAvailability("processing", "processing")
    await _video_processor(h)._on_trim_complete(str(group))
    await h.drain_uploads()
    assert h.sink.full_field_videos == []

    state = h.state()
    await state.update_group_status(status)
    state.set_youtube_availability(
        {**state.get_youtube_availability(), "next_check": 0}
    )
    h.youtube.answers.clear()
    recovery = UploadRecoveryProcessor(str(storage), h.config, h.upload)
    await recovery.discover_work()
    await h.drain_uploads()
    assert h.sink.full_field_videos == ["https://youtu.be/yt-g-raw"]
    assert len(h.youtube.uploads) == 1
    assert h.state().status == status
    await recovery.discover_work()
    assert h.queued == [], "published: nothing left to do"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["pipeline_cancelled", "pipeline_queued_reprocess"])
@pytest.mark.parametrize(
    ("videos", "queued"),
    [({}, 0), ({"raw": "R", "processed": "T"}, 0), ({"raw": "R"}, 1)],
)
async def test_recovery_leaves_other_cancelled_games_alone(
    tmp_path, status, videos, queued
):
    group = tmp_path / "2026.07.11-10.56.44"
    group.mkdir()
    _write_status(group, status, uploaded_videos=videos)
    recovery, upload = _recovery(tmp_path)
    await recovery.discover_work()
    assert upload.add_work.await_count == queued


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["pipeline_failed", "pipeline_cancelled"])
async def test_the_upload_step_completes_once_tracking_will_not_follow(tmp_path, end):
    storage, group, raw = await _trimmed_group(tmp_path)
    h = _Harness(storage, group, raw)
    recovery = UploadRecoveryProcessor(str(storage), h.config, h.upload)
    await _video_processor(h)._on_trim_complete(str(group))
    await h.drain_uploads()
    await recovery.discover_work()
    assert h.sink.step_statuses()[-1] == ("upload", "pending")

    await h.state().update_group_status(end)
    h.sink.progress_delivered = False
    await recovery.discover_work()
    h.sink.progress_delivered = True
    recovery.RETRY_AFTER_SEC = 0
    await recovery.discover_work()  # not delivered: sent again
    await recovery.discover_work()
    done = [r for _, r in h.sink.steps if r.status == "complete"]
    assert [r.step_id for r in done] == ["upload", "upload"]
    assert done[-1].artifacts["youtube_url"] == "https://youtu.be/yt-g-raw"
    assert len(h.youtube.uploads) == 1
    assert len(h.sink.full_field_videos) == 1

    # A retry still adds the tracked video, and reports it.
    RENDER["fail"] = False
    await h.state().update_group_status("pipeline_queued_reprocess")
    await h.pipeline.process_item(h.task())
    await h.drain_uploads()
    assert h.state().status == "complete"
    assert h.sink.steps[-1][1].artifacts["youtube_url"] == "https://youtu.be/yt-g"

    # Processed again later and failed: the tracked video is still the result.
    await h.state().update_group_status(end)
    reports = len(h.sink.steps)
    await recovery.discover_work()
    assert len(h.sink.steps) == reports


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "pending"),
    [
        ("trimmed", True),
        ("pipeline_failed", True),
        ("pipeline_cancelled", True),
        ("pipeline_queued_reprocess", True),
        ("pipeline_complete", False),
        ("ball_tracking_complete", False),
        ("complete", False),
        ("upload_blocked", False),
    ],
)
def test_tracked_view_pending_by_status(tmp_path, status, pending):
    assert tracked_view_pending(status, str(tmp_path)) is pending


def test_full_field_problem_names_the_missing_and_empty_file(tmp_path):
    missing = tmp_path / "g-raw.mp4"
    assert "g-raw.mp4) is missing" in full_field_problem(str(missing))
    assert "No full-field video" in full_field_problem(None, "here")
    missing.write_bytes(b"")
    assert "is empty" in full_field_problem(str(missing))


def test_full_field_problem_reports_an_unreadable_file(tmp_path, monkeypatch):
    monkeypatch.undo()  # use the real probe
    bad = tmp_path / "g-raw.mp4"
    bad.write_bytes(b"not a video at all" * 10)
    problem = full_field_problem(str(bad))
    assert problem and "could not be read" in problem


def test_full_field_problem_accepts_a_real_video(tmp_path, monkeypatch):
    monkeypatch.undo()
    import av
    import numpy as np

    path = tmp_path / "g-raw.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for _ in range(10):
            frame = av.VideoFrame.from_ndarray(
                np.zeros((48, 64, 3), dtype=np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    assert full_field_problem(str(path)) is None


# ---------------------------------------------------------------------------
# Recovery (the tray runtime has no upload processor of its own)
# ---------------------------------------------------------------------------


def _recovery(storage: Path, enabled: bool = True):
    upload = MagicMock()
    upload.add_work = AsyncMock()
    upload.get_item_key = lambda t: f"youtube:{t.get_item_path()}"
    upload._queued_items = set()
    upload.recordings.retry_publications = AsyncMock()
    config = MagicMock()
    config.youtube.enabled = enabled
    return UploadRecoveryProcessor(str(storage), config, upload), upload


def _write_status(group: Path, status: str, **extra) -> None:
    (group / "state.json").write_text(json.dumps({"status": status, **extra}))


@pytest.mark.asyncio
async def test_recovery_queues_a_failed_group_until_its_full_field_video_plays(
    tmp_path,
):
    group = tmp_path / "g"
    group.mkdir()
    _write_status(group, "pipeline_failed")
    recovery, upload = _recovery(tmp_path)

    await recovery.discover_work()
    assert upload.add_work.await_count == 1
    await recovery.discover_work()
    assert upload.add_work.await_count == 1, "not again within RETRY_AFTER_SEC"

    recovery.RETRY_AFTER_SEC = 0
    await recovery.discover_work()
    assert upload.add_work.await_count == 2, "an unfinished upload is retried"

    _write_status(
        group,
        "pipeline_failed",
        uploaded_videos={"raw": "R"},
        youtube_playable_ids=["R"],
    )
    recovery.RETRY_AFTER_SEC = 0
    await recovery.discover_work()
    assert upload.add_work.await_count == 3, (
        "playable but not yet published (a stop in between): queued again"
    )

    _write_status(
        group,
        "pipeline_failed",
        uploaded_videos={"raw": "R"},
        youtube_playable_ids=["R"],
        full_field_published="R",
    )
    await recovery.discover_work()
    assert upload.add_work.await_count == 3, "a published full-field video is done"

    # A retry completed the group: queued again, for the tracked video.
    _write_status(
        group,
        "pipeline_complete",
        uploaded_videos={"raw": "R"},
        youtube_playable_ids=["R"],
    )
    await recovery.discover_work()
    assert upload.add_work.await_count == 4


@pytest.mark.asyncio
async def test_recovery_leaves_failed_groups_alone_with_youtube_off(tmp_path):
    group = tmp_path / "g"
    group.mkdir()
    _write_status(group, "pipeline_failed")
    recovery, upload = _recovery(tmp_path, enabled=False)
    await recovery.discover_work()
    upload.add_work.assert_not_awaited()


@pytest.mark.asyncio
async def test_recovery_does_not_count_a_group_already_in_the_queue(tmp_path):
    group = tmp_path / "g"
    group.mkdir()
    _write_status(group, "pipeline_complete")
    recovery, upload = _recovery(tmp_path)
    upload._queued_items = {"youtube:g"}
    await recovery.discover_work()
    upload.add_work.assert_not_awaited()
    upload._queued_items = set()
    await recovery.discover_work()
    upload.add_work.assert_awaited_once()


# ---------------------------------------------------------------------------
# Races and restarts
# ---------------------------------------------------------------------------


def _manifest(group: Path, *statuses: str) -> None:
    (group / "pipeline_state.json").write_text(
        json.dumps(
            {
                "steps": [
                    {"step_id": f"s{i}", "status": s} for i, s in enumerate(statuses)
                ]
            }
        )
    )


def test_a_failed_step_holds_the_tracked_view_whatever_the_status(tmp_path):
    _manifest(tmp_path, "complete", "failed")
    assert tracked_view_pending("pipeline_complete", str(tmp_path)) is True
    _manifest(tmp_path, "complete", "complete")
    assert tracked_view_pending("pipeline_complete", str(tmp_path)) is False


def test_restart_from_upload_keeps_a_failed_run_failed(tmp_path):
    from video_grouper.pipeline.reprocess import apply_restart

    _write_status(tmp_path, "pipeline_failed")
    _manifest(tmp_path, "complete", "failed")
    apply_restart(tmp_path, "upload", None, storage_path=tmp_path, requested_by="test")
    assert json.loads((tmp_path / "state.json").read_text())["status"] == (
        "pipeline_failed"
    )
    _manifest(tmp_path, "complete", "complete")
    _write_status(tmp_path, "complete")
    apply_restart(tmp_path, "upload", None, storage_path=tmp_path, requested_by="test")
    assert json.loads((tmp_path / "state.json").read_text())["status"] == (
        "pipeline_complete"
    )


@pytest.mark.asyncio
async def test_a_retry_started_during_the_upload_is_not_completed(tmp_path):
    storage, group, raw = await _trimmed_group(tmp_path)
    raw.with_name("g.mp4").write_bytes(b"tracked")
    await DirectoryState(str(group), str(storage)).update_group_status(
        "pipeline_complete"
    )
    h = _Harness(storage, group, raw)
    upload = h.youtube.upload_video

    def upload_then_start_retry(path, *a, **k):
        vid = upload(path, *a, **k)
        if path.endswith("-raw.mp4"):
            invalidate_pipeline_from(group, "render", None, requested_by="test")
        return vid

    h.youtube.upload_video = upload_then_start_retry  # type: ignore[method-assign]
    h.queued.append(YoutubeUploadTask(group_dir=group.name))
    await h.drain_uploads()
    assert h.state().status == "pipeline_queued_reprocess"
    h.archive.add_work.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_retry_finishing_during_a_youtube_wait_keeps_its_status(tmp_path):
    """The full-field video's YouTube answer is recorded beside the status;
    it never writes back the status the upload read when it started."""
    storage, group, raw = await _trimmed_group(tmp_path)
    h = _Harness(storage, group, raw)
    RENDER["fail"] = True
    await h.pipeline.process_item(h.task())

    def processing_and_retry_done(vid):
        raw.with_name("g.mp4").write_bytes(b"tracked")
        _edit = json.loads((group / "state.json").read_text())
        _edit["status"] = "pipeline_complete"
        (group / "state.json").write_text(json.dumps(_edit))
        return VideoAvailability("processing", "processing")

    h.youtube.check_availability = processing_and_retry_done  # type: ignore[method-assign]
    await h.drain_uploads()
    assert h.state().status == "pipeline_complete"


@pytest.mark.asyncio
async def test_a_blocked_full_field_video_does_not_delay_the_tracked_upload(
    tmp_path,
):
    storage, group, raw = await _trimmed_group(tmp_path)
    h = _Harness(storage, group, raw)
    RENDER["fail"] = True
    await h.pipeline.process_item(h.task())
    h.youtube.answers["yt-g-raw"] = VideoAvailability("blocked", "Content ID claim")
    await h.drain_uploads()
    assert yt_mod.youtube_recheck_not_due(str(group)) is True

    invalidate_pipeline_from(group, "render", None, requested_by="test")
    RENDER["fail"] = False
    await h.pipeline.process_item(h.task())
    assert yt_mod.youtube_recheck_not_due(str(group)) is False
    await h.drain_uploads()
    assert [name for name, _ in h.youtube.uploads] == ["g-raw.mp4", "g.mp4"]


def test_restart_from_upload_keeps_a_failed_run_without_a_manifest_failed(tmp_path):
    from video_grouper.pipeline.reprocess import apply_restart

    _write_status(tmp_path, "pipeline_failed")
    apply_restart(tmp_path, "upload", None, storage_path=tmp_path, requested_by="t")
    assert json.loads((tmp_path / "state.json").read_text())["status"] == (
        "pipeline_failed"
    )


@pytest.mark.asyncio
async def test_a_retry_started_during_a_youtube_wait_is_not_overwritten(tmp_path):
    """A normal (two-view) upload whose YouTube answer comes back while a
    retry was just queued leaves the retry's status alone."""
    storage, group, raw = await _trimmed_group(tmp_path)
    raw.with_name("g.mp4").write_bytes(b"tracked")
    await DirectoryState(str(group), str(storage)).update_group_status(
        "pipeline_complete"
    )
    h = _Harness(storage, group, raw)

    def retry_then_processing(vid):
        invalidate_pipeline_from(group, "render", None, requested_by="test")
        return VideoAvailability("processing", "processing")

    h.youtube.check_availability = retry_then_processing  # type: ignore[method-assign]
    h.queued.append(YoutubeUploadTask(group_dir=group.name))
    await h.drain_uploads()
    state = h.state()
    assert state.status == "pipeline_queued_reprocess"
    assert "processing" in (state.error_message or "")


@pytest.mark.asyncio
async def test_the_youtube_message_clears_once_the_full_field_video_plays(tmp_path):
    storage, group, raw = await _trimmed_group(tmp_path)
    h = _Harness(storage, group, raw)
    RENDER["fail"] = True
    await h.pipeline.process_item(h.task())
    h.youtube.answers["yt-g-raw"] = VideoAvailability("processing", "processing")
    await h.drain_uploads()
    assert "processing" in (h.state().error_message or "")

    h.youtube.answers.pop("yt-g-raw")
    state = h.state()
    state.set_youtube_availability(
        {**state.get_youtube_availability(), "next_check": 0}
    )
    h.queued.append(YoutubeUploadTask(group_dir=group.name))
    await h.drain_uploads()
    after = h.state()
    assert after.error_message is None
    assert after.status == "pipeline_failed"
    assert after.get_full_field_published() == "yt-g-raw"


@pytest.mark.asyncio
async def test_a_retry_failing_during_the_playlist_lookup_skips_the_partial_render(
    tmp_path,
):
    storage, group, raw = await _trimmed_group(tmp_path)
    raw.with_name("g.mp4").write_bytes(b"tracked")
    await DirectoryState(str(group), str(storage)).update_group_status(
        "pipeline_complete"
    )
    h = _Harness(storage, group, raw)

    async def playlists_while_a_retry_fails(*a, **k):
        raw.with_name("g.mp4").write_bytes(b"partial")
        _manifest(group, "failed")
        _write_status(
            group,
            "pipeline_failed",
            **{
                k: v
                for k, v in json.loads((group / "state.json").read_text()).items()
                if k != "status"
            },
        )
        return ("PL", "PL - FF")

    h.queued.append(YoutubeUploadTask(group_dir=group.name))
    p = _youtube_patches(storage, h.youtube)
    with (
        p[0],
        p[1],
        p[2],
        patch.object(
            YoutubeUploadTask, "_get_playlist_names", new=playlists_while_a_retry_fails
        ),
    ):
        await h.upload.process_item(h.queued.pop(0))
    assert [name for name, _ in h.youtube.uploads] == ["g-raw.mp4"]
    assert h.state().status == "pipeline_failed"
