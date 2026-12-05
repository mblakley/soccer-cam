"""The full-field video when processing fails.

A failed processing step (a detection or render failure) must not hold back
the full-field video: it uploads through the ordinary upload path and is
published on its own, the failure stays visible, and the group stays
retryable. A later successful retry adds the tracked view and keeps the
full-field one.

YouTube is simulated throughout: the uploader returns made-up ids and its
availability answers are scripted. Nothing here calls Google or TTT.
"""

from __future__ import annotations

import json
import os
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
            output_path=str(self.raw.with_name("g.mp4")),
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
# Units
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "pending"),
    [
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
