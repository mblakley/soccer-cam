"""Restarting the upload of a requested stabilized render.

A requested stabilization renders a new video that replaces the recording's
published one only after the new upload plays on YouTube and TTT's recording
shows it. When YouTube blocks the new upload, the recording keeps its previous
video. A restart from the Upload step then uploads the same render again as a
new attempt, keyed by the restart request:

- the previous video stays the recording's video until the new one plays and
  is acknowledged; a blocked retry restores it again;
- the restart request settles from its own attempt only: never from the
  group's status, and never from a result of an earlier attempt;
- an attempt still under way is followed, not started again.

Everything runs on folders on disk with the real processors. YouTube and TTT
are simulated; nothing calls Google or TTT.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from video_grouper.integrations.recordings.fake import FakeRecordingSink
from video_grouper.integrations.recordings.sources.null import NullRecordingSink
from video_grouper.integrations.work import REPROCESS, WorkItem
from video_grouper.integrations.work.fake import FakeWorkSource
from video_grouper.models import DirectoryState, RecordingFile
from video_grouper.pipeline.reprocess import (
    apply_restart,
    nudge_to_reprocess,
    restart_receipt,
    write_restart_receipt,
)
from video_grouper.pipeline.stabilization_publication import (
    KEY,
    PAGE_RETRY_SECONDS,
    PUBLICATION_DEADLINE_SECONDS,
    bind_upload,
    prepare_publication,
    read_publication,
    record_outcome,
    record_upload,
    render_identity,
    reopen_for_recheck,
    restart_upload,
)
from video_grouper.task_processors.pipeline_processor import PipelineProcessor
from video_grouper.task_processors.reprocess_request_processor import (
    ReprocessRequestProcessor,
)
from video_grouper.task_processors.tasks.pipeline import PipelineTask
from video_grouper.task_processors.tasks.ttt.reprocess_request_task import (
    ReprocessRequestTask,
)
from video_grouper.task_processors.tasks.upload.youtube_upload_task import (
    YoutubeUploadTask,
)
from video_grouper.task_processors.ttt_poller import TTTPoller
from video_grouper.task_processors.upload_processor import UploadProcessor
from video_grouper.utils.youtube_upload import VideoAvailability, YouTubeQuotaError

_GROUP = "2026.12.08-10.00.00"
_REQUEST = "stabilize-1"
_PREVIOUS = "yt-previous-tracked"
_RAW = "yt-full-field"


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():  # noqa: PT004
    yield None


# ---------------------------------------------------------------------------
# A published recording, a requested stabilized render, simulated providers
# ---------------------------------------------------------------------------


class _YouTube:
    """Simulated YouTube: a new id per upload, scripted availability."""

    def __init__(self):
        self.uploads: list[str] = []
        self.blocked: set[str] = set()

    def upload_video(self, path, title, description, privacy_status=None, **_):
        self.uploads.append(os.path.basename(path))
        return f"yt-tracked-{len(self.uploads)}"

    def check_availability(self, vid):
        if vid in self.blocked:
            return VideoAvailability("blocked", "Rejected by the test provider")
        return VideoAvailability("ready")

    def get_or_create_playlist(self, *a, **k):
        return "PL"


async def _published_recording(storage: Path) -> tuple[Path, Path]:
    """A recording whose tracked and full-field videos are already published,
    with a requested stabilized render now on disk at the tracked path."""
    group = storage / _GROUP
    videos = group / "2026.12.08 - Team vs Opp (Venue)"
    videos.mkdir(parents=True)
    (videos / "g-raw.mp4").write_bytes(b"full-field")
    rendered = videos / "g.mp4"
    rendered.write_bytes(b"requested stabilized render")
    (group / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Team\nopponent_team_name = Opp\n"
        "location = Venue\nstart_time_offset = 00:00\ntotal_duration = \n",
        encoding="utf-8",
    )
    (storage / "client_secret.json").write_text("{}", encoding="utf-8")
    state = DirectoryState(str(group), str(storage))
    start = datetime(2026, 12, 8, 10, 0, 0)
    file = RecordingFile(start, datetime(2026, 12, 8, 11, 0, 0), "camera.mp4")
    await state.add_file(file.file_path, file)
    state.record_uploaded_video("raw", _RAW)
    state.record_uploaded_video("processed", _PREVIOUS)
    state.mark_youtube_playable([_RAW, _PREVIOUS])
    await state.update_group_status("complete")
    (group / "reprocess_request.json").write_text(
        json.dumps({"request_id": _REQUEST, "stabilization_strength": "heavy"}),
        encoding="utf-8",
    )
    return group, rendered


def _config():
    config = MagicMock()
    config.youtube.enabled = True
    config.youtube.use_mock = False
    config.youtube.privacy_status = "unlisted"
    config.ttt.enabled = True
    config.team_for.return_value = None
    return config


def _row(request_id: str, **over) -> dict:
    row = {
        "id": request_id,
        "kind": "restart",
        "status": "pending",
        "recording_id": "rec-1",
        "phases": {"from_step": "upload", "config_preset": None},
        "cancel_requested": False,
    }
    row.update(over)
    return row


class _Harness:
    """The real pipeline completion, upload, restart and poller code paths."""

    def __init__(self, storage: Path, group: Path, rendered: Path):
        self.storage, self.group, self.rendered = storage, group, rendered
        self.config = _config()
        self.youtube = _YouTube()
        self.sink = FakeRecordingSink()
        self.upload = UploadProcessor(str(storage), self.config)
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
        # What TTT's recording shows; the poller reads it from the request.
        self.ttt_video = _PREVIOUS
        # The poller's TTT client: re-sends the upload step until TTT shows it.
        self.ttt = MagicMock()
        self.ttt.ensure_signed_in.return_value = True

    async def _queue(self, task, *a, **k):
        self.queued.append(task)
        return True

    async def render_completes(self) -> None:
        await self.pipeline._handle_successful_completion(
            PipelineTask(self.group, str(self.rendered), str(self.rendered)),
            _REQUEST,
        )

    def requeue_upload(self) -> None:
        """What the state auditor and pipeline discovery do for a
        ``pipeline_complete`` group."""
        self.queued.append(YoutubeUploadTask(group_dir=_GROUP))

    async def drain_uploads(self) -> None:
        with (
            patch(
                "video_grouper.utils.youtube_upload.get_youtube_paths",
                return_value=(
                    str(self.storage / "client_secret.json"),
                    str(self.storage / "token.json"),
                ),
            ),
            patch(
                "video_grouper.utils.youtube_upload.ensure_valid_token",
                return_value=(True, "ok"),
            ),
            patch(
                "video_grouper.utils.youtube_upload.YouTubeUploader",
                return_value=self.youtube,
            ),
            patch.object(
                YoutubeUploadTask,
                "_get_playlist_names",
                return_value=("PL", "PL - FF"),
            ),
        ):
            while self.queued:
                await self.upload.process_item(self.queued.pop(0))

    def _details(self, request_id: str) -> dict:
        return {
            request_id: {
                "recording": {
                    "id": "rec-1",
                    "file_group": _GROUP,
                    "youtube_video_id": self.ttt_video,
                }
            }
        }

    async def restart(self, request_id: str) -> FakeWorkSource:
        """TTT hands this install a restart-from-Upload request."""
        work = FakeWorkSource(
            claims={request_id: _row(request_id, status="claimed")},
            details=self._details(request_id),
        )
        processor = ReprocessRequestProcessor(
            storage_path=str(self.storage),
            config=MagicMock(),
            work=work,
            resource_manager=None,
        )
        await processor.process_item(
            ReprocessRequestTask(ttt_id=request_id, payload=_row(request_id))
        )
        return work

    async def poll(self, item: WorkItem) -> FakeWorkSource:
        """One TTT listing with *item* in flight."""
        work = FakeWorkSource([item], details=self._details(item.id))
        poller = TTTPoller(
            storage_path=str(self.storage),
            config=self.config,
            ttt_client=self.ttt,
            work=work,
            reprocess_request_processor=MagicMock(add_work=AsyncMock()),
        )
        await poller.discover_work()
        return work

    def state(self) -> dict:
        return json.loads((self.group / "state.json").read_text(encoding="utf-8"))


def _restart_in_flight(request_id: str) -> WorkItem:
    return WorkItem(
        REPROCESS,
        request_id,
        _row(request_id, status="running", current_step="upload"),
        "running",
    )


def _stabilization_in_flight() -> WorkItem:
    row = {
        "id": _REQUEST,
        "kind": "reprocess",
        "status": "running",
        "recording_id": "rec-1",
        "stabilization_strength": "heavy",
    }
    return WorkItem(REPROCESS, _REQUEST, row, "running")


def _upload_steps(h: _Harness) -> list[tuple[str, dict | None]]:
    return [
        (report.status, report.artifacts)
        for _, report in h.sink.steps
        if report.step_id == "upload"
    ]


async def _blocked_candidate(tmp_path: Path) -> _Harness:
    """The requested render uploaded and YouTube blocked it; the request
    settled with ``upload_blocked`` and the previous video kept playing."""
    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    await h.render_completes()
    assert len(h.queued) == 1
    h.youtube.blocked.add("yt-tracked-1")
    await h.drain_uploads()
    assert h.youtube.uploads == ["g.mp4"]
    publication = read_publication(group)
    assert publication is not None
    assert publication["status"] == "blocked"
    assert publication["previous_video_id"] == _PREVIOUS
    state = h.state()
    assert state["status"] == "upload_blocked"
    assert state["uploaded_videos"]["processed"] == _PREVIOUS
    assert h.sink.published_videos == []  # the recording was never repointed
    # The upload step says the recording keeps its previous video.
    assert _upload_steps(h)[-1] == (
        "complete",
        {"youtube_url": f"https://youtu.be/{_PREVIOUS}", "youtube_video_id": _PREVIOUS},
    )
    (settled,) = (await h.poll(_stabilization_in_flight())).called("complete")
    assert settled.args == ({"outcome": "upload_blocked"},)
    return h


# ---------------------------------------------------------------------------
# End to end: blocked candidate -> restart from Upload -> settled retry
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_restart_uploads_the_blocked_render_again_and_settles_on_the_new_video(
    tmp_path,
):
    h = await _blocked_candidate(tmp_path)
    before = read_publication(h.group)
    assert before is not None

    # Restart from Upload: applied once, reported running at the upload.
    work = await h.restart("restart-1")
    (progress,) = work.called("progress")
    assert progress.args[0] == "upload"
    receipt = restart_receipt(h.group, "restart-1")
    assert receipt is not None
    assert receipt["publication_attempt"] == "restart-1"
    publication = read_publication(h.group)
    assert publication is not None
    assert publication["attempt"] == "restart-1"
    assert publication["status"] == "rendered"
    assert publication["previous_video_id"] == _PREVIOUS
    assert h.state()["status"] == "pipeline_complete"
    assert h.sink.published_videos == []  # TTT still shows the previous video

    # A late result for the blocked attempt is ignored.
    assert not record_outcome(
        h.group, before, status="blocked", error="late answer from attempt 1"
    )
    assert read_publication(h.group) == publication

    # The state auditor re-queues the upload; the same render goes up again.
    h.requeue_upload()
    await h.drain_uploads()
    assert h.youtube.uploads == ["g.mp4", "g.mp4"]
    publication = read_publication(h.group)
    assert publication is not None
    assert (publication["status"], publication["video_id"]) == (
        "published",
        "yt-tracked-2",
    )
    # Complete locally on its own: no TTT acknowledgment needed for that.
    assert h.state()["status"] == "complete"
    assert h.state()["uploaded_videos"]["processed"] == "yt-tracked-2"
    assert h.sink.published_videos[-1][1] == "https://youtu.be/yt-tracked-2"

    # Until TTT's recording shows the new video, the restart keeps running and
    # the upload step's report goes to TTT again.
    assert (await h.poll(_restart_in_flight("restart-1"))).called("complete") == []
    call = h.ttt.update_recording_step.call_args
    assert call.args == ("rec-1",)
    assert call.kwargs["status"] == "complete"
    assert call.kwargs["artifacts"]["youtube_video_id"] == "yt-tracked-2"

    h.ttt_video = "yt-tracked-2"
    work = await h.poll(_restart_in_flight("restart-1"))
    (call,) = work.called("complete")
    assert call.args == ({"outcome": "uploaded"},)
    assert restart_receipt(h.group, "restart-1")["reported"] == "completed"


@pytest.mark.asyncio
async def test_a_retry_that_is_blocked_again_keeps_the_previous_video(tmp_path):
    h = await _blocked_candidate(tmp_path)
    await h.restart("restart-1")
    h.youtube.blocked.add("yt-tracked-2")
    h.requeue_upload()
    await h.drain_uploads()

    publication = read_publication(h.group)
    assert publication is not None
    assert (publication["attempt"], publication["status"]) == ("restart-1", "blocked")
    assert h.state()["uploaded_videos"]["processed"] == _PREVIOUS
    assert h.sink.published_videos == []
    (call,) = (await h.poll(_restart_in_flight("restart-1"))).called("complete")
    assert call.args == ({"outcome": "upload_blocked"},)

    # A second restart is a fresh attempt of its own.
    await h.restart("restart-2")
    assert read_publication(h.group)["attempt"] == "restart-2"
    h.youtube.blocked.clear()
    h.requeue_upload()
    await h.drain_uploads()
    h.ttt_video = "yt-tracked-3"
    (call,) = (await h.poll(_restart_in_flight("restart-2"))).called("complete")
    assert call.args == ({"outcome": "uploaded"},)


@pytest.mark.asyncio
async def test_a_dashboard_restart_completes_without_ttt(tmp_path):
    h = await _blocked_candidate(tmp_path)
    info = apply_restart(
        h.group, "upload", None, storage_path=h.storage, requested_by="dashboard"
    )
    assert info["publication_attempt"].startswith("local-")
    h.requeue_upload()
    await h.drain_uploads()
    assert read_publication(h.group)["status"] == "published"
    assert h.state()["status"] == "complete"


@pytest.mark.asyncio
async def test_the_restart_does_not_settle_from_the_group_status(tmp_path):
    """Something else writing ``upload_blocked`` (or ``complete``) to the group
    does not settle a restart that waits on its own upload attempt."""
    h = await _blocked_candidate(tmp_path)
    await h.restart("restart-1")
    for status in ("upload_blocked", "complete"):
        state = h.state()
        state["status"] = status
        (h.group / "state.json").write_text(json.dumps(state), encoding="utf-8")
        work = await h.poll(_restart_in_flight("restart-1"))
        assert work.called("complete") == []
        assert work.called("fail") == []
        assert restart_receipt(h.group, "restart-1").get("verdict") is None


@pytest.mark.asyncio
async def test_a_newer_request_replacing_the_attempt_fails_the_restart(tmp_path):
    h = await _blocked_candidate(tmp_path)
    await h.restart("restart-1")
    # A new stabilization request renders and takes over the publication.
    (h.group / "reprocess_request.json").write_text(
        json.dumps({"request_id": "stabilize-2", "stabilization_strength": "light"}),
        encoding="utf-8",
    )
    state = h.state()
    prepare_publication(
        state, "stabilize-2", {"output_path": "x", "output_sha256": "y"}, upload=True
    )
    (h.group / "state.json").write_text(json.dumps(state), encoding="utf-8")
    assert read_publication(h.group)["previous_video_id"] == _PREVIOUS

    work = await h.poll(_restart_in_flight("restart-1"))
    (call,) = work.called("fail")
    assert "Another request replaced" in call.args[0]
    assert restart_receipt(h.group, "restart-1")["verdict"]["status"] == "failed"


@pytest.mark.asyncio
async def test_applying_the_same_restart_twice_keeps_one_attempt(tmp_path):
    """A crash between applying a restart and saving its receipt applies it
    again on the next start; the second apply follows the first attempt."""
    h = await _blocked_candidate(tmp_path)
    first = apply_restart(
        h.group,
        "upload",
        None,
        storage_path=h.storage,
        requested_by="t",
        request_id="restart-1",
    )
    again = apply_restart(
        h.group,
        "upload",
        None,
        storage_path=h.storage,
        requested_by="t",
        request_id="restart-1",
    )
    assert first == again == {"publication_attempt": "restart-1"}


@pytest.mark.asyncio
async def test_a_followed_attempt_settles_the_restart_when_it_is_acknowledged(
    tmp_path,
):
    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    await h.render_completes()  # rendered, upload queued, not yet run
    info = apply_restart(
        group,
        "upload",
        None,
        storage_path=tmp_path,
        requested_by="t",
        request_id="restart-1",
    )
    assert info == {"publication_attempt": _REQUEST}
    write_restart_receipt(group, "restart-1", from_step="upload", applied=True, **info)
    await h.drain_uploads()
    h.ttt_video = "yt-tracked-1"
    (call,) = (await h.poll(_restart_in_flight("restart-1"))).called("complete")
    assert call.args == ({"outcome": "uploaded"},)


# ---------------------------------------------------------------------------
# Stale receipts, re-runs, failures
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_receipt_this_attempt_did_not_record_is_never_published_as_it(
    tmp_path,
):
    """An earlier request's upload that finished after the requested render's
    attempt began leaves its receipt behind; the attempt uploads its own
    render instead of adopting that video."""
    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    await h.render_completes()
    DirectoryState(str(group)).record_uploaded_video("processed", "yt-older-request")
    await h.drain_uploads()
    assert h.youtube.uploads == ["g.mp4"]
    publication = read_publication(group)
    assert (publication["status"], publication["video_id"]) == (
        "published",
        "yt-tracked-1",
    )
    assert all(
        "yt-older-request" not in (url or "") for _, url, _ in h.sink.published_videos
    )


def test_an_upload_from_a_replaced_attempt_removes_its_receipt(tmp_path):
    state = _state_with("rendered")
    state["uploaded_videos"] = {"raw": _RAW, "processed": "yt-stale"}
    (tmp_path / "state.json").write_text(json.dumps(state), encoding="utf-8")
    stale = {**state[KEY], "attempt": "an-earlier-attempt"}
    assert not record_upload(tmp_path, stale, "yt-stale")
    after = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert after["uploaded_videos"] == {"raw": _RAW}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome, group_status",
    [("published", "complete"), ("blocked", "upload_blocked")],
)
async def test_a_rerun_with_identical_bytes_keeps_its_outcome(
    tmp_path, outcome, group_status
):
    """A restart from trim or combine can re-render the same bytes; the group
    settles again instead of being re-queued for processing forever."""
    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    await h.render_completes()
    if outcome == "blocked":
        h.youtube.blocked.add("yt-tracked-1")
    await h.drain_uploads()
    assert read_publication(group)["status"] == outcome
    state = h.state()
    state["status"] = "pipeline_queued_reprocess"
    (group / "state.json").write_text(json.dumps(state), encoding="utf-8")

    await h.render_completes()
    assert h.state()["status"] == group_status
    assert h.queued == []
    assert read_publication(group)["status"] == outcome


@pytest.mark.asyncio
async def test_a_failed_request_run_still_uploads_the_full_field_video(tmp_path):
    """Processing failed under a stabilization request: only the full-field
    video is outstanding, and the request does not hold it back."""
    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    state = h.state()
    state["status"] = "pipeline_failed"
    state["uploaded_videos"] = {}
    (group / "state.json").write_text(json.dumps(state), encoding="utf-8")
    h.requeue_upload()
    await h.drain_uploads()
    assert h.youtube.uploads == ["g-raw.mp4"]
    assert h.sink.full_field_videos[-1] is not None


@pytest.mark.asyncio
async def test_an_ordinary_upload_finishing_after_a_request_arrives_is_published(
    tmp_path,
):
    """A request claimed while an ordinary upload runs: that upload is still
    reported (it is the recording's video until the requested render plays)."""
    group, rendered = await _published_recording(tmp_path)
    (group / "reprocess_request.json").unlink()
    state = json.loads((group / "state.json").read_text(encoding="utf-8"))
    state["status"] = "pipeline_complete"
    state["uploaded_videos"] = {"raw": _RAW}
    (group / "state.json").write_text(json.dumps(state), encoding="utf-8")
    h = _Harness(tmp_path, group, rendered)
    upload = h.youtube.upload_video

    def upload_then_request_arrives(path, *a, **k):
        vid = upload(path, *a, **k)
        (group / "reprocess_request.json").write_text(
            json.dumps({"request_id": _REQUEST, "stabilization_strength": "heavy"}),
            encoding="utf-8",
        )
        assert nudge_to_reprocess(group)
        return vid

    h.youtube.upload_video = upload_then_request_arrives  # type: ignore[method-assign]
    h.requeue_upload()
    await h.drain_uploads()
    assert h.sink.published_videos[-1][1] == "https://youtu.be/yt-tracked-1"
    assert h.state()["status"] == "pipeline_queued_reprocess"


def _new_request_arrives(group: Path) -> None:
    (group / "reprocess_request.json").write_text(
        json.dumps({"request_id": "stabilize-2", "stabilization_strength": "light"}),
        encoding="utf-8",
    )
    assert nudge_to_reprocess(group)


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", [False, True])
async def test_a_run_queued_during_the_upload_keeps_the_group(tmp_path, blocked):
    """A new request queued while the requested render uploads: the upload's
    result is recorded, but the group stays queued for that run (not complete,
    not archived)."""
    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    archive = MagicMock(add_work=AsyncMock())
    h.upload.archive_processor = archive
    await h.render_completes()
    if blocked:
        h.youtube.blocked.add("yt-tracked-1")
    upload = h.youtube.upload_video

    def upload_then_new_request(path, *a, **k):
        vid = upload(path, *a, **k)
        _new_request_arrives(group)
        return vid

    h.youtube.upload_video = upload_then_new_request  # type: ignore[method-assign]
    await h.drain_uploads()
    assert h.state()["status"] == "pipeline_queued_reprocess"
    assert archive.add_work.await_count == 0
    publication = read_publication(group)
    assert publication["status"] == ("blocked" if blocked else "published")
    if not blocked:  # the new video plays: TTT is told
        assert h.sink.published_videos[-1][1] == "https://youtu.be/yt-tracked-1"


@pytest.mark.asyncio
async def test_a_restart_from_processing_during_the_upload_is_not_settled_by_it(
    tmp_path,
):
    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    await h.render_completes()
    upload = h.youtube.upload_video

    def upload_then_restart(path, *a, **k):
        vid = upload(path, *a, **k)
        write_restart_receipt(
            group, "restart-p", from_step="ball_detect", applied=False
        )
        info = apply_restart(
            group,
            "ball_detect",
            None,
            storage_path=tmp_path,
            requested_by="t",
            request_id="restart-p",
        )
        write_restart_receipt(group, "restart-p", applied=True, **(info or {}))
        return vid

    h.youtube.upload_video = upload_then_restart  # type: ignore[method-assign]
    await h.drain_uploads()
    assert h.state()["status"] == "pipeline_queued_reprocess"
    row = _row("restart-p", status="running", current_step="ball_detect")
    row["phases"] = {"from_step": "ball_detect"}
    work = await h.poll(WorkItem(REPROCESS, "restart-p", row, "running"))
    assert work.called("complete") == []


@pytest.mark.asyncio
async def test_a_stop_after_the_receipt_is_saved_does_not_upload_again(tmp_path):
    """YouTube returned the id and the receipt was saved, then the task stopped
    (quota, service stop) before it returned: the next run checks that upload
    instead of uploading the game again."""
    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    await h.render_completes()
    upload = h.youtube.upload_video

    def upload_saves_receipt_then_stops(path, *a, on_video_id=None, **k):
        vid = upload(path, *a, **k)
        if on_video_id:
            on_video_id(vid)
        if len(h.youtube.uploads) == 1:
            raise YouTubeQuotaError("quota")
        return vid

    h.youtube.upload_video = upload_saves_receipt_then_stops  # type: ignore[method-assign]
    with pytest.raises(YouTubeQuotaError):
        await h.drain_uploads()
    assert read_publication(group)["uploaded_id"] == "yt-tracked-1"
    h.requeue_upload()
    await h.drain_uploads()
    assert h.youtube.uploads == ["g.mp4"]
    publication = read_publication(group)
    assert (publication["status"], publication["video_id"]) == (
        "published",
        "yt-tracked-1",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True])
async def test_a_render_made_with_uploads_off_uploads_once_they_are_on(
    tmp_path, restart
):
    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    h.config.youtube.enabled = False
    await h.render_completes()
    assert read_publication(group)["status"] == "local"
    h.config.youtube.enabled = True
    if restart:
        info = apply_restart(
            group, "upload", None, storage_path=tmp_path, requested_by="dashboard"
        )
        assert info["publication_attempt"].startswith("local-")
    h.requeue_upload()
    await h.drain_uploads()
    assert h.youtube.uploads == ["g.mp4"]
    publication = read_publication(group)
    assert (publication["status"], publication["video_id"]) == (
        "published",
        "yt-tracked-1",
    )
    assert publication["previous_video_id"] == _PREVIOUS
    assert h.state()["status"] == "complete"


@pytest.mark.asyncio
async def test_an_unchanged_render_is_not_hashed_again_on_each_pass(tmp_path):
    from video_grouper.task_processors import upload_processor

    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    await h.render_completes()
    with patch.object(
        upload_processor, "render_identity", side_effect=AssertionError("hashed")
    ):
        h.config.youtube.enabled = False  # nothing uploads on these passes
        for _ in range(3):
            h.requeue_upload()
            await h.drain_uploads()
    assert h.youtube.uploads == []
    # A render changed on disk is hashed and found to differ.
    rendered.write_bytes(b"another render")
    h.config.youtube.enabled = True
    h.requeue_upload()
    await h.drain_uploads()
    assert h.youtube.uploads == []
    assert read_publication(group)["status"] == "blocked"


def test_a_new_request_can_requeue_a_blocked_recording(tmp_path):
    (tmp_path / "state.json").write_text(
        json.dumps({"status": "upload_blocked"}), encoding="utf-8"
    )
    assert nudge_to_reprocess(tmp_path) is True
    assert json.loads((tmp_path / "state.json").read_text())["status"] == (
        "pipeline_queued_reprocess"
    )


# ---------------------------------------------------------------------------
# Units: the publication's restart rules
# ---------------------------------------------------------------------------


def _state_with(status: str, **publication) -> dict:
    return {
        "status": "upload_blocked",
        "uploaded_videos": {"raw": _RAW, "processed": _PREVIOUS},
        "youtube_availability": {"outcome": "blocked", "next_check": 1e12},
        KEY: {
            "request_id": _REQUEST,
            "output_path": "g.mp4",
            "output_sha256": "abc",
            "attempt": _REQUEST,
            "previous_video_id": _PREVIOUS,
            "status": status,
            **publication,
        },
    }


def test_a_blocked_attempt_is_replaced_by_one_keyed_by_the_restart():
    state = _state_with("blocked", error="Rejected", uploaded_id="yt-blocked")
    assert restart_upload(state, _REQUEST, "restart-1") == "restart-1"
    assert state[KEY]["attempt"] == "restart-1"
    assert state[KEY]["status"] == "rendered"
    assert state[KEY]["error"] is None
    assert state[KEY]["uploaded_id"] is None
    assert state[KEY]["previous_video_id"] == _PREVIOUS
    assert state["uploaded_videos"] == {"raw": _RAW}
    assert state["youtube_availability"] is None


def test_a_render_made_with_uploads_off_starts_an_attempt_on_restart():
    state = _state_with("local")
    assert restart_upload(state, _REQUEST, "restart-1") == "restart-1"
    assert state[KEY]["status"] == "rendered"
    assert state[KEY]["previous_video_id"] == _PREVIOUS
    assert state["uploaded_videos"] == {"raw": _RAW}


def test_a_local_restart_gets_its_own_attempt_id():
    state = _state_with("blocked")
    attempt = restart_upload(state, _REQUEST, None)
    assert attempt is not None and attempt.startswith("local-")
    other = _state_with("blocked")
    assert restart_upload(other, _REQUEST, None) != attempt


def test_an_attempt_under_way_is_followed_not_restarted():
    state = _state_with("rendered")
    before = json.loads(json.dumps(state))
    assert restart_upload(state, _REQUEST, "restart-1") == _REQUEST
    assert state == before


@pytest.mark.parametrize(
    "status, active",
    [
        ("published", _REQUEST),  # finished: the ordinary restart applies
        ("blocked", "another-request"),  # the render belongs to another request
        ("blocked", None),  # no request owns the recording now
    ],
)
def test_no_request_bound_restart_otherwise(status, active):
    state = _state_with(status)
    before = json.loads(json.dumps(state))
    assert restart_upload(state, active, "restart-1") is None
    assert state == before


def test_results_are_applied_only_to_their_own_attempt(tmp_path):
    state = _state_with("blocked")
    restart_upload(state, _REQUEST, "restart-1")
    (tmp_path / "state.json").write_text(json.dumps(state), encoding="utf-8")
    stale = {**state[KEY], "attempt": _REQUEST}
    current = read_publication(tmp_path)
    assert current is not None

    assert not record_outcome(tmp_path, stale, status="blocked", error="late")
    assert read_publication(tmp_path) == current
    assert record_outcome(tmp_path, current, status="blocked", error="again")
    after = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert after[KEY]["status"] == "blocked"
    assert after["uploaded_videos"]["processed"] == _PREVIOUS


def test_only_the_attempts_own_new_upload_can_publish(tmp_path):
    state = _state_with("rendered")
    state["uploaded_videos"] = {"raw": _RAW, "processed": "yt-new"}
    (tmp_path / "state.json").write_text(json.dumps(state), encoding="utf-8")
    publication = read_publication(tmp_path)
    assert publication is not None
    # Not recorded by this attempt yet, or the previous video: refused.
    assert not record_outcome(
        tmp_path, publication, status="published", video_id="yt-new"
    )
    assert not record_outcome(
        tmp_path, publication, status="published", video_id=_PREVIOUS
    )
    # Bound to the attempt in the write that saves the receipt.
    DirectoryState(str(tmp_path)).record_uploaded_video(
        "processed",
        "yt-new",
        on_write=lambda data: bind_upload(data, publication, "yt-new"),
    )
    assert record_upload(tmp_path, publication, "yt-new")
    assert record_outcome(
        tmp_path, publication, status="published", video_id="yt-new", now=100.0
    )
    after = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert after[KEY]["published_at"] == 100.0
    # Completing the group waits for the game's publication to be saved.
    assert after["status"] == "upload_blocked"


def test_the_first_attempt_is_keyed_by_the_request(tmp_path):
    render = tmp_path / "g.mp4"
    render.write_bytes(b"render")
    state: dict = {"uploaded_videos": {"processed": _PREVIOUS}}
    prepare_publication(state, _REQUEST, render_identity(render), upload=True)
    assert state[KEY]["attempt"] == _REQUEST


def test_a_restart_without_a_publication_is_the_ordinary_restart(tmp_path):
    (tmp_path / "state.json").write_text(
        json.dumps({"status": "upload_blocked"}), encoding="utf-8"
    )
    (tmp_path / "reprocess_request.json").write_text(
        json.dumps({"request_id": _REQUEST, "stabilization_strength": "heavy"}),
        encoding="utf-8",
    )
    info = apply_restart(
        tmp_path,
        "upload",
        None,
        storage_path=tmp_path,
        requested_by="t",
        request_id="restart-1",
    )
    assert info == {}
    assert json.loads((tmp_path / "state.json").read_text())["status"] == (
        "pipeline_complete"
    )


def test_a_restart_without_state_creates_none(tmp_path):
    (tmp_path / "reprocess_request.json").write_text(
        json.dumps({"request_id": _REQUEST, "stabilization_strength": "heavy"}),
        encoding="utf-8",
    )
    apply_restart(tmp_path, "upload", None, storage_path=tmp_path, requested_by="t")
    assert json.loads((tmp_path / "state.json").read_text()) == {
        "status": "pipeline_complete"
    }


def test_a_failed_run_is_not_reopened_for_upload(tmp_path):
    state = _state_with("blocked")
    state["status"] = "pipeline_failed"
    (tmp_path / "state.json").write_text(json.dumps(state), encoding="utf-8")
    (tmp_path / "reprocess_request.json").write_text(
        json.dumps({"request_id": _REQUEST, "stabilization_strength": "heavy"}),
        encoding="utf-8",
    )
    info = apply_restart(
        tmp_path,
        "upload",
        None,
        storage_path=tmp_path,
        requested_by="t",
        request_id="restart-1",
    )
    assert info == {}
    after = json.loads((tmp_path / "state.json").read_text())
    assert after["status"] == "pipeline_failed"
    assert after[KEY]["status"] == "blocked"


# ---------------------------------------------------------------------------
# Review findings: stale receipts on a retried task, settling only once the
# game page moved, a bounded wait for TTT, replays, the full-field video
# ---------------------------------------------------------------------------


def _fail_processed_receipt_writes():
    """Saving the stabilized video's receipt fails (a state.json write error)."""
    real = DirectoryState.record_uploaded_video

    def record(self, kind, *args, **kwargs):
        if kind == "processed":
            raise OSError("state.json could not be written")
        return real(self, kind, *args, **kwargs)

    return patch.object(DirectoryState, "record_uploaded_video", record)


@pytest.mark.asyncio
async def test_a_receipt_kept_on_a_retried_task_is_not_published_for_a_newer_request(
    tmp_path,
):
    """Attempt A's receipt could not be saved, so it stays on the queued task.
    A newer request renders before the retry: the retry must not publish A's
    video as the newer request's; the newer render is uploaded instead."""
    from video_grouper.integrations.recordings.base import PublicationSaveError

    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    await h.render_completes()
    (task,) = h.queued
    with _fail_processed_receipt_writes(), pytest.raises(PublicationSaveError):
        await h.drain_uploads()
    assert task._upload_receipts["processed"][0] == "yt-tracked-1"

    # Request 2 renders new bytes and takes over the publication.
    (group / "reprocess_request.json").write_text(
        json.dumps({"request_id": "stabilize-2", "stabilization_strength": "light"}),
        encoding="utf-8",
    )
    rendered.write_bytes(b"newer render")
    await h.pipeline._handle_successful_completion(
        PipelineTask(group, str(rendered), str(rendered)), "stabilize-2"
    )
    # The queue retries the same task object (the new request's is a duplicate).
    h.queued[:] = [task]
    await h.drain_uploads()

    assert h.youtube.uploads == ["g.mp4", "g.mp4"]
    publication = read_publication(group)
    assert (publication["request_id"], publication["status"]) == (
        "stabilize-2",
        "published",
    )
    assert publication["video_id"] == "yt-tracked-2"
    assert h.state()["uploaded_videos"]["processed"] == "yt-tracked-2"
    assert all(
        "yt-tracked-1" not in (url or "") for _, url, _ in h.sink.published_videos
    )


@pytest.mark.asyncio
async def test_a_retried_task_starts_each_pass_without_the_last_passes_results(
    tmp_path,
):
    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    task = YoutubeUploadTask(group_dir=_GROUP)
    task.youtube_video_id = "yt-from-an-earlier-pass"
    task.raw_youtube_video_id = "yt-raw-from-an-earlier-pass"
    task.youtube_outcome = "blocked"
    # The requested render has not finished: this pass waits.
    h.queued.append(task)
    await h.drain_uploads()
    assert (task.youtube_video_id, task.raw_youtube_video_id) == (None, None)
    assert task.youtube_outcome is None
    assert h.sink.published_videos == [] and h.youtube.uploads == []


@pytest.mark.asyncio
async def test_the_request_settles_only_once_the_game_publication_is_saved(tmp_path):
    """Saving the game's publication fails after the new video went live: the
    group stays open for recovery, and the request does not report "uploaded"
    even when TTT's recording shows the new video. Recovery publishes it."""
    from video_grouper.integrations.recordings.base import PublicationSaveError

    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    await h.render_completes()
    real_published = h.sink.published

    async def save_fails(*args, **kwargs):
        raise PublicationSaveError("the publication could not be saved")

    h.sink.published = save_fails  # type: ignore[method-assign]
    with pytest.raises(PublicationSaveError):
        await h.drain_uploads()
    publication = read_publication(group)
    assert (publication["status"], publication["video_id"]) == (
        "published",
        "yt-tracked-1",
    )
    assert not publication.get("page_published")
    assert h.state()["status"] == "pipeline_complete"  # recovery queues it again

    h.ttt_video = "yt-tracked-1"  # e.g. the upload step's report got through
    work = await h.poll(_stabilization_in_flight())
    assert work.called("complete") == [] and work.called("fail") == []

    # The state auditor queues the upload again; it publishes the game page.
    h.sink.published = real_published  # type: ignore[method-assign]
    h.requeue_upload()
    await h.drain_uploads()
    assert h.youtube.uploads == ["g.mp4"]
    assert h.sink.published_videos[-1][1] == "https://youtu.be/yt-tracked-1"
    assert h.state()["status"] == "complete"
    assert read_publication(group)["page_published"] is True
    (call,) = (await h.poll(_stabilization_in_flight())).called("complete")
    assert call.args == ({"outcome": "uploaded"},)


@pytest.mark.asyncio
async def test_waiting_for_ttt_to_show_the_new_video_is_bounded(tmp_path):
    """TTT's recording never shows the new video: the upload step is reported
    again a few times at most, then the request fails with the reason."""
    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    await h.render_completes()
    await h.drain_uploads()
    assert read_publication(group)["page_published"] is True
    for _ in range(5):
        work = await h.poll(_stabilization_in_flight())
        assert work.called("complete") == [] and work.called("fail") == []
    assert h.ttt.update_recording_step.call_count == TTTPoller.ACK_MAX_RESENDS

    state = h.state()
    state[KEY]["published_at"] -= TTTPoller.ACK_TIMEOUT_SECONDS
    (group / "state.json").write_text(json.dumps(state), encoding="utf-8")
    work = await h.poll(_stabilization_in_flight())
    (call,) = work.called("fail")
    assert "did not show the new video yt-tracked-1" in call.args[0]
    assert work.called("complete") == []
    assert h.ttt.update_recording_step.call_count == TTTPoller.ACK_MAX_RESENDS


@pytest.mark.asyncio
async def test_a_restart_replayed_after_its_attempt_finished_does_not_upload_again(
    tmp_path,
):
    h = await _blocked_candidate(tmp_path)
    await h.restart("restart-1")
    h.youtube.blocked.add("yt-tracked-2")
    h.requeue_upload()
    await h.drain_uploads()
    assert read_publication(h.group)["status"] == "blocked"

    # A stop before the restart's receipt was saved applies it again.
    info = apply_restart(
        h.group,
        "upload",
        None,
        storage_path=h.storage,
        requested_by="t",
        request_id="restart-1",
    )
    assert info == {"publication_attempt": "restart-1"}
    assert read_publication(h.group)["status"] == "blocked"
    assert h.state()["status"] == "upload_blocked"
    h.requeue_upload()
    await h.drain_uploads()
    assert h.youtube.uploads == ["g.mp4", "g.mp4"]


@pytest.mark.asyncio
async def test_a_blocked_full_field_video_does_not_block_the_stabilized_one(tmp_path):
    """Only the full-field video is claimed: the stabilized video plays, so it
    is published, and the full-field video is re-checked like any blocked
    game's instead of the stabilized render being uploaded again."""
    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    await h.render_completes()
    h.youtube.blocked.add(_RAW)
    await h.drain_uploads()
    assert h.youtube.uploads == ["g.mp4"]
    publication = read_publication(group)
    assert (publication["status"], publication["video_id"]) == (
        "published",
        "yt-tracked-1",
    )
    assert h.sink.published_videos[-1][1] == "https://youtu.be/yt-tracked-1"
    assert h.sink.full_field_videos[-1] is None
    assert h.state()["status"] == "upload_blocked"
    h.ttt_video = "yt-tracked-1"
    (call,) = (await h.poll(_stabilization_in_flight())).called("complete")
    assert call.args == ({"outcome": "uploaded"},)

    # Further passes upload nothing again.
    h.requeue_upload()
    await h.drain_uploads()
    assert h.youtube.uploads == ["g.mp4"]


def _make_recheck_due(h: _Harness) -> None:
    state = h.state()
    state[KEY]["recheck_at"] = 0
    (h.group / "state.json").write_text(json.dumps(state), encoding="utf-8")


@pytest.mark.asyncio
async def test_a_blocked_stabilized_upload_is_asked_about_again_and_published(
    tmp_path,
):
    """Like a blocked game, the blocked stabilized upload is re-checked every
    few hours; once its claim is released it is published without a restart
    and without uploading again."""
    h = await _blocked_candidate(tmp_path)
    h.youtube.blocked.clear()
    # Not due yet: nothing is asked or uploaded.
    h.requeue_upload()
    await h.drain_uploads()
    assert read_publication(h.group)["status"] == "blocked"

    _make_recheck_due(h)
    h.requeue_upload()
    await h.drain_uploads()
    assert h.youtube.uploads == ["g.mp4"]
    publication = read_publication(h.group)
    assert (publication["status"], publication["video_id"]) == (
        "published",
        "yt-tracked-1",
    )
    assert h.state()["status"] == "complete"
    assert h.state()["uploaded_videos"]["processed"] == "yt-tracked-1"
    assert h.sink.published_videos[-1][1] == "https://youtu.be/yt-tracked-1"


@pytest.mark.asyncio
async def test_the_camera_manager_is_told_once_when_a_stabilized_upload_is_blocked(
    tmp_path,
):
    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    h.upload.ntfy_service = MagicMock(send_notification=AsyncMock(return_value=True))
    await h.render_completes()
    h.youtube.blocked.add("yt-tracked-1")
    await h.drain_uploads()
    (call,) = h.upload.ntfy_service.send_notification.await_args_list
    assert call.kwargs["title"] == "YouTube video blocked"
    assert "Rejected by the test provider" in call.kwargs["message"]

    # Still blocked at the re-check: not told again.
    _make_recheck_due(h)
    h.requeue_upload()
    await h.drain_uploads()
    publication = read_publication(group)
    assert publication["status"] == "blocked"
    assert publication["recheck_at"] > 0
    assert h.state()["uploaded_videos"]["processed"] == _PREVIOUS
    assert h.upload.ntfy_service.send_notification.await_count == 1
    assert h.youtube.uploads == ["g.mp4"]


def _age_kept_video_report(h: _Harness, seconds: float, *, first: bool = False) -> None:
    """Move the last (and with *first*, the first) try of the kept-video
    report *seconds* into the past."""
    state = h.state()
    keys = ["result_tried_at"] + (["result_first_tried_at"] if first else [])
    for key in keys:
        state[KEY][key] -= seconds
    (h.group / "state.json").write_text(json.dumps(state), encoding="utf-8")


async def _changed_render_report_lost(tmp_path) -> _Harness:
    """The requested render changed on disk before its upload, so nothing was
    uploaded and no re-check will come; TTT did not take the report that the
    recording keeps its previous video."""
    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    await h.render_completes()
    rendered.write_bytes(rendered.read_bytes() + b"changed")
    h.sink.progress_delivered = False
    await h.drain_uploads()
    publication = read_publication(group)
    assert publication["status"] == "blocked"
    assert publication["result_reported"] is False
    assert [status for status, _ in _upload_steps(h)] == ["complete"]
    h.sink.steps.clear()
    return h


@pytest.mark.asyncio
async def test_a_changed_render_report_ttt_did_not_take_is_sent_again(tmp_path):
    """The lost report is sent again once 15 minutes have passed; once TTT
    has it the passes are quiet, and nothing is uploaded."""
    h = await _changed_render_report_lost(tmp_path)
    h.sink.progress_delivered = True  # TTT is back
    _age_kept_video_report(h, PAGE_RETRY_SECONDS)
    h.requeue_upload()
    await h.drain_uploads()
    assert [status for status, _ in _upload_steps(h)] == ["complete"]
    assert read_publication(h.group)["result_reported"] is True

    h.sink.steps.clear()
    _age_kept_video_report(h, PAGE_RETRY_SECONDS)
    h.requeue_upload()
    await h.drain_uploads()
    assert _upload_steps(h) == []
    assert h.youtube.uploads == []


@pytest.mark.asyncio
async def test_a_lost_changed_render_report_is_not_sent_again_within_15_minutes(
    tmp_path,
):
    """The state auditor queues the group every minute: a destination that
    does not take the report is asked at most every 15 minutes, not at each
    pass."""
    h = await _changed_render_report_lost(tmp_path)
    for _ in range(3):
        h.requeue_upload()
        await h.drain_uploads()
    assert _upload_steps(h) == []

    _age_kept_video_report(h, PAGE_RETRY_SECONDS)
    h.requeue_upload()
    await h.drain_uploads()
    assert [status for status, _ in _upload_steps(h)] == ["complete"]
    h.sink.steps.clear()
    h.requeue_upload()
    await h.drain_uploads()
    assert _upload_steps(h) == []


@pytest.mark.asyncio
async def test_a_lost_changed_render_report_is_given_up_after_a_day(tmp_path):
    """A destination that never takes the report (e.g. the recording was
    removed there) is not asked forever: not after 24 hours from the first
    try, the same deadline as the game's publication of a new video."""
    h = await _changed_render_report_lost(tmp_path)
    _age_kept_video_report(h, PUBLICATION_DEADLINE_SECONDS, first=True)
    for _ in range(2):
        h.requeue_upload()
        await h.drain_uploads()
    assert _upload_steps(h) == []
    assert read_publication(h.group)["result_reported"] is False


@pytest.mark.asyncio
async def test_a_kept_video_report_ttt_did_not_take_is_sent_again_at_the_re_check(
    tmp_path,
):
    """TTT was unreachable when the stabilized upload was found blocked, so
    its upload step still says "running". The next re-check that finds it
    still blocked reports the recording's kept (previous) video again,
    without telling the camera manager again; once TTT has it, the re-checks
    are quiet."""
    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    h.upload.ntfy_service = MagicMock(send_notification=AsyncMock(return_value=True))
    await h.render_completes()
    h.youtube.blocked.add("yt-tracked-1")
    h.sink.progress_delivered = False
    await h.drain_uploads()
    assert [status for status, _ in _upload_steps(h)] == ["running", "complete"]
    assert read_publication(group)["result_reported"] is False

    h.sink.progress_delivered = True  # TTT is back
    h.sink.steps.clear()
    _make_recheck_due(h)
    h.requeue_upload()
    await h.drain_uploads()
    assert _upload_steps(h) == [
        ("running", None),
        (
            "complete",
            {
                "youtube_url": f"https://youtu.be/{_PREVIOUS}",
                "youtube_video_id": _PREVIOUS,
            },
        ),
    ]
    publication = read_publication(group)
    assert publication["status"] == "blocked"
    assert publication["result_reported"] is True

    h.sink.steps.clear()
    _make_recheck_due(h)
    h.requeue_upload()
    await h.drain_uploads()
    assert _upload_steps(h) == []
    assert h.upload.ntfy_service.send_notification.await_count == 1
    assert h.youtube.uploads == ["g.mp4"]
    assert h.state()["uploaded_videos"]["processed"] == _PREVIOUS


def test_a_render_that_changes_while_it_is_hashed_is_refused(tmp_path):
    from video_grouper.pipeline import stabilization_publication

    render = tmp_path / "g.mp4"
    render.write_bytes(b"render")
    real_digest = stabilization_publication.file_digest

    def digest_while_rewritten(media, name):
        result = real_digest(media, name)
        with render.open("ab") as more:
            more.write(b" and more")
        return result

    with (
        patch.object(stabilization_publication, "file_digest", digest_while_rewritten),
        pytest.raises(OSError, match="changed while it was hashed"),
    ):
        stabilization_publication.render_identity_and_stat(render)


# ---------------------------------------------------------------------------
# A restart during a re-check, a publication the destination did not take,
# and re-checks that report nothing new
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_restart_during_a_blocked_re_check_uploads_again(tmp_path):
    """A restart from Upload arrives while the blocked upload is being asked
    about again: the restart is a new upload of its own, not a follower of
    the re-check (which may sit open while YouTube's lookup fails)."""
    h = await _blocked_candidate(tmp_path)
    blocked = read_publication(h.group)
    assert reopen_for_recheck(h.group, blocked, now=blocked["recheck_at"])
    assert read_publication(h.group)["status"] == "rendered"

    await h.restart("restart-1")
    receipt = restart_receipt(h.group, "restart-1")
    assert receipt["publication_attempt"] == "restart-1"
    publication = read_publication(h.group)
    assert (publication["attempt"], publication["status"]) == ("restart-1", "rendered")
    assert not publication.get("rechecks")
    assert publication["previous_video_id"] == _PREVIOUS
    assert "processed" not in h.state()["uploaded_videos"]

    h.requeue_upload()
    await h.drain_uploads()
    assert h.youtube.uploads == ["g.mp4", "g.mp4"]
    h.ttt_video = "yt-tracked-2"
    (call,) = (await h.poll(_restart_in_flight("restart-1"))).called("complete")
    assert call.args == ({"outcome": "uploaded"},)


@pytest.mark.asyncio
async def test_a_restart_during_a_re_check_pass_uploads_the_render_once(tmp_path):
    """The restart lands while the re-check pass is under way (here while it
    asks TTT about the game): the pass was given the replaced attempt, and must
    not upload for it. The restart's own attempt uploads the render once."""
    h = await _blocked_candidate(tmp_path)
    _make_recheck_due(h)
    real_team_game = h.sink.team_game

    async def restart_arrives(group_dir):
        h.sink.team_game = real_team_game  # type: ignore[method-assign]
        await h.restart("restart-1")
        return await real_team_game(group_dir)

    h.sink.team_game = restart_arrives  # type: ignore[method-assign]
    h.requeue_upload()
    await h.drain_uploads()
    assert h.youtube.uploads == ["g.mp4"]  # the blocked one only
    publication = read_publication(h.group)
    assert (publication["attempt"], publication["status"]) == ("restart-1", "rendered")
    assert "processed" not in h.state()["uploaded_videos"]

    h.requeue_upload()
    await h.drain_uploads()
    assert h.youtube.uploads == ["g.mp4", "g.mp4"]
    publication = read_publication(h.group)
    assert (publication["attempt"], publication["status"]) == ("restart-1", "published")
    assert publication["video_id"] == "yt-tracked-2"


def test_a_restart_replayed_during_its_own_re_check_is_followed():
    state = _state_with("rendered", attempt="restart-1", rechecks=1)
    before = json.loads(json.dumps(state))
    assert restart_upload(state, _REQUEST, "restart-1") == "restart-1"
    assert state == before


def test_any_other_restart_during_a_re_check_starts_a_new_attempt():
    state = _state_with("rendered", rechecks=1, uploaded_id="yt-blocked")
    assert restart_upload(state, _REQUEST, "restart-2") == "restart-2"
    assert state[KEY]["attempt"] == "restart-2"
    assert state[KEY]["uploaded_id"] is None
    assert not state[KEY]["rechecks"]


def _sink_does_not_send(h: _Harness):
    """The destination does not take the game's publication (e.g. signed out)."""
    real = h.sink.published

    async def not_sent(*args, **kwargs):
        await real(*args, **kwargs)
        return False

    h.sink.published = not_sent  # type: ignore[method-assign]
    return real


@pytest.mark.asyncio
async def test_without_a_destination_the_group_completes_at_once(tmp_path):
    """TTT off: the Null sink never takes a publication, so there is nothing to
    send again; the group completes and is archived as soon as the new video
    plays, not 24 hours later."""
    h = await _blocked_candidate(tmp_path)
    h.upload.recordings = NullRecordingSink()
    archive = h.upload.archive_processor = MagicMock(add_work=AsyncMock())
    apply_restart(
        h.group, "upload", None, storage_path=h.storage, requested_by="dashboard"
    )
    h.requeue_upload()
    await h.drain_uploads()
    publication = read_publication(h.group)
    assert publication["status"] == "published"
    assert not publication.get("page_tried_at")
    assert h.state()["status"] == "complete"
    assert archive.add_work.await_count == 1


@pytest.mark.asyncio
async def test_a_publication_the_destination_never_takes_is_not_held(tmp_path):
    """A recording the destination will never attach (a mixed-camera one):
    sending it again is no use, so the group completes at once."""
    h = await _blocked_candidate(tmp_path)
    real = h.sink.published

    async def never_taken(*args, **kwargs):
        await real(*args, **kwargs)
        return None

    h.sink.published = never_taken  # type: ignore[method-assign]
    await h.restart("restart-1")
    h.requeue_upload()
    await h.drain_uploads()
    assert read_publication(h.group)["status"] == "published"
    assert h.state()["status"] == "complete"


def _age(h: _Harness, **fields) -> None:
    state = h.state()
    for name, seconds in fields.items():
        state[KEY][name] -= seconds
    (h.group / "state.json").write_text(json.dumps(state), encoding="utf-8")


@pytest.mark.asyncio
async def test_a_publication_the_destination_did_not_take_is_sent_again(tmp_path):
    from video_grouper.pipeline.stabilization_publication import PAGE_RETRY_SECONDS

    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    archive = MagicMock(add_work=AsyncMock())
    h.upload.archive_processor = archive
    await h.render_completes()
    real = _sink_does_not_send(h)
    await h.drain_uploads()
    publication = read_publication(group)
    assert (publication["status"], publication["video_id"]) == (
        "published",
        "yt-tracked-1",
    )
    assert not publication.get("page_published")
    assert publication["page_tried_at"] > 0
    # Kept open to send it again: not complete, not archived.
    assert h.state()["status"] == "pipeline_complete"
    assert archive.add_work.await_count == 0

    # Not due yet: nothing is sent or reported.
    sent, steps = len(h.sink.published_videos), len(_upload_steps(h))
    h.requeue_upload()
    await h.drain_uploads()
    assert len(h.sink.published_videos) == sent
    assert len(_upload_steps(h)) == steps

    # Due: only the game's publication is sent again (no new upload, and the
    # upload step is not reported again: TTT alerts on each completion).
    h.sink.published = real  # type: ignore[method-assign]
    _age(h, page_tried_at=PAGE_RETRY_SECONDS)
    h.requeue_upload()
    await h.drain_uploads()
    assert h.youtube.uploads == ["g.mp4"]
    assert len(h.sink.published_videos) == sent + 1
    assert len(_upload_steps(h)) == steps
    assert read_publication(group)["page_published"] is True
    assert h.state()["status"] == "complete"
    assert archive.add_work.await_count == 1
    h.ttt_video = "yt-tracked-1"
    (call,) = (await h.poll(_stabilization_in_flight())).called("complete")
    assert call.args == ({"outcome": "uploaded"},)


@pytest.mark.asyncio
async def test_a_publication_never_taken_is_given_up_after_the_deadline(tmp_path):
    from video_grouper.pipeline.stabilization_publication import (
        PAGE_RETRY_SECONDS,
        PUBLICATION_DEADLINE_SECONDS,
    )

    group, rendered = await _published_recording(tmp_path)
    h = _Harness(tmp_path, group, rendered)
    await h.render_completes()
    _sink_does_not_send(h)
    await h.drain_uploads()
    assert h.state()["status"] == "pipeline_complete"

    _age(
        h,
        page_tried_at=PAGE_RETRY_SECONDS,
        published_at=PUBLICATION_DEADLINE_SECONDS,
    )
    h.requeue_upload()
    await h.drain_uploads()
    assert h.state()["status"] == "complete"
    assert not read_publication(group).get("page_published")
    (call,) = (await h.poll(_stabilization_in_flight())).called("fail")
    assert "was not delivered" in call.args[0]


@pytest.mark.asyncio
async def test_a_re_check_that_finds_the_upload_still_blocked_reports_nothing(
    tmp_path,
):
    """Each completion report raises a TTT alert: a re-check that changes
    nothing reports nothing; one that finds the upload playable reports it."""
    h = await _blocked_candidate(tmp_path)
    steps = len(_upload_steps(h))
    for _ in range(2):
        _make_recheck_due(h)
        h.requeue_upload()
        await h.drain_uploads()
        assert read_publication(h.group)["status"] == "blocked"
    assert len(_upload_steps(h)) == steps

    h.youtube.blocked.clear()
    _make_recheck_due(h)
    h.requeue_upload()
    await h.drain_uploads()
    assert read_publication(h.group)["status"] == "published"
    assert _upload_steps(h)[steps:] == [
        (
            "complete",
            {
                "youtube_url": "https://youtu.be/yt-tracked-1",
                "youtube_video_id": "yt-tracked-1",
            },
        )
    ]
