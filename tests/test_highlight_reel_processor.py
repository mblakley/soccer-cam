"""Tests for HighlightReelProcessor, against the work-source interface
(FakeWorkSource). Which TTT endpoint serves each verb (game- vs moment-clips,
claim with camera_id, report_blocker, ...) is tested in
tests/integrations/work/test_ttt_work_source.py."""

from __future__ import annotations

import asyncio
import os
import shutil
import time
from datetime import UTC
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from video_grouper.integrations.work import HIGHLIGHT_REEL
from video_grouper.integrations.work.fake import FakeWorkSource
from video_grouper.task_processors.highlight_reel_processor import (
    HighlightReelProcessor,
)
from video_grouper.task_processors.tasks.ttt.highlight_reel_task import (
    HighlightReelTask,
)


def _make_config(camera_id: str | None = "cam-xyz"):
    ttt = MagicMock()
    ttt.camera_id = camera_id
    config = MagicMock()
    config.ttt = ttt
    return config


async def _drain(processor, *reels):
    """The work poller owns polling + add_work. Test helper: run the given
    reel(s) through ``process_item`` directly — i.e. skip the poll step and
    exercise the processing path."""
    for reel in reels:
        await processor.process_item(HighlightReelTask(ttt_id=reel["id"], payload=reel))


def _work(clips_by_reel: dict, **kw) -> FakeWorkSource:
    """A work source whose ``details`` serves each reel's clips."""
    return FakeWorkSource(
        details={rid: {"clips": clips} for rid, clips in clips_by_reel.items()}, **kw
    )


def _progress(work) -> list[tuple[str, float]]:
    return [(c.args[0], c.args[1]) for c in work.called("progress")]


def _only(work, verb):
    """The single ``verb`` call's args."""
    (call,) = work.called(verb)
    return call.args


def _make_processor(tmp_path, *, work=None, youtube_uploader=None):
    if work is None:
        work = FakeWorkSource()
    if youtube_uploader is None:
        youtube_uploader = MagicMock()
        youtube_uploader.upload_video = MagicMock(return_value="YT_REEL_123")
        youtube_uploader.confirm_upload = MagicMock(return_value="processed")
    if isinstance(youtube_uploader, MagicMock) and not isinstance(
        youtube_uploader.channel_id.return_value, str
    ):
        youtube_uploader.channel_id.return_value = "UC-this-install"
    # conftest.mock_file_system autouse-patches os.makedirs to a no-op, so the
    # concat task's makedirs(output_dir, exist_ok=True) silently does nothing —
    # create the highlights dir explicitly so file writes work.
    (tmp_path / "highlights").mkdir(parents=True, exist_ok=True)
    return HighlightReelProcessor(
        storage_path=str(tmp_path),
        config=_make_config(),
        work=work,
        youtube_uploader=youtube_uploader,
    )


def _stage_recording(
    storage_path: Path,
    group_dir: str,
    *,
    processed: bool = True,
    raw: bool = True,
    combined: bool = True,
    rendered: bool = True,
) -> Path:
    """Stage a recording dir the way the pipeline leaves it: match info, the
    untrimmed ``combined.mp4`` at the top, the trimmed full-field
    ``<slug>-raw.mp4`` at the exact path the match info names, the broadcast
    ``<slug>.mp4`` beside it, and a group status saying whether the render
    has finished. Returns the broadcast path (the file reels should use)."""
    import json

    from video_grouper.models import MatchInfo
    from video_grouper.utils.paths import get_trimmed_video_path

    target = storage_path / group_dir
    target.mkdir(parents=True, exist_ok=True)
    (target / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Core Loop\nopponent_team_name = Rivals\n"
        "location = home\nstart_time_offset = 00:05:00\n"
    )
    info = MatchInfo.from_file(str(target / "match_info.ini"))
    raw_path = Path(get_trimmed_video_path(str(target), info, str(storage_path)))
    # conftest's autouse fixture mocks os.makedirs; create the game dir here.
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if combined:
        (target / "combined.mp4").write_bytes(b"\x00" * 16)
    if raw:
        raw_path.write_bytes(b"\x00" * 16)
    broadcast = raw_path.with_name(raw_path.name[: -len("-raw.mp4")] + ".mp4")
    if processed:
        broadcast.write_bytes(b"\x00" * 16)  # written after the raw: current
    status = "pipeline_complete" if processed and rendered else "trimmed"
    (target / "state.json").write_text(json.dumps({"status": status, "files": {}}))
    return broadcast


def _make_clip(idx: int, group_dir: str, start: int = 10, end: int = 20):
    """A minimal game clip, shaped like a manual reel's details clips."""
    return {
        "id": f"clip-{idx}",
        "game_video_id": "game-video-1",
        "start_time": start,
        "end_time": end,
        "title": f"Clip {idx}",
        "recording_group_dir": group_dir,
        "camera_id": "cam-xyz",
    }


def _make_moment_clip(
    idx: int, group_dir: str | None, start: float = 110.5, end: float = 140.5
):
    """A minimal moment clip, shaped like a moment_tagger reel's details clips.

    Moment clips use float clip_start_offset/clip_end_offset (absolute
    offsets into the source combined.mp4) instead of int start_time/end_time.
    """
    return {
        "id": f"mclip-{idx}",
        "moment_tag_id": f"tag-{idx}",
        "game_session_id": "gs-1",
        "clip_start_offset": start,
        "clip_end_offset": end,
        "clip_duration": end - start,
        "status": "ready",
        "recording_group_dir": group_dir,
        "sequence_order": idx,
    }


@pytest.fixture
def stub_combine_videos():
    """Stub combine_videos to write a fake output and return True.

    Asserts the first arg is a list — guards against regressions to the
    pre-5328233 bug where the task passed a concat-file-list path string.
    """

    async def _fake_combine(file_paths, output_path: str) -> bool:
        assert isinstance(file_paths, list), (
            f"combine_videos expects list[str], got {type(file_paths).__name__}"
        )
        assert all(isinstance(p, str) for p in file_paths), (
            "combine_videos list items must be paths"
        )
        with open(output_path, "wb") as fh:
            fh.write(b"\x00" * 32)
        return True

    with patch(
        "video_grouper.task_processors.tasks.clips.highlight_compilation_task.combine_videos",
        side_effect=_fake_combine,
    ) as p:
        yield p


@pytest.fixture
def stub_trim_video():
    """Stub trim_video to write a fake output and return True."""

    async def _fake_trim(src: str, dst: str, start: str, duration: str) -> bool:
        with open(dst, "wb") as fh:
            fh.write(b"\x00" * 16)
        return True

    with patch(
        "video_grouper.task_processors.highlight_reel_processor.trim_video",
        side_effect=_fake_trim,
    ) as p:
        yield p


async def _bad_combine(file_list_path: str, output_path: str) -> bool:
    return False


@pytest.mark.asyncio
async def test_happy_path_renders_uploads_and_reports(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """Two clips → details → claim → trim each → concat → upload → complete."""
    _stage_recording(tmp_path, "game-A")

    reel = {
        "id": "reel-1",
        "title": "Best of Westside",
        "player_name": "Alice",
        "status": "pending",
    }
    work = _work(
        {
            "reel-1": [
                _make_clip(0, "game-A", start=10, end=20),
                _make_clip(1, "game-A", start=30, end=45),
            ]
        }
    )
    processor = _make_processor(tmp_path, work=work)

    await _drain(processor, reel)
    # Let the spawned task finish.
    await asyncio.sleep(0)

    assert [c.verb for c in work.calls if c.verb != "progress"] == [
        "details",
        "claim",
        "details",  # again: the clips may have changed before the claim
        "latest",
        "complete",
    ]
    assert {(c.kind, c.id) for c in work.calls} == {(HIGHLIGHT_REEL, "reel-1")}
    (result,) = _only(work, "complete")
    assert result["youtube_video_id"] == "YT_REEL_123"
    assert result["file_path"].endswith(".mp4")
    assert work.called("fail") == []
    # Final concat file exists; per-clip tmpdir is cleaned up.
    assert os.path.isfile(result["file_path"])


@pytest.mark.asyncio
async def test_source_missing_locally_does_not_claim(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """When a clip's recording_group_dir doesn't resolve, the reel stays pending."""
    # game-A is staged but the second clip points at game-B which is NOT staged.
    _stage_recording(tmp_path, "game-A")

    reel = {"id": "reel-2", "title": "Mixed sources", "status": "pending"}
    work = _work({"reel-2": [_make_clip(0, "game-A"), _make_clip(1, "game-B")]})
    processor = _make_processor(tmp_path, work=work)

    await _drain(processor, reel)
    await asyncio.sleep(0)

    assert work.called("claim") == []
    assert work.called("complete") == []
    assert work.called("fail") == []


@pytest.mark.asyncio
async def test_render_failure_marks_reel_failed(tmp_path, stub_trim_video):
    """When combine_videos returns False, the reel is failed with an error message."""
    _stage_recording(tmp_path, "game-A")

    reel = {"id": "reel-3", "title": "Render flop", "status": "pending"}
    work = _work({"reel-3": [_make_clip(0, "game-A")]})
    processor = _make_processor(tmp_path, work=work)

    with patch(
        "video_grouper.task_processors.tasks.clips.highlight_compilation_task.combine_videos",
        side_effect=_bad_combine,
    ):
        await _drain(processor, reel)
        await asyncio.sleep(0)

    assert len(work.called("claim")) == 1
    assert work.called("complete") == []
    (err,) = _only(work, "fail")
    assert "combine_videos failed" in err


@pytest.mark.asyncio
async def test_upload_failure_marks_reel_failed(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """When YouTubeUploader.upload_video raises, the reel is failed."""
    _stage_recording(tmp_path, "game-A")

    reel = {"id": "reel-4", "title": "Upload flop", "status": "pending"}
    work = _work({"reel-4": [_make_clip(0, "game-A")]})
    youtube_uploader = MagicMock()
    youtube_uploader.upload_video = MagicMock(
        side_effect=RuntimeError("YT 403: quota exceeded")
    )
    processor = _make_processor(tmp_path, work=work, youtube_uploader=youtube_uploader)

    await _drain(processor, reel)
    await asyncio.sleep(0)

    assert len(work.called("claim")) == 1
    assert work.called("complete") == []
    (err,) = _only(work, "fail")
    assert "quota exceeded" in err


@pytest.mark.asyncio
async def test_failure_report_error_is_logged_not_raised(tmp_path, stub_trim_video):
    """A fail report that itself errors is logged; process_item doesn't raise."""
    _stage_recording(tmp_path, "game-A")

    reel = {"id": "reel-4b", "title": "Double flop", "status": "pending"}
    work = _work(
        {"reel-4b": [_make_clip(0, "game-A")]},
        errors={"fail": RuntimeError("502")},
    )
    processor = _make_processor(tmp_path, work=work)

    with patch(
        "video_grouper.task_processors.tasks.clips.highlight_compilation_task.combine_videos",
        side_effect=_bad_combine,
    ):
        await _drain(processor, reel)

    assert len(work.called("fail")) == 1


@pytest.mark.asyncio
async def test_add_work_dedups_on_ttt_id(tmp_path):
    """``add_work`` keys dedup on ``ttt_id`` so the same reel queued
    twice only produces one queue entry."""
    processor = _make_processor(tmp_path)
    await processor.add_work(
        HighlightReelTask(ttt_id="reel-5", payload={"id": "reel-5"})
    )
    await processor.add_work(
        HighlightReelTask(ttt_id="reel-5", payload={"id": "reel-5"})
    )
    assert processor._queue.qsize() == 1


# Note: poll-side concerns (auth gate, camera_id propagation) moved to the
# work poller and the TTT work source — see test_ttt_poller.py and
# tests/integrations/work/test_ttt_work_source.py.


@pytest.mark.asyncio
async def test_refuses_without_youtube_uploader(tmp_path):
    """When youtube_uploader is None, processor refuses to process — no upload
    destination — and touches nothing on the work source."""
    work = _work({"reel-6": [_make_clip(0, "game-A")]})
    processor = _make_processor(tmp_path, work=work)
    # Manually set to None — _make_processor's default would supply a mock.
    processor.youtube_uploader = None

    with pytest.raises(RuntimeError, match="youtube_uploader"):
        await _drain(processor, {"id": "reel-6"})

    assert work.calls == []


@pytest.mark.asyncio
async def test_progress_emitted_per_stage(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """Happy path: TTT takes a report from the claim before each trim, before the join and
    before the upload (each one checks the claim and renews the lease)."""
    _stage_recording(tmp_path, "game-A")

    reel = {
        "id": "reel-prog",
        "title": "Progress",
        "player_name": "P",
        "status": "pending",
    }
    work = _work(
        {
            "reel-prog": [
                _make_clip(0, "game-A"),
                _make_clip(1, "game-A"),
                _make_clip(2, "game-A"),
            ]
        }
    )
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, reel)
    await asyncio.sleep(0)

    # (uploading 0% only, since the mocked upload_video doesn't call on_progress)
    assert _progress(work) == [
        ("trimming", 0),
        ("trimming", 33),
        ("trimming", 66),
        ("concatenating", 0),
        ("concatenating", 100),
        ("uploading", 0),
    ]
    # Final transition is from update to complete, no further progress emits required.
    assert len(work.called("complete")) == 1


class _ProgressFails(FakeWorkSource):
    """Progress reports for the given stages raise ``error``; the rest go through."""

    def __init__(self, stages, error, **kw):
        super().__init__(**kw)
        self._failing, self._error = set(stages), error

    async def progress(self, item, step, pct=None, detail=None):
        await super().progress(item, step, pct, detail)
        if step in self._failing:
            raise self._error


class _Refused(Exception):
    status_code = 409


def _progress_fails(clips, stages, error):
    return _ProgressFails(
        stages, error, details={rid: {"clips": c} for rid, c in clips.items()}
    )


@pytest.mark.asyncio
async def test_a_claim_check_that_fails_during_the_cut_stops_it_until_later(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """Each trim and the join start only once TTT took a report from the claim. A check that
    fails (the claim may still be ours) stops the run without failing the reel: it is tried
    again later."""
    _stage_recording(tmp_path, "game-A")

    reel = {"id": "reel-prog-err", "title": "Progress errors", "status": "pending"}
    work = _progress_fails(
        {"reel-prog-err": [_make_clip(0, "game-A")]},
        ("trimming",),
        RuntimeError("PATCH 500"),
    )
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, reel)

    stub_trim_video.assert_not_called()
    processor.youtube_uploader.upload_video.assert_not_called()
    assert work.called("complete") == [] and work.called("fail") == []
    assert "reel-prog-err" in processor._not_before
    assert "reel-prog-err" in processor.unsettled_reels()


@pytest.mark.asyncio
async def test_a_refusal_before_the_join_stops_the_cut(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """A 409 before the join: nothing more is cut, uploaded or reported."""
    _stage_recording(tmp_path, "game-A")
    reel = {"id": "reel-join", "title": "Join", "status": "pending"}
    work = _progress_fails(
        {"reel-join": [_make_clip(0, "game-A")]}, ("concatenating",), _Refused()
    )
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, reel)

    stub_combine_videos.assert_not_called()
    processor.youtube_uploader.upload_video.assert_not_called()
    assert work.called("complete") == [] and work.called("fail") == []


@pytest.mark.asyncio
async def test_a_claim_check_that_fails_before_the_upload_uploads_nothing(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """the run may have lost its claim; uploading on a guess races the install that holds it.
    It stops without failing the reel (the claim may still be ours) and is tried later."""
    _stage_recording(tmp_path, "game-A")
    reel = {"id": "reel-check-err", "title": "Check fails", "status": "pending"}
    work = _progress_fails(
        {"reel-check-err": [_make_clip(0, "game-A")]},
        ("uploading",),
        RuntimeError("PATCH 500"),
    )
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, reel)

    processor.youtube_uploader.upload_video.assert_not_called()
    assert work.called("complete") == []
    assert work.called("fail") == []
    assert "reel-check-err" in processor._not_before


@pytest.mark.asyncio
async def test_a_render_whose_progress_ttt_refused_never_uploads(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """A 409 on any progress report means the claim ended (it lapsed and another run holds
    the reel): the cut is kept, nothing is uploaded, and no result is reported."""
    _stage_recording(tmp_path, "game-A")
    reel = {"id": "reel-refused", "title": "Refused", "status": "pending"}
    work = _progress_fails(
        {"reel-refused": [_make_clip(0, "game-A")]}, ("trimming",), _Refused("409")
    )
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, reel)

    processor.youtube_uploader.upload_video.assert_not_called()
    assert work.called("complete") == [] and work.called("fail") == []
    stub_combine_videos.assert_not_called()  # the cut stopped at the refusal
    assert processor.unsettled_reels() == set()


@pytest.mark.asyncio
async def test_progress_not_emitted_when_source_missing(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """When a clip's source isn't local, no progress updates are emitted
    (the reel is skipped before claiming)."""
    _stage_recording(tmp_path, "game-A")

    reel = {"id": "reel-skip-prog", "title": "Skipped", "status": "pending"}
    work = _work({"reel-skip-prog": [_make_clip(0, "game-A"), _make_clip(1, "game-Z")]})
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, reel)
    await asyncio.sleep(0)

    assert work.called("claim") == []
    assert work.called("progress") == []


@pytest.mark.asyncio
async def test_upload_returns_none_marks_reel_failed(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """`upload_video` returns None when the YT API errors internally (HttpError,
    auth refresh failure, etc.). The processor must NOT mark the reel ready
    with a null youtube_video_id — it must fail the reel.
    """
    _stage_recording(tmp_path, "game-A")

    reel = {"id": "reel-yt-none", "title": "Upload returns None", "status": "pending"}
    work = _work({"reel-yt-none": [_make_clip(0, "game-A")]})
    yt = MagicMock()
    yt.upload_video = MagicMock(return_value=None)

    processor = _make_processor(tmp_path, work=work, youtube_uploader=yt)
    await _drain(processor, reel)
    await asyncio.sleep(0)

    assert len(work.called("claim")) == 1
    assert work.called("complete") == []
    (err,) = _only(work, "fail")
    assert "no video id" in err


@pytest.mark.asyncio
async def test_every_chunk_is_reported_before_the_next_is_sent(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """Each chunk is sent only after TTT took a report for the one before (no throttle): the
    claim is confirmed at every step of the upload."""
    _stage_recording(tmp_path, "game-A")
    reel = {"id": "reel-chunks", "title": "Chunks", "status": "pending"}
    work = _work({"reel-chunks": [_make_clip(0, "game-A")]})
    seen_before_next: list[list] = []

    def fake_upload(
        video_path,
        title,
        description,
        tags,
        privacy,
        playlist,
        on_progress,
        on_video_id=None,
        **_session,
    ):
        for pct in (1, 4, 5, 10, 12, 50, 100):
            _session["before_chunk"](pct)
            seen_before_next.append(
                [p for stage, p in _progress(work) if stage == "uploading"]
            )
        return "YT_CHUNKS_OK"

    yt = MagicMock()
    yt.upload_video = MagicMock(side_effect=fake_upload)
    processor = _make_processor(tmp_path, work=work, youtube_uploader=yt)
    await _drain(processor, reel)

    assert [p for stage, p in _progress(work) if stage == "uploading"] == [
        0,
        1,
        4,
        5,
        10,
        12,
        50,
        100,
    ]
    # Each report had landed before on_progress returned (before the next chunk).
    assert [seen[-1] for seen in seen_before_next] == [1, 4, 5, 10, 12, 50, 100]
    assert len(work.called("complete")) == 1


@pytest.mark.asyncio
async def test_a_chunk_report_that_keeps_failing_stops_the_upload_to_resume_later(
    tmp_path, stub_trim_video, stub_combine_videos
):
    _stage_recording(tmp_path, "game-A")
    reel = {"id": "reel-nochk", "title": "No check", "status": "pending"}

    class _UploadReportsFail(FakeWorkSource):
        async def progress(self, item, step, pct=None, detail=None):
            await super().progress(item, step, pct, detail)
            if step == "uploading" and pct:
                raise RuntimeError("PATCH 502")

    work = _UploadReportsFail(
        details={"reel-nochk": {"clips": [_make_clip(0, "game-A")]}}
    )
    sent: list[int] = []

    def fake_upload(
        video_path,
        title,
        description,
        tags,
        privacy,
        playlist,
        on_progress,
        on_video_id=None,
        **_session,
    ):
        for pct in (10, 20, 30):
            _session["before_chunk"](pct)
            sent.append(pct)
        return "YT_NEVER"

    yt = MagicMock()
    yt.upload_video = MagicMock(side_effect=fake_upload)
    processor = _make_processor(tmp_path, work=work, youtube_uploader=yt)
    processor.CHUNK_REPORT_RETRY_SECONDS = 0
    await _drain(processor, reel)

    assert sent == []  # the first chunk's report never landed: no second chunk
    assert work.called("complete") == [] and work.called("fail") == []
    assert "reel-nochk" in processor._not_before


@pytest.mark.asyncio
async def test_the_lease_is_renewed_while_a_slow_chunk_is_in_flight(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """A chunk on a slow line can take minutes: a heartbeat renews the lease meanwhile, and a
    refusal it gets stops the upload before the next chunk."""
    import threading

    _stage_recording(tmp_path, "game-A")
    reel = {"id": "reel-slow", "title": "Slow", "status": "pending"}

    class _RefusesAfterTwoBeats(FakeWorkSource):
        beats = 0

        async def progress(self, item, step, pct=None, detail=None):
            await super().progress(item, step, pct, detail)
            if step == "uploading" and pct == 0:
                type(self).beats += 1
                if type(self).beats > 3:
                    raise _Refused()

    work = _RefusesAfterTwoBeats(
        details={"reel-slow": {"clips": [_make_clip(0, "game-A")]}}
    )
    sent: list[int] = []
    released = threading.Event()

    def fake_upload(
        video_path,
        title,
        description,
        tags,
        privacy,
        playlist,
        on_progress,
        on_video_id=None,
        **_session,
    ):
        released.wait(5)  # one slow chunk
        _session["before_chunk"](40)
        sent.append(40)
        _session["before_chunk"](80)
        sent.append(80)
        return "YT_LATE"

    yt = MagicMock()
    yt.upload_video = MagicMock(side_effect=fake_upload)
    processor = _make_processor(tmp_path, work=work, youtube_uploader=yt)
    processor.HEARTBEAT_SECONDS = 0.05

    async def _release_after_beats():
        # At most 3 s: without a heartbeat the chunk "finishes" unrenewed and the test fails.
        for _ in range(150):
            if _RefusesAfterTwoBeats.beats > 3:
                break
            await asyncio.sleep(0.02)
        released.set()

    releaser = asyncio.create_task(_release_after_beats())
    await _drain(processor, reel)
    await releaser

    beats = [p for stage, p in _progress(work) if stage == "uploading" and p == 0]
    assert len(beats) >= 3  # renewed while the chunk was in flight
    assert sent == []  # refused meanwhile: the next chunk is never sent
    assert work.called("complete") == [] and work.called("fail") == []


@pytest.mark.asyncio
async def test_skip_reports_blocker_once_per_session(tmp_path):
    """When a clip's source is missing, ``blocked`` is reported exactly once per
    session even if the same reel is processed again."""
    # game-A is present; game-B is NOT staged → reel skips on clip 1.
    _stage_recording(tmp_path, "game-A")

    reel = {"id": "reel-blocker", "title": "Missing source", "status": "pending"}
    work = _work({"reel-blocker": [_make_clip(0, "game-A"), _make_clip(1, "game-B")]})
    processor = _make_processor(tmp_path, work=work)

    # First pass — reel-blocker is new, should report blocked once.
    await _drain(processor, reel)
    await asyncio.sleep(0)

    # Second pass — same reel still pending, already in _already_skipped.
    await _drain(processor, reel)
    await asyncio.sleep(0)

    assert work.called("claim") == []
    (call,) = work.called("blocked")
    assert call.id == "reel-blocker"
    assert "game-B" in call.args[0]


@pytest.mark.asyncio
async def test_claim_lost_skips_rendering(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """When claim returns None (another camera-manager has the reel), the
    processor must not render, upload, complete or fail it."""
    _stage_recording(tmp_path, "game-A")

    reel = {"id": "reel-409", "title": "Already claimed", "status": "pending"}
    work = _work(
        {"reel-409": [_make_clip(0, "game-A")]},
        # Simulate a lost race — another camera-manager already claimed the reel.
        claims={"reel-409": None},
    )
    yt = MagicMock()
    yt.upload_video = MagicMock(return_value="YT_SHOULD_NOT_BE_CALLED")

    processor = _make_processor(tmp_path, work=work, youtube_uploader=yt)
    await _drain(processor, reel)
    await asyncio.sleep(0)

    assert [c.id for c in work.called("claim")] == ["reel-409"]
    yt.upload_video.assert_not_called()
    assert work.called("complete") == []
    assert work.called("fail") == []
    stub_trim_video.assert_not_called()


class _ClipsChangeAtClaim(FakeWorkSource):
    """``details`` answers ``after`` once the reel is claimed (an exception is raised)."""

    def __init__(self, reel_id: str, before: list[dict], after):
        super().__init__(details={reel_id: {"clips": before}})
        self._after = after

    async def claim(self, item):
        claimed = await super().claim(item)
        if isinstance(self._after, Exception):
            self.errors["details"] = self._after
        else:
            self.details_by_id[item.id] = {"clips": self._after}
        return claimed


@pytest.mark.asyncio
async def test_a_clip_that_left_the_reel_before_the_claim_is_not_in_the_video(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """A tag moved to another player between the fetch and the claim: its clip isn't cut."""
    _stage_recording(tmp_path, "game-A")
    stays = _make_moment_clip(0, "game-A", start=100.0, end=110.0)
    moved = _make_moment_clip(1, "game-A", start=200.0, end=220.0)
    work = _ClipsChangeAtClaim("reel-moved", [stays, moved], [stays])
    processor = _make_processor(tmp_path, work=work)
    await _drain(
        processor, {"id": "reel-moved", "title": "Moved", "source": "moment_tagger"}
    )

    assert [c.args[2] for c in stub_trim_video.call_args_list] == ["100.000"]
    assert len(work.called("complete")) == 1


@pytest.mark.asyncio
async def test_clips_that_cannot_be_fetched_after_the_claim_are_tried_again_later(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """Nothing is cut from the clips fetched before the claim, and the reel isn't failed."""
    _stage_recording(tmp_path, "game-A")
    work = _ClipsChangeAtClaim(
        "reel-again", [_make_clip(0, "game-A")], RuntimeError("GET 500")
    )
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, {"id": "reel-again", "title": "Again"})

    stub_trim_video.assert_not_called()
    assert work.called("complete") == [] and work.called("fail") == []
    assert "reel-again" in processor._not_before
    assert "reel-again" in processor.unsettled_reels()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("after", "why"),
    [([], "no clips any more"), ([_make_clip(1, "game-B")], "game-B")],
)
async def test_a_claimed_reel_that_cannot_be_cut_any_more_fails_with_the_reason(
    tmp_path, stub_trim_video, stub_combine_videos, after, why
):
    _stage_recording(tmp_path, "game-A")
    work = _ClipsChangeAtClaim("reel-gone", [_make_clip(0, "game-A")], after)
    await _drain(
        _make_processor(tmp_path, work=work), {"id": "reel-gone", "title": "Gone"}
    )

    stub_trim_video.assert_not_called()
    assert why in _only(work, "fail")[0]


@pytest.mark.asyncio
async def test_idempotent_upload_when_youtube_video_id_present(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """When ``latest`` returns a reel that already has youtube_video_id set
    (a prior run uploaded but the complete report failed), the processor
    must NOT upload again but MUST complete with the existing id."""
    _stage_recording(tmp_path, "game-A")

    reel = {"id": "reel-idem", "title": "Already uploaded", "status": "generating"}
    # The pending reel has no youtube_video_id, but ``latest`` (called just
    # before upload) reveals it was already uploaded.
    reel_with_yt = dict(reel, youtube_video_id="YT_EXISTING_456")
    work = _work(
        {"reel-idem": [_make_clip(0, "game-A")]},
        latest={"reel-idem": reel_with_yt},
    )
    yt = MagicMock()
    yt.upload_video = MagicMock(return_value="YT_NEW_SHOULD_NOT_BE_CALLED")

    processor = _make_processor(tmp_path, work=work, youtube_uploader=yt)
    await _drain(processor, reel)
    await asyncio.sleep(0)

    # Upload must be skipped.
    yt.upload_video.assert_not_called()
    # complete must carry the EXISTING youtube_video_id.
    (result,) = _only(work, "complete")
    assert result["youtube_video_id"] == "YT_EXISTING_456"
    assert result["file_path"].endswith(".mp4")
    assert work.called("fail") == []


@pytest.mark.asyncio
async def test_rerender_uploads_a_new_cut_instead_of_reusing_the_old_video(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """A re-render: the claim says ``upload_new_video`` and the reel still carries its
    previous video. That id is the old cut, not this run's upload, so the processor uploads
    the new cut and reports the new id."""
    _stage_recording(tmp_path, "game-A")

    reel = {"id": "reel-rerender", "title": "New moments", "status": "pending"}
    claimed = dict(
        reel, status="generating", youtube_video_id="YT_OLD_CUT", upload_new_video=True
    )
    work = _work(
        {"reel-rerender": [_make_clip(0, "game-A")]},
        claims={"reel-rerender": claimed},
        latest={"reel-rerender": dict(claimed)},
    )
    yt = MagicMock()
    yt.upload_video = MagicMock(return_value="YT_NEW_CUT")

    processor = _make_processor(tmp_path, work=work, youtube_uploader=yt)
    await _drain(processor, reel)
    await asyncio.sleep(0)

    yt.upload_video.assert_called_once()
    (result,) = _only(work, "complete")
    assert result["youtube_video_id"] == "YT_NEW_CUT"
    assert work.called("fail") == []


@pytest.mark.asyncio
async def test_rerender_retry_reuses_its_own_earlier_upload(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """A re-render whose earlier attempt uploaded the new cut but failed to report it: the
    reel now carries that new id (different from the one at claim time), which is this
    render's upload, so it is reused rather than uploaded twice."""
    _stage_recording(tmp_path, "game-A")

    reel = {"id": "reel-retry", "title": "New moments", "status": "pending"}
    claimed = dict(
        reel, status="generating", youtube_video_id="YT_OLD_CUT", upload_new_video=True
    )
    work = _work(
        {"reel-retry": [_make_clip(0, "game-A")]},
        claims={"reel-retry": claimed},
        latest={"reel-retry": dict(claimed, youtube_video_id="YT_NEW_CUT_EARLIER")},
    )
    yt = MagicMock()
    yt.upload_video = MagicMock(return_value="YT_SHOULD_NOT_UPLOAD")

    processor = _make_processor(tmp_path, work=work, youtube_uploader=yt)
    await _drain(processor, reel)
    await asyncio.sleep(0)

    yt.upload_video.assert_not_called()
    (result,) = _only(work, "complete")
    assert result["youtube_video_id"] == "YT_NEW_CUT_EARLIER"


@pytest.mark.asyncio
async def test_without_the_rerender_flag_an_existing_video_is_reused_as_before(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """A server that sends no ``upload_new_video``: the existing id is reused, as before."""
    _stage_recording(tmp_path, "game-A")

    reel = {"id": "reel-legacy", "title": "Legacy server", "status": "pending"}
    claimed = dict(reel, status="generating", youtube_video_id="YT_EXISTING")
    work = _work(
        {"reel-legacy": [_make_clip(0, "game-A")]},
        claims={"reel-legacy": claimed},
        latest={"reel-legacy": dict(claimed)},
    )
    yt = MagicMock()
    yt.upload_video = MagicMock(return_value="YT_SHOULD_NOT_UPLOAD")

    processor = _make_processor(tmp_path, work=work, youtube_uploader=yt)
    await _drain(processor, reel)
    await asyncio.sleep(0)

    yt.upload_video.assert_not_called()
    (result,) = _only(work, "complete")
    assert result["youtube_video_id"] == "YT_EXISTING"


@pytest.mark.asyncio
async def test_a_failed_lookup_stops_before_the_upload(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """the lookup is how an earlier upload TTT recorded is found; without
    it the run doesn't upload on a guess. It fails, and a Retry or the next run tries again."""
    _stage_recording(tmp_path, "game-A")

    reel = {"id": "reel-latest-err", "title": "Refetch fails", "status": "pending"}
    work = _work(
        {"reel-latest-err": [_make_clip(0, "game-A")]},
        errors={"latest": RuntimeError("GET 500")},
    )
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, reel)

    processor.youtube_uploader.upload_video.assert_not_called()
    assert work.called("complete") == []
    assert len(work.called("fail")) == 1


# ---------------------------------------------------------------------------
# Moment-tagger reel path (source='moment_tagger')
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_moment_reel_happy_path_renders_uploads_and_reports(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """A moment-tagger reel's clips (from ``details``) are trimmed by
    clip_start_offset/clip_end_offset, then claimed → concat → upload →
    complete."""
    _stage_recording(tmp_path, "game-A")

    reel = {
        "id": "reel-m1",
        "title": "Bob's moments",
        "player_name": "Bob",
        "status": "pending",
        "source": "moment_tagger",
    }
    work = _work(
        {
            "reel-m1": [
                _make_moment_clip(0, "game-A", start=110.5, end=140.5),
                _make_moment_clip(1, "game-A", start=200.0, end=220.0),
            ]
        }
    )
    processor = _make_processor(tmp_path, work=work)

    await _drain(processor, reel)
    await asyncio.sleep(0)

    assert {c.id for c in work.called("details")} == {"reel-m1"}
    assert [c.id for c in work.called("claim")] == ["reel-m1"]
    (result,) = _only(work, "complete")
    assert result["youtube_video_id"] == "YT_REEL_123"
    assert result["file_path"].endswith(".mp4")
    assert work.called("fail") == []


@pytest.mark.asyncio
async def test_moment_reel_uses_clip_offsets_for_trim(tmp_path, stub_combine_videos):
    """Verify trim_video is called with float clip_start_offset/clip_end_offset
    (not start_time/end_time) — and that sub-second precision survives."""
    _stage_recording(tmp_path, "game-A")

    reel = {
        "id": "reel-m-trim",
        "title": "Trim args",
        "status": "pending",
        "source": "moment_tagger",
    }
    # Pick offsets with sub-second precision to make sure formatting preserves them.
    work = _work(
        {"reel-m-trim": [_make_moment_clip(0, "game-A", start=110.123, end=140.456)]}
    )

    captured: list[tuple[str, str, str, str]] = []

    async def _capture_trim(src: str, dst: str, start: str, duration: str) -> bool:
        captured.append((src, dst, start, duration))
        with open(dst, "wb") as fh:
            fh.write(b"\x00" * 16)
        return True

    with patch(
        "video_grouper.task_processors.highlight_reel_processor.trim_video",
        side_effect=_capture_trim,
    ):
        processor = _make_processor(tmp_path, work=work)
        await _drain(processor, reel)
        await asyncio.sleep(0)

    assert len(captured) == 1
    _src, _dst, start_str, duration_str = captured[0]
    # 110.123 formatted to 3 decimals.
    assert start_str == "110.123"
    # duration = 140.456 - 110.123 = 30.333
    assert duration_str == "30.333"
    assert work.called("fail") == []


@pytest.mark.asyncio
async def test_moment_reel_missing_offsets_fails_the_reel(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """A moment clip without offsets can't be trimmed: the claimed reel fails."""
    _stage_recording(tmp_path, "game-A")

    clip = _make_moment_clip(0, "game-A")
    clip["clip_start_offset"] = None
    reel = {"id": "reel-m-bad", "title": "No offsets", "source": "moment_tagger"}
    work = _work({"reel-m-bad": [clip]})
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, reel)

    (err,) = _only(work, "fail")
    assert "clip_start_offset" in err


@pytest.mark.asyncio
async def test_moment_reel_source_missing_locally_does_not_claim(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """When a moment_clip's recording_group_dir doesn't resolve, the reel
    stays pending — no claim, no fail, but ``blocked`` fires once."""
    _stage_recording(tmp_path, "game-A")

    reel = {
        "id": "reel-m-skip",
        "title": "Missing source",
        "status": "pending",
        "source": "moment_tagger",
    }
    work = _work(
        {
            "reel-m-skip": [
                _make_moment_clip(0, "game-A"),
                _make_moment_clip(1, "game-Z"),  # not staged
            ]
        }
    )
    processor = _make_processor(tmp_path, work=work)

    await _drain(processor, reel)
    await asyncio.sleep(0)

    assert work.called("claim") == []
    assert work.called("complete") == []
    assert work.called("fail") == []
    (reason, _detail) = _only(work, "blocked")
    assert "game-Z" in reason


@pytest.mark.asyncio
async def test_moment_reel_recording_group_dir_none_does_not_claim(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """When a moment_clip has recording_group_dir=None (game_session has no
    recording_group_dir), the reel skips without claim/fail and reports
    ``blocked`` explaining the None value."""
    _stage_recording(tmp_path, "game-A")

    reel = {
        "id": "reel-m-none",
        "title": "Null rgd",
        "status": "pending",
        "source": "moment_tagger",
    }
    work = _work({"reel-m-none": [_make_moment_clip(0, None)]})
    processor = _make_processor(tmp_path, work=work)

    await _drain(processor, reel)
    await asyncio.sleep(0)

    assert work.called("claim") == []
    assert work.called("fail") == []
    # The "None" branch produces a distinct reason string.
    (reason, _detail) = _only(work, "blocked")
    assert "is None" in reason


@pytest.mark.asyncio
async def test_combined_missing_reports_blocked(tmp_path, stub_trim_video):
    """The group dir exists but has no combined.mp4: blocked, not claimed."""
    (tmp_path / "game-A").mkdir()

    reel = {"id": "reel-no-combined", "title": "No combined"}
    work = _work({"reel-no-combined": [_make_clip(0, "game-A")]})
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, reel)

    assert work.called("claim") == []
    (reason, _detail) = _only(work, "blocked")
    assert "no trimmed game video" in reason


@pytest.mark.asyncio
async def test_moment_reel_render_failure_marks_reel_failed(tmp_path, stub_trim_video):
    """When combine_videos returns False for a moment reel, the reel is
    failed with an error message — same as the game-clip path."""
    _stage_recording(tmp_path, "game-A")

    reel = {
        "id": "reel-m-flop",
        "title": "Concat flop",
        "status": "pending",
        "source": "moment_tagger",
    }
    work = _work({"reel-m-flop": [_make_moment_clip(0, "game-A")]})
    processor = _make_processor(tmp_path, work=work)

    with patch(
        "video_grouper.task_processors.tasks.clips.highlight_compilation_task.combine_videos",
        side_effect=_bad_combine,
    ):
        await _drain(processor, reel)
        await asyncio.sleep(0)

    assert len(work.called("claim")) == 1
    assert work.called("complete") == []
    (err,) = _only(work, "fail")
    assert "combine_videos failed" in err


@pytest.mark.asyncio
async def test_routing_mixed_sources_in_one_pass(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """A 'manual' reel AND a 'moment_tagger' reel each render from their own
    clip shape (start_time/end_time vs clip_start_offset/clip_end_offset)."""
    _stage_recording(tmp_path, "game-A")

    manual_reel = {
        "id": "reel-manual",
        "title": "Manual",
        "status": "pending",
        # Omitting source defaults to manual.
    }
    moment_reel = {
        "id": "reel-moment",
        "title": "Auto",
        "status": "pending",
        "source": "moment_tagger",
    }
    work = _work(
        {
            "reel-manual": [_make_clip(0, "game-A", start=10, end=20)],
            "reel-moment": [_make_moment_clip(0, "game-A", start=110.5, end=140.5)],
        }
    )
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, manual_reel, moment_reel)
    await asyncio.sleep(0)

    assert [c.id for c in work.called("details")] == [
        "reel-manual",
        "reel-manual",
        "reel-moment",
        "reel-moment",
    ]
    trims = [(c.args[2], c.args[3]) for c in stub_trim_video.call_args_list]
    assert trims == [("10.000", "10.000"), ("110.500", "30.000")]
    # Both reels were claimed and completed (no fails).
    assert len(work.called("claim")) == 2
    assert len(work.called("complete")) == 2
    assert work.called("fail") == []


@pytest.mark.asyncio
async def test_moment_reel_empty_clips_skips_without_claim(tmp_path):
    """A moment-tagger reel with zero linked clips logs + returns without
    claiming or failing — same shape as the empty game-clip path."""
    reel = {
        "id": "reel-m-empty",
        "title": "Empty",
        "status": "pending",
        "source": "moment_tagger",
    }
    work = _work({"reel-m-empty": []})
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, reel)
    await asyncio.sleep(0)

    assert len(work.called("details")) == 1
    assert work.called("claim") == []
    assert work.called("fail") == []


@pytest.mark.asyncio
async def test_details_error_skips_without_claim(tmp_path):
    """If the clips can't be fetched, the reel is left alone (no claim/fail)."""
    work = FakeWorkSource(errors={"details": RuntimeError("GET 500")})
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, {"id": "reel-fetch-err", "title": "x"})

    assert [c.verb for c in work.calls] == ["details"]


# ---------------------------------------------------------------------------
# Which video a reel clip is cut from (decided 2026-11-26: the broadcast view;
# code review of #150, 2026-11-27)
# ---------------------------------------------------------------------------


def test_reel_source_prefers_the_broadcast_video(tmp_path):
    from video_grouper.task_processors.highlight_reel_processor import reel_source_for

    broadcast = _stage_recording(tmp_path, "game-A")
    clip = _make_moment_clip(0, "game-A")
    assert reel_source_for(str(tmp_path / "game-A"), clip) == str(broadcast)


def test_reel_source_falls_back_to_the_trimmed_full_field_video(tmp_path):
    from video_grouper.task_processors.highlight_reel_processor import reel_source_for

    _stage_recording(tmp_path, "game-A", processed=False)
    src = reel_source_for(str(tmp_path / "game-A"), _make_moment_clip(0, "game-A"))
    assert src is not None and src.endswith("-raw.mp4")


def test_full_field_game_clips_are_cut_from_the_full_field_video(tmp_path):
    from video_grouper.task_processors.highlight_reel_processor import reel_source_for

    _stage_recording(tmp_path, "game-A")
    clip = {**_make_clip(0, "game-A"), "video_type": "full"}
    src = reel_source_for(str(tmp_path / "game-A"), clip)
    assert src is not None and src.endswith("-raw.mp4")


def test_combined_mp4_alone_is_never_used(tmp_path):
    # combined.mp4 is untrimmed: clip offsets are on the trimmed timeline, so
    # cutting from it would land early by the trimmed-off pre-game footage.
    from video_grouper.task_processors.highlight_reel_processor import reel_source_for

    _stage_recording(tmp_path, "game-A", processed=False, raw=False)
    clip = _make_moment_clip(0, "game-A")
    assert reel_source_for(str(tmp_path / "game-A"), clip) is None


def test_a_broadcast_still_rendering_is_not_used(tmp_path):
    # The render (and AutoCam) write <slug>.mp4 in place for the whole render.
    from video_grouper.task_processors.highlight_reel_processor import reel_source_for

    _stage_recording(tmp_path, "game-A", rendered=False)
    src = reel_source_for(str(tmp_path / "game-A"), _make_moment_clip(0, "game-A"))
    assert src is not None and src.endswith("-raw.mp4")


def test_a_broadcast_older_than_the_trim_is_not_used(tmp_path):
    # After a re-trim the old broadcast is on the old timeline.
    import os as _os

    from video_grouper.task_processors.highlight_reel_processor import reel_source_for

    broadcast = _stage_recording(tmp_path, "game-A")
    raw = broadcast.with_name(broadcast.name[: -len(".mp4")] + "-raw.mp4")
    st = _os.stat(raw)
    _os.utime(broadcast, (st.st_atime, st.st_mtime - 60))
    src = reel_source_for(str(tmp_path / "game-A"), _make_moment_clip(0, "game-A"))
    assert src == str(raw)


def test_a_leftover_game_subdir_is_never_picked(tmp_path):
    # A team/opponent fix re-trims into a new subdir; the old one stays.
    from video_grouper.task_processors.highlight_reel_processor import reel_source_for

    broadcast = _stage_recording(tmp_path, "game-A")
    stale = tmp_path / "game-A" / "aaa - Core Loop vs Wrong (home)"
    stale.mkdir()
    (stale / "core-loop-wrong-home-raw.mp4").write_bytes(b"0")
    (stale / "core-loop-wrong-home.mp4").write_bytes(b"0")
    src = reel_source_for(str(tmp_path / "game-A"), _make_moment_clip(0, "game-A"))
    assert src == str(broadcast)


def test_raw_video_type_clips_come_from_the_full_field_video(tmp_path):
    from video_grouper.task_processors.highlight_reel_processor import reel_source_for

    _stage_recording(tmp_path, "game-A")
    clip = {**_make_clip(0, "game-A"), "video_type": "raw"}
    src = reel_source_for(str(tmp_path / "game-A"), clip)
    assert src is not None and src.endswith("-raw.mp4")


def test_no_match_info_means_no_source(tmp_path):
    from video_grouper.task_processors.highlight_reel_processor import reel_source_for

    _stage_recording(tmp_path, "game-A")
    (tmp_path / "game-A" / "match_info.ini").unlink()
    assert (
        reel_source_for(str(tmp_path / "game-A"), _make_moment_clip(0, "game-A"))
        is None
    )


# ---------------------------------------------------------------------------
# Resuming a render that stopped part-way
# ---------------------------------------------------------------------------


def _receipt(tmp_path, reel_id="reel-r"):
    import json

    from video_grouper.task_processors.highlight_reel_processor import _shared

    path = tmp_path / "highlights" / "receipts" / f"{reel_id}.json"
    return json.loads(_shared(path.read_text)) if path.exists() else None


REEL_CREATED = "2026-12-01T09:30:00+00:00"


def _resume_reel():
    return {
        "id": "reel-r",
        "title": "Resume me",
        "status": "generating",
        "created_at": REEL_CREATED,
    }


@pytest.mark.asyncio
async def test_an_upload_ttt_never_heard_about_is_reported_not_repeated(
    tmp_path, stub_trim_video, stub_combine_videos
):
    _stage_recording(tmp_path, "game-A")
    clips = {"reel-r": [_make_clip(0, "game-A")]}
    # The run uploads, then stops before TTT hears (the report fails).
    first = _work(clips, errors={"complete": RuntimeError("TTT unreachable")})
    uploader = MagicMock()
    uploader.upload_video = MagicMock(return_value="YT_FIRST")
    await _drain(
        _make_processor(tmp_path, work=first, youtube_uploader=uploader), _resume_reel()
    )
    assert _receipt(tmp_path)["youtube_video_id"] == "YT_FIRST"

    # The next run (after a restart) reports that upload; nothing is cut or uploaded again.
    trims = stub_trim_video.call_count
    second = _work(clips)
    uploader.upload_video.reset_mock()
    await _drain(
        _make_processor(tmp_path, work=second, youtube_uploader=uploader),
        _resume_reel(),
    )
    uploader.upload_video.assert_not_called()
    assert stub_trim_video.call_count == trims
    (result,) = _only(second, "complete")
    assert result["youtube_video_id"] == "YT_FIRST"
    assert _receipt(tmp_path)["acknowledged_at"]  # TTT has it: kept only to age out


@pytest.mark.asyncio
async def test_a_cut_already_made_is_uploaded_not_cut_again(
    tmp_path, stub_trim_video, stub_combine_videos
):
    _stage_recording(tmp_path, "game-A")
    clips = {"reel-r": [_make_clip(0, "game-A"), _make_clip(1, "game-A", 30, 40)]}
    failing = MagicMock()
    failing.upload_video = MagicMock(side_effect=RuntimeError("network down"))
    await _drain(
        _make_processor(tmp_path, work=_work(clips), youtube_uploader=failing),
        _resume_reel(),
    )
    receipt = _receipt(tmp_path)
    assert receipt["rendered"] and "youtube_video_id" not in receipt

    trims = stub_trim_video.call_count
    work = _work(clips)
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, _resume_reel())
    assert stub_trim_video.call_count == trims
    processor.youtube_uploader.upload_video.assert_called_once()
    assert (
        processor.youtube_uploader.upload_video.call_args.args[0] == receipt["rendered"]
    )
    (result,) = _only(work, "complete")
    assert result["youtube_video_id"] == "YT_REEL_123"
    assert _receipt(tmp_path)["acknowledged_at"]


@pytest.mark.asyncio
async def test_a_receipt_for_other_clips_is_not_used(
    tmp_path, stub_trim_video, stub_combine_videos
):
    _stage_recording(tmp_path, "game-A")
    failing = MagicMock()
    failing.upload_video = MagicMock(side_effect=RuntimeError("network down"))
    await _drain(
        _make_processor(
            tmp_path,
            work=_work({"reel-r": [_make_clip(0, "game-A")]}),
            youtube_uploader=failing,
        ),
        _resume_reel(),
    )
    trims = stub_trim_video.call_count
    # A clip joined the reel meanwhile: the old cut is not this reel any more.
    work = _work({"reel-r": [_make_clip(0, "game-A"), _make_clip(1, "game-A", 30, 40)]})
    await _drain(_make_processor(tmp_path, work=work), _resume_reel())
    assert stub_trim_video.call_count == trims + 2
    assert _only(work, "complete")[0]["youtube_video_id"] == "YT_REEL_123"


@pytest.mark.asyncio
async def test_a_receipt_upload_that_is_the_superseded_video_is_not_reported(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """A re-render keeps the reel's old video until the new cut is reported: a receipt
    naming that old video is not this render's upload."""
    import json

    _stage_recording(tmp_path, "game-A")
    clip = _make_clip(0, "game-A")
    failing = MagicMock()
    failing.upload_video = MagicMock(side_effect=RuntimeError("network down"))
    await _drain(
        _make_processor(
            tmp_path, work=_work({"reel-r": [clip]}), youtube_uploader=failing
        ),
        _resume_reel(),
    )
    path = tmp_path / "highlights" / "receipts" / "reel-r.json"
    path.write_text(json.dumps({**_receipt(tmp_path), "youtube_video_id": "OLD"}))
    work = _work(
        {"reel-r": [clip]},
        claims={"reel-r": {"youtube_video_id": "OLD", "upload_new_video": True}},
    )
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, _resume_reel())
    processor.youtube_uploader.upload_video.assert_called_once()
    assert _only(work, "complete")[0]["youtube_video_id"] == "YT_REEL_123"


@pytest.mark.asyncio
async def test_an_upload_that_finishes_after_shutdown_is_still_noted(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """The service stops (the awaiting task is cancelled) while the upload thread is still
    talking to YouTube. The thread notes the id itself, so the next run reports it."""
    import threading

    _stage_recording(tmp_path, "game-A")
    clips = {"reel-r": [_make_clip(0, "game-A")]}
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def _slow_upload(*args, **kwargs):
        started.set()
        release.wait(5)
        finished.set()
        return "YT_LATE_001"

    uploader = MagicMock()
    uploader.upload_video = MagicMock(side_effect=_slow_upload)
    task = asyncio.ensure_future(
        _drain(
            _make_processor(tmp_path, work=_work(clips), youtube_uploader=uploader),
            _resume_reel(),
        )
    )
    assert await asyncio.to_thread(started.wait, 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    assert await asyncio.to_thread(finished.wait, 5)
    for _ in range(50):  # the thread writes the receipt just after the upload returns
        if (_receipt(tmp_path) or {}).get("youtube_video_id"):
            break
        await asyncio.sleep(0.02)
    assert _receipt(tmp_path)["youtube_video_id"] == "YT_LATE_001"

    work = _work(clips)
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, _resume_reel())
    processor.youtube_uploader.upload_video.assert_not_called()
    assert _only(work, "complete")[0]["youtube_video_id"] == "YT_LATE_001"


@pytest.mark.asyncio
async def test_two_reels_with_one_title_get_separate_cuts(
    tmp_path, stub_trim_video, stub_combine_videos
):
    _stage_recording(tmp_path, "game-A")
    work = _work(
        {"r1": [_make_clip(0, "game-A")], "r2": [_make_clip(1, "game-A", 30, 40)]}
    )
    await _drain(
        _make_processor(tmp_path, work=work),
        {"id": "r1", "title": "Same"},
        {"id": "r2", "title": "Same"},
    )
    paths = [c.args[0]["file_path"] for c in work.called("complete")]
    assert len(set(paths)) == 2


@pytest.mark.asyncio
async def test_a_source_rendered_again_is_cut_again(
    tmp_path, stub_trim_video, stub_combine_videos
):
    broadcast = _stage_recording(tmp_path, "game-A")
    clips = {"reel-r": [_make_clip(0, "game-A")]}
    failing = MagicMock()
    failing.upload_video = MagicMock(side_effect=RuntimeError("network down"))
    await _drain(
        _make_processor(tmp_path, work=_work(clips), youtube_uploader=failing),
        _resume_reel(),
    )
    trims = stub_trim_video.call_count
    broadcast.write_bytes(b"\x01" * 64)  # the broadcast was rendered again meanwhile
    await _drain(_make_processor(tmp_path, work=_work(clips)), _resume_reel())
    assert stub_trim_video.call_count == trims + 1


@pytest.mark.asyncio
async def test_the_id_is_noted_as_soon_as_youtube_assigns_it(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """The uploader reports the id, then checks for minutes that YouTube kept the video. A
    stop in that window must find the id in the receipt, not upload the reel again."""
    _stage_recording(tmp_path, "game-A")
    seen_during_check = []

    def _upload(*args, on_video_id=None, **kwargs):
        on_video_id("YT_EARLY01")
        seen_during_check.append((_receipt(tmp_path) or {}).get("youtube_video_id"))
        return "YT_EARLY01"

    uploader = MagicMock()
    uploader.upload_video = MagicMock(side_effect=_upload)
    work = _work({"reel-r": [_make_clip(0, "game-A")]})
    await _drain(
        _make_processor(tmp_path, work=work, youtube_uploader=uploader), _resume_reel()
    )
    assert seen_during_check == ["YT_EARLY01"]
    assert _only(work, "complete")[0]["youtube_video_id"] == "YT_EARLY01"


@pytest.mark.asyncio
async def test_a_receipt_that_cannot_be_written_does_not_fail_the_upload(
    tmp_path, stub_trim_video, stub_combine_videos, monkeypatch
):
    """Antivirus holding the file (os.replace PermissionError) must not turn an upload that
    worked into a failed reel, whose Retry would upload it again."""
    from video_grouper.task_processors import highlight_reel_processor as hrp

    real_write = hrp.write_render_receipt

    def _locked(storage_path, reel_id, data):
        # The receipt can be written until YouTube has the video, then not.
        if data.get("youtube_video_id"):
            raise PermissionError("file in use")
        real_write(storage_path, reel_id, data)

    monkeypatch.setattr(hrp, "write_render_receipt", _locked)
    _stage_recording(tmp_path, "game-A")
    work = _work({"reel-r": [_make_clip(0, "game-A")]})
    await _drain(_make_processor(tmp_path, work=work), _resume_reel())
    assert _only(work, "complete")[0]["youtube_video_id"] == "YT_REEL_123"
    assert work.called("fail") == []


@pytest.mark.asyncio
async def test_an_upload_youtube_discarded_is_cut_again_on_retry(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """YouTube assigned an id, then discarded the video (the uploader returns None). That id
    is gone and the cut may be why: the next run cuts and uploads afresh."""
    _stage_recording(tmp_path, "game-A")
    clips = {"reel-r": [_make_clip(0, "game-A")]}

    def _discarded(*args, on_video_id=None, **kwargs):
        on_video_id("YT_GONE001")
        return None

    uploader = MagicMock()
    uploader.upload_video = MagicMock(side_effect=_discarded)
    first = _work(clips)
    await _drain(
        _make_processor(tmp_path, work=first, youtube_uploader=uploader), _resume_reel()
    )
    assert _only(first, "fail")
    assert _receipt(tmp_path)["rejected"] == ["YT_GONE001"]
    assert "youtube_video_id" not in _receipt(tmp_path)

    trims = stub_trim_video.call_count
    second = _work(clips)
    await _drain(_make_processor(tmp_path, work=second), _resume_reel())
    assert stub_trim_video.call_count == trims + 1
    assert _only(second, "complete")[0]["youtube_video_id"] == "YT_REEL_123"


# ---------------------------------------------------------------------------
# Old reel cuts are pruned at startup (kept 30 days after TTT has the result)
# ---------------------------------------------------------------------------

DAY = 86400.0
OLD = "00000000-0000-4000-8000-000000000001"
LIVE = "00000000-0000-4000-8000-000000000002"
YOUNG = "00000000-0000-4000-8000-000000000003"
GONE = "00000000-0000-4000-8000-000000000004"
BARE = "00000000-0000-4000-8000-000000000005"
UNFINISHED_YOUNG = "00000000-0000-4000-8000-000000000006"
UNREPORTED = "00000000-0000-4000-8000-000000000007"


def _stage_cut(tmp_path, reel_id, *, acknowledged_days_ago=None, age_days=0.0):
    import json
    import os
    import time
    from datetime import datetime

    folder = tmp_path / "highlights" / reel_id
    folder.mkdir(parents=True)
    (folder / "Reel.mp4").write_bytes(b"cut")
    receipts = tmp_path / "highlights" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    data = {"clips": [], "rendered": str(folder / "Reel.mp4")}
    if acknowledged_days_ago is not None:
        data["acknowledged_at"] = datetime.fromtimestamp(
            time.time() - acknowledged_days_ago * DAY, UTC
        ).isoformat()
    path = receipts / f"{reel_id}.json"
    path.write_text(json.dumps(data))
    stamp = time.time() - age_days * DAY
    os.utime(path, (stamp, stamp))
    os.utime(folder, (stamp, stamp))
    return folder


def test_an_acknowledged_old_cut_is_deleted_with_its_receipt(tmp_path):
    from video_grouper.task_processors.highlight_reel_processor import (
        prune_highlight_cuts,
    )

    folder = _stage_cut(tmp_path, OLD, acknowledged_days_ago=31, age_days=31)
    assert prune_highlight_cuts(str(tmp_path), 30, set()) == [OLD]
    assert not folder.exists() and _receipt(tmp_path, OLD) is None


def test_an_unacknowledged_cut_of_a_live_reel_is_kept(tmp_path):
    from video_grouper.task_processors.highlight_reel_processor import (
        prune_highlight_cuts,
    )

    folder = _stage_cut(tmp_path, LIVE, age_days=90)
    assert prune_highlight_cuts(str(tmp_path), 30, {LIVE}) == []
    assert folder.exists() and _receipt(tmp_path, LIVE) is not None


def test_a_young_acknowledged_cut_is_kept(tmp_path):
    from video_grouper.task_processors.highlight_reel_processor import (
        prune_highlight_cuts,
    )

    folder = _stage_cut(tmp_path, YOUNG, acknowledged_days_ago=3, age_days=3)
    assert prune_highlight_cuts(str(tmp_path), 30, set()) == []
    assert folder.exists()


def test_orphans_are_deleted(tmp_path):
    """No live reel: an unfinished receipt left over 30 days (the reel was deleted in TTT
    mid-render), and a cut folder with no receipt at all."""
    import os
    import time

    from video_grouper.task_processors.highlight_reel_processor import (
        prune_highlight_cuts,
    )

    _stage_cut(tmp_path, GONE, age_days=31)
    bare = tmp_path / "highlights" / BARE
    bare.mkdir()
    stamp = time.time() - 31 * DAY
    os.utime(bare, (stamp, stamp))
    young = _stage_cut(tmp_path, UNFINISHED_YOUNG, age_days=2)

    assert sorted(prune_highlight_cuts(str(tmp_path), 30, set())) == sorted(
        [BARE, GONE]
    )
    assert young.exists()


def test_an_upload_ttt_has_not_recorded_is_never_pruned(tmp_path):
    """Its receipt is all that stops the next render uploading the reel again."""
    import json

    from video_grouper.task_processors.highlight_reel_processor import (
        prune_highlight_cuts,
    )

    folder = _stage_cut(tmp_path, UNREPORTED, age_days=90)
    path = tmp_path / "highlights" / "receipts" / f"{UNREPORTED}.json"
    data = json.loads(path.read_text())
    data["youtube_video_id"] = "YTUNREPORT1"
    path.write_text(json.dumps(data))
    stamp = folder.stat().st_mtime
    os.utime(path, (stamp, stamp))
    assert prune_highlight_cuts(str(tmp_path), 30, set()) == []
    assert folder.exists() and _receipt(tmp_path, UNREPORTED)["youtube_video_id"]


@pytest.mark.asyncio
async def test_the_prune_runs_once_at_startup_after_the_saved_queue(tmp_path):
    processor = _make_processor(tmp_path)
    processor.config.storage.highlight_cut_retention_days = 30
    folder = _stage_cut(tmp_path, OLD, acknowledged_days_ago=40, age_days=40)
    await processor.start()
    try:
        assert not folder.exists()
    finally:
        await processor.stop()


def test_an_acknowledged_receipt_is_never_reused(tmp_path):
    """TTT has that result: a later render of the same clips cuts and uploads its own."""
    from video_grouper.task_processors.highlight_reel_processor import (
        receipt_for_render,
    )

    saved = {
        "render": "r1",
        "youtube_video_id": "YT",
        "rendered": "/cut.mp4",
        "acknowledged_at": "2026-12-05",
        "rejected": ["YTBAD"],
    }
    fresh = receipt_for_render(saved, "r1")
    assert "youtube_video_id" not in fresh and "rendered" not in fresh
    assert fresh["rejected"] == ["YTBAD"]  # a rejection outlives the render


def _old(path):
    import time

    stamp = time.time() - 90 * DAY
    os.utime(path, (stamp, stamp))


def test_the_prune_touches_only_reel_folders_inside_highlights(tmp_path):
    """A stray ``.json`` or ``..json`` receipt names highlights/ itself or its parent, and
    a folder that isn't a reel id isn't ours: none of them is deleted."""
    from video_grouper.task_processors.highlight_reel_processor import (
        prune_highlight_cuts,
    )

    keep = tmp_path / "highlights" / "My Reel"
    keep.mkdir(parents=True)
    (keep / "Reel.mp4").write_bytes(b"cut")
    receipts = tmp_path / "highlights" / "receipts"
    receipts.mkdir()
    for name in (".json", "..json", "not-a-reel.json"):
        (receipts / name).write_text("{}")
        _old(receipts / name)
    _old(keep)
    (tmp_path / "sibling.txt").write_text("outside")

    assert prune_highlight_cuts(str(tmp_path), 30, set()) == []
    assert (keep / "Reel.mp4").exists() and (tmp_path / "sibling.txt").exists()
    assert sorted(p.name for p in receipts.iterdir()) == [
        "..json",
        ".json",
        "not-a-reel.json",
    ]


def test_a_receipt_that_cannot_be_read_is_kept(tmp_path, caplog):
    """It may hold an upload TTT hasn't recorded: keep it and say so."""
    from video_grouper.task_processors.highlight_reel_processor import (
        prune_highlight_cuts,
    )

    folder = _stage_cut(tmp_path, OLD, age_days=90)
    path = tmp_path / "highlights" / "receipts" / f"{OLD}.json"
    path.write_text("{not json")
    _old(path)
    with caplog.at_level("WARNING"):
        assert prune_highlight_cuts(str(tmp_path), 30, set()) == []
    assert folder.exists() and path.exists()
    assert "can't be read" in caplog.text


@pytest.mark.asyncio
async def test_a_rejected_upload_is_not_reported_on_retry(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """YouTube rejected the video after giving it an id. The receipt goes
    with it, so a Retry cuts and uploads again instead of reporting the rejected id."""
    from video_grouper.utils.youtube_upload import YouTubeUploadRejectedError

    _stage_recording(tmp_path, "game-A")
    clips = {"reel-r": [_make_clip(0, "game-A")]}

    def rejected(*_a, on_video_id=None, **_kw):
        on_video_id("YTREJECTED1")
        raise YouTubeUploadRejectedError("rejected", video_id="YTREJECTED1")

    yt = MagicMock()
    yt.upload_video = MagicMock(side_effect=rejected)
    first = _work(clips)
    await _drain(
        _make_processor(tmp_path, work=first, youtube_uploader=yt), _resume_reel()
    )
    assert len(first.called("fail")) == 1
    assert _receipt(tmp_path)["rejected"] == ["YTREJECTED1"]
    assert "youtube_video_id" not in _receipt(tmp_path)

    retry = _work(clips)
    processor = _make_processor(tmp_path, work=retry)
    await _drain(processor, _resume_reel())
    processor.youtube_uploader.upload_video.assert_called_once()
    (result,) = _only(retry, "complete")
    assert result["youtube_video_id"] == "YT_REEL_123"


@pytest.mark.asyncio
async def test_the_upload_session_is_saved_before_the_upload_and_resumed_after_a_stop(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """The session YouTube opened is in the receipt before any byte is sent; after a stop the
    next run hands it back to the uploader (which resumes or finds that upload) instead of
    starting another."""
    _stage_recording(tmp_path, "game-A")
    clips = {"reel-r": [_make_clip(0, "game-A")]}

    def stops_mid_upload(*_a, on_session=None, session_uri=None, **_kw):
        assert session_uri is None
        on_session("https://upload.example/s1")
        assert _receipt(tmp_path)["upload_session"] == "https://upload.example/s1"
        raise asyncio.CancelledError()  # the service stops

    yt = MagicMock()
    yt.upload_video = MagicMock(side_effect=stops_mid_upload)
    with pytest.raises(asyncio.CancelledError):
        await _drain(
            _make_processor(tmp_path, work=_work(clips), youtube_uploader=yt),
            _resume_reel(),
        )

    after = MagicMock()
    after.upload_video = MagicMock(return_value="YTRESUMED01")
    work = _work(clips)
    await _drain(
        _make_processor(tmp_path, work=work, youtube_uploader=after), _resume_reel()
    )
    assert (
        after.upload_video.call_args.kwargs["session_uri"]
        == "https://upload.example/s1"
    )
    (result,) = _only(work, "complete")
    assert result["youtube_video_id"] == "YTRESUMED01"


@pytest.mark.asyncio
async def test_a_reel_whose_result_never_reached_ttt_stays_tracked_until_unlisted(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """complete and fail both failed. The reel stays tracked (the poller
    lists work again while any are), until a listing no longer holds it."""
    _stage_recording(tmp_path, "game-A")
    work = _work(
        {"reel-r": [_make_clip(0, "game-A")]},
        errors={"complete": RuntimeError("TTT down"), "fail": RuntimeError("TTT down")},
    )
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, _resume_reel())
    assert processor.unsettled_reels() == {"reel-r"}
    processor.forget_unlisted({"reel-r"})
    assert processor.unsettled_reels() == {"reel-r"}
    processor.forget_unlisted(set())
    assert processor.unsettled_reels() == set()


def test_a_receipt_that_cannot_be_read_stops_the_run_instead_of_reading_as_none(
    tmp_path,
):
    """It may record an upload: reading it as absent could upload the reel again."""
    from video_grouper.task_processors.highlight_reel_processor import (
        load_render_receipt,
    )

    receipts = tmp_path / "highlights" / "receipts"
    receipts.mkdir(parents=True)
    (receipts / "reel-r.json").write_text("{}")
    with patch("pathlib.Path.read_text", side_effect=PermissionError("locked")):
        with patch("time.sleep"):
            with pytest.raises(PermissionError):
                load_render_receipt(str(tmp_path), "reel-r")
    assert load_render_receipt(str(tmp_path), "absent") == {}


# ---------------------------------------------------------------------------
# Exactly one upload per render
# ---------------------------------------------------------------------------


def _stops_after_youtube_took_it(video_id):
    """An upload YouTube accepted, then the service stops before anything else happens."""

    def upload(*_a, on_video_id=None, **_kw):
        on_video_id(video_id)
        raise asyncio.CancelledError()

    yt = MagicMock()
    yt.upload_video = MagicMock(side_effect=upload)
    return yt


async def _stopped_run(tmp_path, clips, yt):
    with pytest.raises(asyncio.CancelledError):
        await _drain(
            _make_processor(tmp_path, work=_work(clips), youtube_uploader=yt),
            _resume_reel(),
        )


@pytest.mark.asyncio
async def test_a_source_touched_after_the_upload_keeps_the_upload_record(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """The source is rendered again at the same path (its time changes) after YouTube took the
    reel. The upload is still this render's: it is checked and reported, not repeated."""
    group = _stage_recording(tmp_path, "game-A")
    clips = {"reel-r": [_make_clip(0, "game-A")]}
    await _stopped_run(tmp_path, clips, _stops_after_youtube_took_it("YT_TAKEN01"))

    for source in group.rglob("*.mp4"):
        os.utime(source, (1, 1))
    work = _work(clips)
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, _resume_reel())
    processor.youtube_uploader.upload_video.assert_not_called()
    processor.youtube_uploader.confirm_upload.assert_called_once_with("YT_TAKEN01")
    assert _only(work, "complete")[0]["youtube_video_id"] == "YT_TAKEN01"


@pytest.mark.asyncio
async def test_a_saved_upload_youtube_rejected_meanwhile_is_not_reported(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """The run stopped after YouTube gave the id and before its processing check answered.
    YouTube rejected the video meanwhile: the next run checks first, records the rejection and
    uploads again, never reporting the rejected id."""
    from video_grouper.utils.youtube_upload import YouTubeUploadRejectedError

    _stage_recording(tmp_path, "game-A")
    clips = {"reel-r": [_make_clip(0, "game-A")]}
    await _stopped_run(tmp_path, clips, _stops_after_youtube_took_it("YT_REJECT01"))

    work = _work(clips)
    processor = _make_processor(tmp_path, work=work)
    processor.youtube_uploader.confirm_upload.side_effect = YouTubeUploadRejectedError(
        "rejected", video_id="YT_REJECT01"
    )
    await _drain(processor, _resume_reel())
    upload = processor.youtube_uploader.upload_video
    upload.assert_called_once()
    assert "YT_REJECT01" in upload.call_args.kwargs["exclude_ids"]
    assert _only(work, "complete")[0]["youtube_video_id"] == "YT_REEL_123"
    assert "YT_REJECT01" in _receipt(tmp_path)["rejected"]


@pytest.mark.asyncio
async def test_every_upload_carries_this_renders_marker(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """The uploader tags the video with the reel and render, and searches the channel for that
    tag before any new upload (another install, or a lost receipt, may have uploaded it)."""
    from video_grouper.task_processors.highlight_reel_processor import (
        SMALL_UPLOAD_CHUNK,
        render_identity,
        upload_marker,
    )

    _stage_recording(tmp_path, "game-A")
    work = _work({"reel-r": [_make_clip(0, "game-A")]})
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, _resume_reel())
    kwargs = processor.youtube_uploader.upload_video.call_args.kwargs
    assert kwargs["marker"].startswith(upload_marker("reel-r", ""))
    assert len(kwargs["marker"]) <= 100  # YouTube drops longer tags
    assert kwargs["chunk_size"] == SMALL_UPLOAD_CHUNK
    assert kwargs["scan_waits"] == ()  # first attempt: one scan, no waiting
    assert _receipt(tmp_path)["render"] in kwargs["marker"]
    assert render_identity  # imported for the identity test below


def test_the_render_identity_follows_the_source_content_not_its_name_or_time(
    tmp_path, monkeypatch
):
    from video_grouper.task_processors import highlight_reel_processor as hrp

    source = tmp_path / "game-raw.mp4"
    source.write_bytes(b"x" * 3000)
    clips = [({"id": "c1", "start": 1.0, "end": 5.0}, str(source))]

    def offsets(clip):
        return clip["start"], clip["end"]

    first = hrp.render_identity(clips, offsets)
    os.utime(source, (1, 1))
    assert hrp.render_identity(clips, offsets) == first  # touched
    renamed = tmp_path / "renamed-game-raw.mp4"
    shutil.copyfile(source, renamed)
    assert hrp.render_identity([(clips[0][0], str(renamed))], offsets) == first
    source.write_bytes(b"y" * 3000)  # rendered again in place, same size
    assert hrp.render_identity(clips, offsets) != first
    source.write_bytes(b"x" * 3000)
    assert hrp.render_identity(clips, offsets) == first
    assert (
        hrp.render_identity([({**clips[0][0], "end": 6.0}, str(source))], offsets)
        != first
    )
    monkeypatch.setattr(hrp, "RENDER_VERSION", "stream-copy-2")
    assert hrp.render_identity(clips, offsets) != first


def test_a_large_source_is_fingerprinted_from_its_start_middle_and_end(tmp_path):
    from video_grouper.task_processors import highlight_reel_processor as hrp

    size = 5 * hrp._FINGERPRINT_SAMPLE
    source = tmp_path / "big.mp4"
    source.write_bytes(b"\0" * size)
    first = hrp.source_fingerprint(str(source))
    for at in (0, size // 2, size - 1):
        data = bytearray(source.read_bytes())
        data[at] = 1
        source.write_bytes(bytes(data))
        changed = hrp.source_fingerprint(str(source))
        assert changed != first, at
        data[at] = 0
        source.write_bytes(bytes(data))
    assert hrp.source_fingerprint(str(source)) == first


@pytest.mark.asyncio
async def test_a_corrupt_receipt_is_kept_and_the_channel_is_searched_patiently(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """What it recorded is unknown: it may have been an accepted upload. The file is kept aside,
    and the uploader searches the channel (waiting for a new upload to show) first."""
    _stage_recording(tmp_path, "game-A")
    receipts = tmp_path / "highlights" / "receipts"
    receipts.mkdir(parents=True)
    (receipts / "reel-r.json").write_text("{not json")
    processor = _make_processor(
        tmp_path, work=_work({"reel-r": [_make_clip(0, "game-A")]})
    )
    await _drain(processor, _resume_reel())
    kwargs = processor.youtube_uploader.upload_video.call_args.kwargs
    assert kwargs["scan_waits"] == processor.SCAN_WAITS
    assert [p.name for p in receipts.glob("reel-r.unreadable-*")]


@pytest.mark.asyncio
async def test_an_attempt_with_no_outcome_searches_patiently_from_the_reels_creation(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """The run stopped after the attempt was recorded and before any id came back."""
    from datetime import datetime

    _stage_recording(tmp_path, "game-A")
    clips = {"reel-r": [_make_clip(0, "game-A")]}

    def stops(*_a, **_kw):
        raise asyncio.CancelledError()

    yt = MagicMock()
    yt.upload_video = MagicMock(side_effect=stops)
    await _stopped_run(tmp_path, clips, yt)
    attempted = _receipt(tmp_path)["attempted_at"]

    processor = _make_processor(tmp_path, work=_work(clips))
    await _drain(processor, _resume_reel())
    kwargs = processor.youtube_uploader.upload_video.call_args.kwargs
    assert kwargs["scan_waits"] == processor.SCAN_WAITS
    # Back to the reel's creation: an upload by another install that held it is older than
    # this install's own attempt.
    assert kwargs["scan_since"] == datetime.fromisoformat(REEL_CREATED)
    assert datetime.fromisoformat(attempted) > kwargs["scan_since"]
    assert kwargs["strict"] is True


@pytest.mark.asyncio
async def test_a_render_of_other_clips_keeps_the_earlier_unrecorded_upload(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """Clips changed after an upload TTT never recorded: that upload isn't this render's, and
    its record is kept (never discarded) beside the new render's."""
    _stage_recording(tmp_path, "game-A")
    await _stopped_run(
        tmp_path,
        {"reel-r": [_make_clip(0, "game-A")]},
        _stops_after_youtube_took_it("YT_OLDCLIPS"),
    )
    work = _work({"reel-r": [_make_clip(0, "game-A"), _make_clip(1, "game-A")]})
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, _resume_reel())
    assert _only(work, "complete")[0]["youtube_video_id"] == "YT_REEL_123"
    superseded = _receipt(tmp_path)["superseded"]
    assert [s["youtube_video_id"] for s in superseded] == ["YT_OLDCLIPS"]


class _RefusesUploadProgress(FakeWorkSource):
    """Accepts the check before the upload, then refuses (409) upload progress."""

    async def progress(self, item, step, pct=None, detail=None):
        await super().progress(item, step, pct, detail)
        if step == "uploading" and pct:
            raise _Refused("409")


@pytest.mark.asyncio
async def test_an_upload_stops_between_chunks_once_ttt_refuses_the_claim(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """The lease lapsed during the upload and another install may hold the reel: the upload
    stops before its next chunk, and nothing is reported."""
    from video_grouper.utils.youtube_upload import UploadAbortedError

    _stage_recording(tmp_path, "game-A")
    sent: list[int] = []

    def chunked(*args, **_kw):
        on_progress = _kw["before_chunk"]  # the fence before each chunk
        for pct in (10, 20, 30):
            on_progress(pct)  # raises UploadAbortedError on a refusal
            sent.append(pct)
        return "YT_SHOULDNT"

    yt = MagicMock()
    yt.upload_video = MagicMock(side_effect=chunked)
    work = _RefusesUploadProgress(
        details={"reel-r": {"clips": [_make_clip(0, "game-A")]}}
    )
    processor = _make_processor(tmp_path, work=work, youtube_uploader=yt)
    await _drain(processor, _resume_reel())
    assert sent == []
    assert work.called("complete") == [] and work.called("fail") == []
    assert UploadAbortedError  # the uploader re-raises it between chunks


@pytest.mark.asyncio
async def test_an_upload_stops_when_ttt_has_not_confirmed_the_claim_for_too_long(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """Progress reports keep failing (not refused): past LEASE_GUARD_SECONDS the claim may have
    lapsed, so the upload stops; the reel is tried again later, not failed."""
    _stage_recording(tmp_path, "game-A")
    sent: list[int] = []

    def chunked(*args, **_kw):
        on_progress = _kw["before_chunk"]
        for pct in (10, 20):
            on_progress(pct)
            sent.append(pct)
        return "YT_SHOULDNT"

    yt = MagicMock()
    yt.upload_video = MagicMock(side_effect=chunked)

    class _Down(FakeWorkSource):
        async def progress(self, item, step, pct=None, detail=None):
            await super().progress(item, step, pct, detail)
            if step == "uploading" and pct:
                raise RuntimeError("TTT down")

    work = _Down(details={"reel-r": {"clips": [_make_clip(0, "game-A")]}})
    processor = _make_processor(tmp_path, work=work, youtube_uploader=yt)
    processor.LEASE_GUARD_SECONDS = -1
    processor.CHUNK_REPORT_RETRY_SECONDS = 0
    await _drain(processor, _resume_reel())
    assert sent == []
    assert work.called("fail") == [] and work.called("complete") == []
    assert processor.unsettled_reels() == {"reel-r"}


@pytest.mark.asyncio
async def test_an_upload_whose_outcome_youtube_cant_tell_yet_is_retried_not_failed(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """YouTube couldn't say whether the earlier upload finished (503, Retry-After 120): the reel
    is not failed, and isn't tried again before YouTube asked."""
    from video_grouper.utils.youtube_upload import UploadSessionUnknownError

    _stage_recording(tmp_path, "game-A")
    yt = MagicMock()
    yt.upload_video = MagicMock(
        side_effect=UploadSessionUnknownError("503", retry_after=120)
    )
    work = _work({"reel-r": [_make_clip(0, "game-A")]})
    processor = _make_processor(tmp_path, work=work, youtube_uploader=yt)
    await _drain(processor, _resume_reel())
    assert work.called("fail") == []
    assert processor.unsettled_reels() == {"reel-r"}

    await _drain(processor, _resume_reel())
    yt.upload_video.assert_called_once()  # not before the two minutes


@pytest.mark.asyncio
async def test_signed_in_to_another_channel_a_reel_already_attempted_is_not_uploaded(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """Only the channel an attempt went to can be searched for its upload: on another one
    this install can't tell, so it uploads nothing and says why."""
    _stage_recording(tmp_path, "game-A")
    clips = {"reel-r": [_make_clip(0, "game-A")]}

    def stops(*_a, **_kw):
        raise asyncio.CancelledError()

    first = MagicMock()
    first.channel_id.return_value = "UC-first"
    first.upload_video = MagicMock(side_effect=stops)
    await _stopped_run(tmp_path, clips, first)
    assert _receipt(tmp_path)["channel"] == "UC-first"

    other = MagicMock()
    other.channel_id.return_value = "UC-other"
    work = _work(clips)
    processor = _make_processor(tmp_path, work=work, youtube_uploader=other)
    await _drain(processor, _resume_reel())

    other.upload_video.assert_not_called()
    (failed,) = work.called("fail")
    assert "different YouTube channel" in str(failed)
    assert _receipt(tmp_path)["channel"] == "UC-first"


@pytest.mark.asyncio
async def test_without_the_reels_creation_time_the_whole_channel_is_searched(
    tmp_path, stub_trim_video, stub_combine_videos
):
    _stage_recording(tmp_path, "game-A")
    processor = _make_processor(
        tmp_path, work=_work({"reel-r": [_make_clip(0, "game-A")]})
    )
    reel = {k: v for k, v in _resume_reel().items() if k != "created_at"}
    await _drain(processor, reel)
    assert (
        processor.youtube_uploader.upload_video.call_args.kwargs["scan_since"] is None
    )


def test_a_receipt_recording_an_earlier_renders_upload_outlives_the_prune(tmp_path):
    """A receipt recording an earlier render's upload or session TTT never took stays, with
    its cut (the file that session may have been sending)."""
    import json

    from video_grouper.task_processors.highlight_reel_processor import (
        prune_highlight_cuts,
    )

    folder = _stage_cut(tmp_path, OLD, acknowledged_days_ago=40, age_days=40)
    path = tmp_path / "highlights" / "receipts" / f"{OLD}.json"
    data = json.loads(path.read_text())
    data["superseded"] = [{"render": "r0", "youtube_video_id": "YTEARLIER"}]
    path.write_text(json.dumps(data))
    assert prune_highlight_cuts(str(tmp_path), 30, set()) == []
    assert folder.exists()
    assert _receipt(tmp_path, OLD)["superseded"][0]["youtube_video_id"] == "YTEARLIER"


@pytest.mark.skipif(os.name != "nt", reason="junctions are Windows")
def test_the_prune_never_follows_a_junctioned_receipts_folder(tmp_path):
    import _winapi

    from video_grouper.task_processors.highlight_reel_processor import (
        prune_highlight_cuts,
    )

    folder = _stage_cut(tmp_path, OLD, acknowledged_days_ago=40, age_days=40)
    receipts = tmp_path / "highlights" / "receipts"
    elsewhere = tmp_path / "elsewhere"
    receipts.rename(elsewhere)
    _winapi.CreateJunction(str(elsewhere), str(receipts))
    assert receipts.is_junction()
    assert prune_highlight_cuts(str(tmp_path), 30, set()) == []
    assert folder.exists() and (elsewhere / f"{OLD}.json").exists()


@pytest.mark.skipif(os.name != "nt", reason="junctions are Windows")
def test_the_prune_never_deletes_through_a_junctioned_cut_folder(tmp_path):
    import _winapi

    from video_grouper.task_processors.highlight_reel_processor import (
        prune_highlight_cuts,
    )

    folder = _stage_cut(tmp_path, OLD, acknowledged_days_ago=40, age_days=40)
    target = tmp_path / "precious"
    folder.rename(target)
    _winapi.CreateJunction(str(target), str(folder))
    prune_highlight_cuts(str(tmp_path), 30, set())
    assert target.is_dir() and any(target.iterdir())


def test_what_a_receipt_keeps_across_renders_drops_only_settled_entries(tmp_path):
    """Superseded entries are bounded by dropping the oldest ones TTT has taken. One TTT never
    took, with an id or a session, may be the only record of an upload, and is never dropped.
    Rejected ids aren't bounded: each keeps a rejection out of every later render."""
    from video_grouper.task_processors import highlight_reel_processor as hrp

    unresolved = [
        {"render": f"open{i}", "upload_session": f"https://s/{i}"} for i in range(3)
    ]
    untaken = [
        {"render": f"u{i}", "youtube_video_id": f"YTU{i}", "acknowledged_at": None}
        for i in range(3)
    ]
    taken = [
        {
            "render": f"r{i}",
            "youtube_video_id": f"YTS{i}",
            "acknowledged_at": "2026-12-01T00:00:00+00:00",
        }
        for i in range(hrp.KEEP_SUPERSEDED + 5)
    ]
    saved = {
        "render": "r-old",
        "youtube_video_id": "YT-unrecorded",
        "superseded": [*unresolved, *untaken, *taken],
        "rejected": [f"YT{i}" for i in range(500)],
    }
    fresh = hrp.receipt_for_render(saved, "r-new")
    kept = fresh["superseded"]
    assert len(kept) == hrp.KEEP_SUPERSEDED
    assert all(e in kept for e in unresolved)  # never dropped
    assert all(e in kept for e in untaken)  # an id TTT never took: never dropped
    archived = kept[-1]
    assert archived["youtube_video_id"] == "YT-unrecorded"  # newest kept
    assert archived["acknowledged_at"] is None  # its state goes with it
    assert len(fresh["rejected"]) == 500

    # Rollover after rollover: the unacknowledged id is never evicted.
    receipt = fresh
    for n in range(hrp.KEEP_SUPERSEDED * 2):
        receipt = hrp.receipt_for_render(
            {**receipt, "youtube_video_id": f"YTN{n}"}, f"r-next{n}"
        )
    assert any(
        e.get("youtube_video_id") == "YT-unrecorded" for e in receipt["superseded"]
    )

    only_open = [
        {"render": f"o{i}", "upload_session": f"https://s/{i}"}
        for i in range(hrp.KEEP_SUPERSEDED + 3)
    ]
    assert (
        hrp.receipt_for_render({"superseded": only_open}, "r")["superseded"]
        == only_open
    )


def test_corrupt_receipts_set_aside_are_bounded(tmp_path):
    from video_grouper.task_processors import highlight_reel_processor as hrp

    receipts = tmp_path / "highlights" / "receipts"
    receipts.mkdir(parents=True)
    for _ in range(hrp.KEEP_UNREADABLE + 4):
        (receipts / "reel-x.json").write_text("{not json")
        assert hrp.load_render_receipt(str(tmp_path), "reel-x") == {"unreadable": True}
    assert len(list(receipts.glob("reel-x.unreadable-*"))) == hrp.KEEP_UNREADABLE


def test_a_corrupt_receipt_that_may_record_an_upload_is_never_deleted(tmp_path):
    from video_grouper.task_processors import highlight_reel_processor as hrp

    receipts = tmp_path / "highlights" / "receipts"
    receipts.mkdir(parents=True)
    (receipts / "reel-y.json").write_text('{"upload_session": "https://s/1", "yout')
    assert hrp.load_render_receipt(str(tmp_path), "reel-y") == {"unreadable": True}
    for _ in range(hrp.KEEP_UNREADABLE + 2):
        (receipts / "reel-y.json").write_text("{not json")
        hrp.load_render_receipt(str(tmp_path), "reel-y")
    kept = [p.read_text() for p in receipts.glob("reel-y.unreadable-*")]
    assert any("upload_session" in text for text in kept)


# ---------------------------------------------------------------------------
# The fence on every chunk; takeovers; quota
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_claim_lost_while_the_channel_was_scanned_sends_nothing(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """The claim was confirmed before the scan; refused by the time the first chunk would go.
    The first chunk is fenced like every other, so no byte is sent."""
    _stage_recording(tmp_path, "game-A")
    sent: list[int] = []

    class _RefusedAfterTheCheck(FakeWorkSource):
        async def progress(self, item, step, pct=None, detail=None):
            await super().progress(item, step, pct, detail)
            if step == "uploading" and detail:  # the fence, after the pre-upload check
                raise _Refused()

    def scan_then_send(*_a, before_chunk=None, **_kw):
        before_chunk(0)  # the first chunk's fence
        sent.append(0)
        return "YT_SHOULDNT"

    yt = MagicMock()
    yt.upload_video = MagicMock(side_effect=scan_then_send)
    work = _RefusedAfterTheCheck(
        details={"reel-r": {"clips": [_make_clip(0, "game-A")]}}
    )
    processor = _make_processor(tmp_path, work=work, youtube_uploader=yt)
    await _drain(processor, _resume_reel())
    assert sent == []
    assert work.called("complete") == [] and work.called("fail") == []


@pytest.mark.asyncio
async def test_a_cancelled_run_stops_its_upload_thread_at_its_next_request(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """Cancelling the run must stop the upload itself, not only the heartbeat: the thread stops
    at its next request, and the run waits for it (up to five minutes)."""
    import threading

    _stage_recording(tmp_path, "game-A")
    sent: list[int] = []
    started = threading.Event()
    finished = threading.Event()

    def endless(*_a, before_chunk=None, **_kw):
        try:
            for pct in range(0, 100):
                if before_chunk is not None:
                    before_chunk(pct)
                sent.append(pct)
                started.set()
                time.sleep(0.02)
            return "YT_SHOULDNT"
        finally:
            finished.set()

    yt = MagicMock()
    yt.upload_video = MagicMock(side_effect=endless)
    processor = _make_processor(
        tmp_path, work=_work({"reel-r": [_make_clip(0, "game-A")]}), youtube_uploader=yt
    )
    run = asyncio.create_task(_drain(processor, _resume_reel()))
    for _ in range(500):
        if started.is_set():
            break
        await asyncio.sleep(0.01)
    assert started.is_set()
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert finished.is_set()  # the thread stopped before the run returned
    count = len(sent)
    time.sleep(0.1)
    assert len(sent) == count < 100


def test_each_render_request_replaces_the_one_before(tmp_path):
    """Identical clips rendered three times: the third must never settle with the first
    render's video, so the render id names the video each request replaces."""
    from video_grouper.task_processors import highlight_reel_processor as hrp

    source = tmp_path / "s.mp4"
    source.write_bytes(b"x" * 100)
    clips = [({"id": "c1", "start": 1.0, "end": 5.0}, str(source))]

    def offsets(clip):
        return clip["start"], clip["end"]

    first = hrp.render_identity(clips, offsets)
    second = hrp.render_identity(clips, offsets, "YT-FIRST")
    third = hrp.render_identity(clips, offsets, "YT-SECOND")
    assert len({first, second, third}) == 3
    assert hrp.render_identity(clips, offsets, "YT-SECOND") == third  # a resume: same


@pytest.mark.asyncio
async def test_a_re_render_tags_its_upload_for_the_video_it_replaces(
    tmp_path, stub_trim_video, stub_combine_videos
):
    _stage_recording(tmp_path, "game-A")
    markers = []
    for shown in ("YT-FIRST", "YT-SECOND"):
        work = _work(
            {"reel-r": [_make_clip(0, "game-A")]},
            claims={"reel-r": {"youtube_video_id": shown, "upload_new_video": True}},
        )
        processor = _make_processor(tmp_path, work=work)
        await _drain(processor, _resume_reel())
        kwargs = processor.youtube_uploader.upload_video.call_args.kwargs
        markers.append(kwargs["marker"])
        assert shown in kwargs["exclude_ids"]
    assert markers[0] != markers[1]


@pytest.mark.asyncio
async def test_a_resumed_request_keeps_the_source_it_was_first_cut_from(
    tmp_path, stub_trim_video, stub_combine_videos, monkeypatch
):
    """The broadcast video finished between the stop and the resume: the resume keeps the
    full-field cut's source, so its upload is still this render's and found by its tag."""
    from video_grouper.task_processors import highlight_reel_processor as hrp

    _stage_recording(tmp_path, "game-A")
    first_source = tmp_path / "first.mp4"
    first_source.write_bytes(b"a" * 4000)
    later_source = tmp_path / "later.mp4"
    later_source.write_bytes(b"b" * 4000)
    clips = {"reel-r": [_make_clip(0, "game-A")]}

    monkeypatch.setattr(hrp, "reel_source_for", lambda *_a: str(first_source))

    def stops(*_a, **_kw):
        raise asyncio.CancelledError()

    yt = MagicMock()
    yt.upload_video = MagicMock(side_effect=stops)
    await _stopped_run(tmp_path, clips, yt)
    first_marker = yt.upload_video.call_args.kwargs["marker"]

    monkeypatch.setattr(hrp, "reel_source_for", lambda *_a: str(later_source))
    processor = _make_processor(tmp_path, work=_work(clips))
    await _drain(processor, _resume_reel())
    assert processor.youtube_uploader.upload_video.call_args.kwargs["marker"] == (
        first_marker
    )


@pytest.mark.asyncio
async def test_a_takeover_after_a_lapse_searches_patiently_without_a_receipt(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """Another claim of this request reached the upload (TTT says so): what it sent may not be
    on the uploads playlist yet, so the search looks again for a while before uploading."""
    _stage_recording(tmp_path, "game-A")
    work = _work(
        {"reel-r": [_make_clip(0, "game-A")]},
        claims={
            "reel-r": {
                "upload_attempts": [
                    {"channel_id": "UC-this-install", "machine_name": "PC"}
                ]
            }
        },
    )
    processor = _make_processor(tmp_path, work=work)
    await _drain(processor, _resume_reel())
    kwargs = processor.youtube_uploader.upload_video.call_args.kwargs
    assert kwargs["scan_waits"] == processor.SCAN_WAITS


@pytest.mark.asyncio
async def test_running_out_of_youtube_quota_waits_for_the_reset_not_fails(
    tmp_path, stub_trim_video, stub_combine_videos
):
    from video_grouper.utils.youtube_upload import YouTubeQuotaError

    _stage_recording(tmp_path, "game-A")
    yt = MagicMock()
    yt.upload_video = MagicMock(side_effect=YouTubeQuotaError("quotaExceeded"))
    work = _work({"reel-r": [_make_clip(0, "game-A")]})
    processor = _make_processor(tmp_path, work=work, youtube_uploader=yt)
    await _drain(processor, _resume_reel())
    assert work.called("fail") == []
    assert processor._not_before["reel-r"] - time.monotonic() > 60


@pytest.mark.asyncio
async def test_an_outcome_that_stays_unknown_is_tried_less_and_less_often(
    tmp_path, stub_trim_video, stub_combine_videos
):
    from video_grouper.utils.youtube_upload import UploadSessionUnknownError

    _stage_recording(tmp_path, "game-A")
    yt = MagicMock()
    yt.upload_video = MagicMock(side_effect=UploadSessionUnknownError("unknown"))
    processor = _make_processor(
        tmp_path, work=_work({"reel-r": [_make_clip(0, "game-A")]}), youtube_uploader=yt
    )
    waits = []
    for _ in range(3):
        processor._not_before.pop("reel-r", None)
        await _drain(processor, _resume_reel())
        waits.append(processor._not_before["reel-r"] - time.monotonic())
    assert waits[0] < waits[1] < waits[2]
    assert waits[0] == pytest.approx(processor.RETRY_UNKNOWN_SECONDS, abs=2)


@pytest.mark.asyncio
async def test_upload_reports_name_the_channel_for_ttt_to_record(
    tmp_path, stub_trim_video, stub_combine_videos
):
    _stage_recording(tmp_path, "game-A")

    def one_chunk(*_a, before_chunk=None, **_kw):
        before_chunk(0)
        return "YT_OK"

    yt = MagicMock()
    yt.upload_video = MagicMock(side_effect=one_chunk)
    work = _work({"reel-r": [_make_clip(0, "game-A")]})
    processor = _make_processor(tmp_path, work=work, youtube_uploader=yt)
    await _drain(processor, _resume_reel())
    details = [c for c in work.called("progress") if "UC-this-install" in str(c)]
    assert details, work.called("progress")


@pytest.mark.asyncio
async def test_no_run_uploads_while_an_earlier_runs_upload_thread_is_still_stopping(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """A cancelled run waits a while for its upload thread; on a very slow line that thread may
    outlive the wait (it stops at its next check). Until it has, another run of the reel sends
    nothing on the session: it is tried again later."""
    from video_grouper.utils.youtube_upload import UploadSessionUnknownError

    _stage_recording(tmp_path, "game-A")
    work = _work({"reel-r": [_make_clip(0, "game-A")]})
    processor = _make_processor(tmp_path, work=work)
    processor._uploading.add("reel-r")  # the earlier run's thread
    await _drain(processor, _resume_reel())
    processor.youtube_uploader.upload_video.assert_not_called()
    assert work.called("fail") == [] and work.called("complete") == []
    assert "reel-r" in processor._not_before
    assert UploadSessionUnknownError

    processor._uploading.discard("reel-r")
    processor._not_before.pop("reel-r")
    await _drain(processor, _resume_reel())
    processor.youtube_uploader.upload_video.assert_called_once()
    assert processor._uploading == set()  # the thread's own entry is gone when it ends


# ---------------------------------------------------------------------------
# Stops seen while a fence report is in flight; a request's other cuts; retention
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_claim_lost_while_the_fence_report_was_in_flight_sends_nothing(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """TTT accepted the fence's report, but the heartbeat saw the claim end meanwhile: the
    chunk is not sent."""
    _stage_recording(tmp_path, "game-A")
    sent: list[int] = []
    processor = None

    class _LostDuringTheReport(FakeWorkSource):
        async def progress(self, item, step, pct=None, detail=None):
            await super().progress(item, step, pct, detail)
            if step == "uploading" and detail:
                processor._claim_lost.add("reel-r")  # seen while this report was out

    def send(*_a, before_chunk=None, **_kw):
        before_chunk(0)
        sent.append(0)
        return "YT_SHOULDNT"

    yt = MagicMock()
    yt.upload_video = MagicMock(side_effect=send)
    work = _LostDuringTheReport(
        details={"reel-r": {"clips": [_make_clip(0, "game-A")]}}
    )
    processor = _make_processor(tmp_path, work=work, youtube_uploader=yt)
    await _drain(processor, _resume_reel())
    assert sent == []
    assert work.called("complete") == []


@pytest.mark.asyncio
async def test_a_run_cancelled_while_the_fence_report_was_in_flight_sends_nothing(
    tmp_path, stub_trim_video, stub_combine_videos
):
    """The run is cancelled while a fence report is out; the report then succeeds. The chunk
    is not sent, not then and not after the run returned."""
    import threading

    _stage_recording(tmp_path, "game-A")
    sent: list[int] = []
    reporting = threading.Event()

    class _SlowReport(FakeWorkSource):
        async def progress(self, item, step, pct=None, detail=None):
            if step == "uploading" and detail:
                reporting.set()
                await asyncio.sleep(0.3)
            await super().progress(item, step, pct, detail)

    def send(*_a, before_chunk=None, **_kw):
        before_chunk(0)
        sent.append(0)
        return "YT_SHOULDNT"

    yt = MagicMock()
    yt.upload_video = MagicMock(side_effect=send)
    processor = _make_processor(
        tmp_path,
        work=_SlowReport(details={"reel-r": {"clips": [_make_clip(0, "game-A")]}}),
        youtube_uploader=yt,
    )
    run = asyncio.create_task(_drain(processor, _resume_reel()))
    for _ in range(500):
        if reporting.is_set():
            break
        await asyncio.sleep(0.01)
    assert reporting.is_set()
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    await asyncio.sleep(0.5)
    assert sent == []


@pytest.mark.asyncio
async def test_a_resume_cut_from_another_source_asks_the_first_cuts_session_and_tag(
    tmp_path, stub_trim_video, stub_combine_videos, monkeypatch
):
    """The first cut's upload was in flight when the service stopped; its source is gone by
    the resume, so the reel is cut again from another one (another render). The first cut's
    session is asked how it ended and its tag is searched, before anything is uploaded."""
    from video_grouper.task_processors import highlight_reel_processor as hrp

    _stage_recording(tmp_path, "game-A")
    first_source = tmp_path / "first.mp4"
    first_source.write_bytes(b"a" * 4000)
    later_source = tmp_path / "later.mp4"
    later_source.write_bytes(b"b" * 4000)
    clips = {"reel-r": [_make_clip(0, "game-A")]}
    monkeypatch.setattr(hrp, "reel_source_for", lambda *_a: str(first_source))

    def opens_then_stops(*_a, on_session=None, on_chunk_size=None, **_kw):
        on_chunk_size(1024 * 1024)
        on_session("https://upload.example/first-cut")
        raise asyncio.CancelledError()

    yt = MagicMock()
    yt.upload_video = MagicMock(side_effect=opens_then_stops)
    await _stopped_run(tmp_path, clips, yt)
    first = yt.upload_video.call_args.kwargs
    saved = hrp.load_render_receipt(str(tmp_path), "reel-r")
    assert saved["upload_chunk"] == 1024 * 1024  # kept with its session

    first_source.unlink()
    monkeypatch.setattr(hrp, "reel_source_for", lambda *_a: str(later_source))
    processor = _make_processor(tmp_path, work=_work(clips))
    await _drain(processor, _resume_reel())
    kw = processor.youtube_uploader.upload_video.call_args.kwargs
    assert kw["marker"] != first["marker"]  # another render
    assert [uri for uri, _size in kw["other_sessions"]] == [
        "https://upload.example/first-cut"
    ]
    assert kw["other_markers"] == (first["marker"],)
    assert kw["scan_waits"]  # searched patiently


def test_the_request_carries_over_until_ttt_takes_a_result():
    from video_grouper.task_processors import highlight_reel_processor as hrp

    first = hrp.receipt_for_render({}, "r1", "cuts")
    second = hrp.receipt_for_render(
        {**first, "upload_session": "https://s/1"}, "r2", "cuts"
    )
    assert second["request"] == first["request"]
    assert second["superseded"][-1]["request"] == first["request"]
    taken = hrp.receipt_for_render(
        {**second, "acknowledged_at": "2026-12-06T00:00:00+00:00"}, "r2", "cuts"
    )
    assert taken["request"] != first["request"]


def test_a_receipt_moved_aside_as_unreadable_keeps_its_cut(tmp_path):
    """The process moved a corrupt receipt aside and stopped before writing another: the reel
    folder doesn't become an orphan."""
    from video_grouper.task_processors import highlight_reel_processor as hrp

    reel = "00000000-0000-4000-8000-0000000000aa"
    folder = tmp_path / "highlights" / reel
    folder.mkdir(parents=True)
    (folder / "cut.mp4").write_bytes(b"x")
    receipts = tmp_path / "highlights" / "receipts"
    receipts.mkdir()
    (receipts / f"{reel}.json").write_text('{"upload_session": "https://s/1", "yo')
    assert hrp.load_render_receipt(str(tmp_path), reel) == {"unreadable": True}
    assert not (receipts / f"{reel}.json").exists()
    old = 10 * 86400
    os.utime(folder, (time.time() - old, time.time() - old))
    assert hrp.prune_highlight_cuts(str(tmp_path), 1, set()) == []
    assert (folder / "cut.mp4").exists()


@pytest.mark.asyncio
async def test_quota_spent_reading_the_channel_waits_for_the_reset(
    tmp_path, stub_trim_video, stub_combine_videos, monkeypatch
):
    from video_grouper.task_processors import highlight_reel_processor as hrp
    from video_grouper.utils.youtube_upload import YouTubeQuotaError

    monkeypatch.setattr(hrp, "seconds_to_quota_reset", lambda *_a: 50_000.0)

    _stage_recording(tmp_path, "game-A")
    yt = MagicMock()
    yt.channel_id = MagicMock(side_effect=YouTubeQuotaError("quotaExceeded"))
    work = _work({"reel-r": [_make_clip(0, "game-A")]})
    processor = _make_processor(tmp_path, work=work, youtube_uploader=yt)
    await _drain(processor, _resume_reel())
    yt.upload_video.assert_not_called()
    assert work.called("fail") == []
    assert processor._not_before["reel-r"] - time.monotonic() > 49_000  # the reset
