"""Tests for TTTPoller — the single polling entrypoint that asks the work
source (IWorkSource) for new work and enqueues it onto each kind's
QueueProcessor. Tested against the interface (FakeWorkSource); the TTT
mapping is tested in tests/integrations/work/test_ttt_work_source.py."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from video_grouper.integrations.work import (
    CLIP,
    HIGHLIGHT_REEL,
    PROCESS_RECORDING,
    REPROCESS,
    WorkItem,
)
from video_grouper.integrations.work.fake import FakeWorkSource
from video_grouper.models import DirectoryState
from video_grouper.pipeline.stabilization_publication import (
    bind_upload,
    note_page_published,
    prepare_publication,
    read_publication,
    record_outcome,
    record_upload,
)
from video_grouper.task_processors.tasks.clip.clip_request_task import (
    ClipRequestTask,
)
from video_grouper.task_processors.tasks.ttt.highlight_reel_task import (
    HighlightReelTask,
)
from video_grouper.task_processors.tasks.ttt.reprocess_request_task import (
    ReprocessRequestTask,
)
from video_grouper.task_processors.tasks.ttt.ttt_job_task import TTTJobTask
from video_grouper.task_processors.ttt_poller import TTTPoller


@pytest.fixture(autouse=True)
def mock_ffmpeg():  # noqa: PT004
    yield None


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004
    yield None


def _mk_config(*, ttt_enabled: bool = True, camera_id: str | None = None):
    cfg = MagicMock()
    cfg.ttt.enabled = ttt_enabled
    cfg.ttt.camera_id = camera_id
    cfg.ttt.machine_name = "test"
    cfg.pipeline.is_active.return_value = False
    cfg.camera.type = "dahua"
    cfg.camera.device_ip = "127.0.0.1"
    return cfg


def _mk_ttt(authenticated: bool = True):
    c = MagicMock()
    c.ensure_signed_in.return_value = authenticated
    return c


def _mk_processor():
    p = MagicMock()
    p.add_work = AsyncMock()
    return p


def _mk_poller(tmp_path, work, ttt=None, *, ttt_enabled=True, **procs):
    return TTTPoller(
        storage_path=str(tmp_path),
        config=_mk_config(ttt_enabled=ttt_enabled),
        ttt_client=ttt if ttt is not None else _mk_ttt(),
        work=work,
        **procs,
    )


def _enqueued(processor):
    return [call.args[0] for call in processor.add_work.await_args_list]


# ---------------------------------------------------------------------------
# One pending() per tick, dispatched by kind
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_each_kind_is_enqueued_on_its_processor(tmp_path):
    work = FakeWorkSource(
        [
            WorkItem(CLIP, "c1", {"id": "c1", "segments": []}),
            WorkItem(CLIP, "c2", {"id": "c2"}),
            WorkItem(HIGHLIGHT_REEL, "r1", {"id": "r1"}),
            WorkItem(PROCESS_RECORDING, "j1", {"id": "j1"}),
            WorkItem(REPROCESS, "rp1", {"id": "rp1"}),
        ]
    )
    procs = {
        "clip_request_processor": _mk_processor(),
        "highlight_reel_processor": _mk_processor(),
        "ttt_job_processor": _mk_processor(),
        "reprocess_request_processor": _mk_processor(),
    }
    poller = _mk_poller(tmp_path, work, **procs)

    await poller.discover_work()

    assert len(work.pending_kinds) == 1  # one pending() per tick
    clips = _enqueued(procs["clip_request_processor"])
    assert all(isinstance(t, ClipRequestTask) for t in clips)
    assert [t.ttt_id for t in clips] == ["c1", "c2"]
    assert clips[0].payload == {"id": "c1", "segments": []}
    (reel,) = _enqueued(procs["highlight_reel_processor"])
    assert isinstance(reel, HighlightReelTask) and reel.ttt_id == "r1"
    (job,) = _enqueued(procs["ttt_job_processor"])
    assert isinstance(job, TTTJobTask) and job.ttt_id == "j1"
    (rp,) = _enqueued(procs["reprocess_request_processor"])
    assert isinstance(rp, ReprocessRequestTask) and rp.ttt_id == "rp1"


@pytest.mark.asyncio
async def test_only_wired_kinds_are_asked_for(tmp_path):
    work = FakeWorkSource()
    poller = _mk_poller(
        tmp_path,
        work,
        clip_request_processor=_mk_processor(),
        reprocess_request_processor=_mk_processor(),
    )
    await poller.discover_work()
    assert [sorted(k) for k in work.pending_kinds] == [sorted([CLIP, REPROCESS])]


@pytest.mark.asyncio
async def test_no_wired_kinds_means_no_poll(tmp_path):
    work = FakeWorkSource()
    poller = _mk_poller(tmp_path, work)
    await poller.discover_work()
    assert work.pending_kinds == []


@pytest.mark.asyncio
async def test_null_work_source_by_default(tmp_path):
    p_clip = _mk_processor()
    poller = TTTPoller(
        storage_path=str(tmp_path),
        config=_mk_config(),
        ttt_client=_mk_ttt(),
        clip_request_processor=p_clip,
    )
    await poller.discover_work()
    p_clip.add_work.assert_not_called()


# ---------------------------------------------------------------------------
# Isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_one_kind_raising_does_not_starve_others(tmp_path, caplog):
    work = FakeWorkSource(
        [WorkItem(CLIP, "c1", {"id": "c1"}), WorkItem(HIGHLIGHT_REEL, "r1", {})]
    )
    p_clip = _mk_processor()
    p_clip.add_work.side_effect = RuntimeError("kaboom")
    p_hl = _mk_processor()
    poller = _mk_poller(
        tmp_path, work, clip_request_processor=p_clip, highlight_reel_processor=p_hl
    )

    await poller.discover_work()

    assert any("clip" in rec.message and "c1" in rec.message for rec in caplog.records)
    p_hl.add_work.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_listing_still_refreshes_the_schedule(tmp_path, caplog):
    work = FakeWorkSource(errors={"pending": RuntimeError("down")})
    schedule = MagicMock()
    poller = _mk_poller(
        tmp_path,
        work,
        clip_request_processor=_mk_processor(),
        schedule_service=schedule,
    )
    await poller.discover_work()
    assert any("work poll raised" in rec.message for rec in caplog.records)
    schedule.refresh.assert_called_once()


@pytest.mark.asyncio
async def test_cancelled_error_propagates(tmp_path):
    work = FakeWorkSource(errors={"pending": asyncio.CancelledError()})
    poller = _mk_poller(tmp_path, work, clip_request_processor=_mk_processor())
    with pytest.raises(asyncio.CancelledError):
        await poller.discover_work()


# ---------------------------------------------------------------------------
# The schedule refresh keeps the TTT gate; device-link calls are not here
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_job_feature_makes_no_device_link_calls(tmp_path):
    # Announcing the install + its check-in live in DeviceLinkProcessor
    # (tests/test_device_link_processor.py).
    ttt = _mk_ttt()
    work = FakeWorkSource([WorkItem(PROCESS_RECORDING, "j1", {"id": "j1"})])
    p_job = _mk_processor()
    poller = _mk_poller(tmp_path, work, ttt, ttt_job_processor=p_job)

    await poller.discover_work()

    ttt.register_service.assert_not_called()
    ttt.check_in.assert_not_called()
    p_job.add_work.assert_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled, authenticated", [(False, True), (True, False)])
async def test_ttt_calls_skipped_without_a_ttt_session(
    tmp_path, enabled, authenticated
):
    ttt = _mk_ttt(authenticated=authenticated)
    schedule = MagicMock()
    poller = _mk_poller(
        tmp_path,
        FakeWorkSource(),
        ttt,
        ttt_enabled=enabled,
        ttt_job_processor=_mk_processor(),
        schedule_service=schedule,
    )
    await poller.discover_work()
    schedule.refresh.assert_not_called()


@pytest.mark.asyncio
async def test_poll_schedule_calls_refresh_when_set(tmp_path):
    schedule_service = MagicMock()
    schedule_service.refresh.return_value = True
    poller = TTTPoller(
        storage_path=str(tmp_path),
        config=_mk_config(),
        ttt_client=_mk_ttt(),
        schedule_service=schedule_service,
    )
    await poller._poll_schedule()
    schedule_service.refresh.assert_called_once()


@pytest.mark.asyncio
async def test_poll_schedule_noop_when_none(tmp_path):
    poller = TTTPoller(
        storage_path=str(tmp_path),
        config=_mk_config(),
        ttt_client=_mk_ttt(),
    )
    # Should not raise and should be a no-op
    await poller._poll_schedule()


# ---------------------------------------------------------------------------
# Reprocess in-flight: cancel + progress reporting
# ---------------------------------------------------------------------------

_GROUP = "2026.06.06-15.01.33"


def _seed_reprocess(storage, state_status: str, running_step: str | None = None):
    g = storage / _GROUP
    g.mkdir(parents=True)
    (g / "state.json").write_text(json.dumps({"status": state_status}))
    if running_step:
        (g / "pipeline_state.json").write_text(
            json.dumps({"steps": [{"step_id": running_step, "status": "running"}]})
        )
    return g


def _in_flight(status="running", **payload):
    return WorkItem(
        REPROCESS,
        "rp1",
        {"id": "rp1", "status": status, "recording_id": "rec-1", **payload},
        status,
    )


def _reprocess_work(item, **kw):
    return FakeWorkSource(
        [item],
        details={"rp1": {"recording": {"id": "rec-1", "file_group": _GROUP}}},
        **kw,
    )


@pytest.mark.asyncio
async def test_reprocess_cancel_writes_marker(tmp_path):
    group = _seed_reprocess(tmp_path, "running")
    work = _reprocess_work(_in_flight(cancel_requested=True))
    p_rp = _mk_processor()
    poller = _mk_poller(tmp_path, work, reprocess_request_processor=p_rp)

    await poller.discover_work()

    assert (group / "cancel_request.json").exists()
    p_rp.add_work.assert_not_called()


@pytest.mark.asyncio
async def test_reprocess_progress_reports_the_running_step(tmp_path):
    _seed_reprocess(tmp_path, "processing", running_step="stabilize")
    work = _reprocess_work(_in_flight("claimed", cancel_requested=False))
    poller = _mk_poller(tmp_path, work, reprocess_request_processor=_mk_processor())

    await poller.discover_work()

    (call,) = work.called("progress")
    assert (call.kind, call.id, call.args[0]) == (REPROCESS, "rp1", "stabilize")
    assert poller._reprocess_tracked["rp1"] == tmp_path / _GROUP


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "local, verb, args",
    [
        ("pipeline_complete", "complete", ({},)),
        ("pipeline_cancelled", "cancelled", ()),
        ("pipeline_failed", "fail", ("render blew up",)),
    ],
)
async def test_reprocess_terminal_local_state_is_reported_and_untracked(
    tmp_path, local, verb, args
):
    group = _seed_reprocess(tmp_path, local)
    (group / "pipeline_state.json").write_text(
        json.dumps(
            {
                "steps": [
                    {"step_id": "render", "status": "failed", "error": "render blew up"}
                ]
            }
        )
        if verb == "fail"
        else "{}"
    )
    work = _reprocess_work(_in_flight())
    poller = _mk_poller(tmp_path, work, reprocess_request_processor=_mk_processor())

    await poller.discover_work()

    (call,) = work.called(verb)
    assert call.id == "rp1" and call.args == args
    assert "rp1" not in poller._reprocess_tracked


@pytest.mark.asyncio
async def test_stabilization_completes_only_after_the_recording_shows_the_new_video(
    tmp_path,
):
    group = _seed_reprocess(tmp_path, "pipeline_complete")
    (group / "reprocess_request.json").write_text(
        json.dumps({"request_id": "rp1", "stabilization_strength": "heavy"}),
        encoding="utf-8",
    )
    state_path = group / "state.json"
    state = json.loads(state_path.read_bytes())
    state["uploaded_videos"] = {"raw": "full-field", "processed": "previous-video"}
    prepare_publication(
        state,
        "rp1",
        {"output_path": "rendered.mp4", "output_sha256": "test-identity"},
        upload=True,
    )
    state_path.write_text(json.dumps(state), encoding="utf-8")
    assert state["uploaded_videos"] == {"raw": "full-field"}

    async def check(remote_video):
        work = FakeWorkSource(
            [_in_flight()],
            details={
                "rp1": {
                    "recording": {
                        "id": "rec-1",
                        "file_group": _GROUP,
                        "youtube_video_id": remote_video,
                    }
                }
            },
        )
        poller = _mk_poller(tmp_path, work, reprocess_request_processor=_mk_processor())
        await poller.discover_work()
        return work.called("complete")

    assert await check("previous-video") == []
    publication = read_publication(group)
    assert publication is not None
    # The previous video, or an upload this attempt did not record, never
    # publishes the request.
    assert not record_outcome(
        group, publication, status="published", video_id="previous-video"
    )
    state["uploaded_videos"]["processed"] = "new-video"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    # A receipt this attempt did not bind when it was saved is not its upload.
    assert not record_outcome(
        group, publication, status="published", video_id="new-video"
    )
    assert not record_upload(group, publication, "new-video")
    DirectoryState(str(group)).record_uploaded_video(
        "processed",
        "new-video",
        on_write=lambda data: bind_upload(data, publication, "new-video"),
    )
    assert record_upload(group, publication, "new-video")
    publication = read_publication(group)
    assert publication is not None
    assert record_outcome(group, publication, status="published", video_id="new-video")
    # The group completes only once the game's publication is saved (the
    # upload processor does that); the request waits for that and for TTT.
    assert json.loads(state_path.read_bytes())["status"] == "pipeline_complete"
    assert await check("new-video") == []
    assert note_page_published(group, "new-video")
    # Saved for delivery but not delivered yet: still waiting.
    outbox = tmp_path / "ttt" / "recording-publications.json"
    outbox.parent.mkdir()
    outbox.write_text(
        json.dumps({"k": {"request": {"recording_group_dir": group.name}}}),
        encoding="utf-8",
    )
    assert await check("new-video") == []
    outbox.write_text("{}", encoding="utf-8")
    assert await check("previous-video") == []
    (call,) = await check("new-video")
    assert call.args == ({"outcome": "uploaded"},)


@pytest.mark.asyncio
async def test_reprocess_unchanged_status_is_not_reported(tmp_path):
    _seed_reprocess(tmp_path, "processing", running_step="stabilize")
    work = _reprocess_work(_in_flight("running"))
    poller = _mk_poller(tmp_path, work, reprocess_request_processor=_mk_processor())

    await poller.discover_work()

    assert work.called("progress") == []


@pytest.mark.asyncio
async def test_reprocess_report_failure_keeps_tracking(tmp_path):
    _seed_reprocess(tmp_path, "pipeline_complete")
    work = _reprocess_work(_in_flight(), errors={"complete": RuntimeError("502")})
    poller = _mk_poller(tmp_path, work, reprocess_request_processor=_mk_processor())

    await poller.discover_work()

    assert poller._reprocess_tracked["rp1"] == tmp_path / _GROUP


@pytest.mark.asyncio
async def test_reprocess_unresolvable_recording_does_nothing(tmp_path):
    # No local group dir for the recording's file_group.
    work = _reprocess_work(_in_flight(cancel_requested=True))
    poller = _mk_poller(tmp_path, work, reprocess_request_processor=_mk_processor())

    await poller.discover_work()

    assert [c.verb for c in work.calls] == ["details", "details"]
    assert poller._reprocess_tracked == {}


@pytest.mark.asyncio
async def test_reprocess_other_statuses_are_ignored(tmp_path):
    work = FakeWorkSource([_in_flight("completed"), _in_flight("")])
    p_rp = _mk_processor()
    poller = _mk_poller(tmp_path, work, reprocess_request_processor=p_rp)

    await poller.discover_work()

    p_rp.add_work.assert_not_called()
    assert work.calls == []


@pytest.mark.asyncio
async def test_an_expired_ttt_token_is_refreshed_for_the_schedule(tmp_path):
    from tests.integrations.expired_ttt import ExpiredTTTSession

    session = ExpiredTTTSession(str(tmp_path))
    schedule = MagicMock()
    poller = _mk_poller(
        tmp_path,
        FakeWorkSource(),
        session.client,
        ttt_job_processor=_mk_processor(),
        schedule_service=schedule,
    )
    await poller.discover_work()
    schedule.refresh.assert_called_once()
    assert session.refreshes == 1


# ---------------------------------------------------------------------------
# Listing only when something may be new
# ---------------------------------------------------------------------------


def _gated(tmp_path, work, **kwargs):
    from video_grouper.integrations.device_link import RemoteChanges

    changes = RemoteChanges()
    changes.note(work=1, schedule=1)
    clock = [1000.0]
    poller = _mk_poller(tmp_path, work, changes=changes, **kwargs)
    poller._clock = lambda: clock[0]
    poller._work_watch = changes.watch("work", clock=lambda: clock[0])
    return poller, changes, clock


@pytest.mark.asyncio
async def test_work_is_listed_at_start_up_and_then_only_on_a_change(tmp_path):
    work = FakeWorkSource()
    poller, changes, clock = _gated(
        tmp_path, work, clip_request_processor=_mk_processor()
    )
    for _ in range(100):  # however many ticks: nothing new, nothing asked
        await poller.discover_work()
        clock[0] += 10
    assert len(work.pending_kinds) == 1

    changes.note(work=2, schedule=None)
    await poller.discover_work()
    await poller.discover_work()
    assert len(work.pending_kinds) == 2


@pytest.mark.asyncio
async def test_an_incomplete_listing_is_retried_after_a_wait(tmp_path):
    work = FakeWorkSource()
    work.last_pending_complete = False  # e.g. one kind failed to list
    poller, _, clock = _gated(tmp_path, work, clip_request_processor=_mk_processor())
    await poller.discover_work()
    clock[0] += 59
    await poller.discover_work()
    assert len(work.pending_kinds) == 1  # not every tick
    clock[0] += 1
    work.last_pending_complete = True
    await poller.discover_work()
    assert len(work.pending_kinds) == 2
    clock[0] += 3600
    await poller.discover_work()
    assert len(work.pending_kinds) == 2  # it worked: seen


@pytest.mark.asyncio
async def test_a_raising_listing_is_retried_after_a_wait(tmp_path):
    work = FakeWorkSource(errors={"pending": RuntimeError("down")})
    poller, _, clock = _gated(tmp_path, work, clip_request_processor=_mk_processor())
    await poller.discover_work()
    await poller.discover_work()
    assert len(work.pending_kinds) == 1
    clock[0] += 60
    await poller.discover_work()
    assert len(work.pending_kinds) == 2


def _recording(storage, name, status):
    group = storage / name
    group.mkdir(exist_ok=True)
    (group / "state.json").write_text(json.dumps({"status": status}))


@pytest.mark.asyncio
async def test_work_waiting_for_footage_is_listed_again_when_a_recording_changes(
    tmp_path,
):
    """Footage turning up here moves nothing on the other end: a reel or clip
    request this install could not serve is listed again when a local
    recording changes (trimmed, rendered), at most once a minute."""
    _recording(tmp_path, "2026.01.01-10.00.00", "combined")
    work = FakeWorkSource([WorkItem(HIGHLIGHT_REEL, "r1", {"id": "r1"})])
    poller, _, clock = _gated(tmp_path, work, highlight_reel_processor=_mk_processor())
    await poller.discover_work()
    clock[0] += 60
    await poller.discover_work()
    assert len(work.pending_kinds) == 1  # nothing changed here

    _recording(tmp_path, "2026.01.01-10.00.00", "trimmed")
    clock[0] += 30
    await poller.discover_work()
    assert len(work.pending_kinds) == 1  # looked at no more than once a minute
    clock[0] += 30
    await poller.discover_work()
    assert len(work.pending_kinds) == 2


@pytest.mark.asyncio
async def test_no_listed_work_means_local_changes_ask_nothing(tmp_path):
    _recording(tmp_path, "2026.01.01-10.00.00", "combined")
    work = FakeWorkSource()
    poller, _, clock = _gated(tmp_path, work, highlight_reel_processor=_mk_processor())
    await poller.discover_work()
    _recording(tmp_path, "2026.01.01-10.00.00", "trimmed")
    clock[0] += 120
    await poller.discover_work()
    assert len(work.pending_kinds) == 1


@pytest.mark.asyncio
async def test_a_reprocess_in_flight_is_listed_every_minute(tmp_path):
    from pathlib import Path

    work = FakeWorkSource()
    poller, _, clock = _gated(
        tmp_path, work, reprocess_request_processor=_mk_processor()
    )
    await poller.discover_work()
    assert poller.has_work_in_flight() is False
    poller._reprocess_tracked["rp1"] = Path(tmp_path)
    assert poller.has_work_in_flight() is True
    clock[0] += 59
    await poller.discover_work()
    assert len(work.pending_kinds) == 1
    clock[0] += 1
    await poller.discover_work()
    assert len(work.pending_kinds) == 2


@pytest.mark.asyncio
async def test_a_reel_whose_result_never_reached_ttt_is_listed_every_minute(tmp_path):
    """nothing on the other end moves the work counter for it, so the
    install lists again while the reel processor tracks one, and stops once a complete
    listing no longer holds it."""
    reels = _mk_processor()
    unsettled = {"reel-1"}
    reels.unsettled_reels = lambda: set(unsettled)
    reels.forget_unlisted = lambda listed: unsettled.intersection_update(listed)
    work = FakeWorkSource()
    poller, _, clock = _gated(tmp_path, work, highlight_reel_processor=reels)
    await poller.discover_work()
    assert len(work.pending_kinds) == 1
    assert unsettled == set()  # the listing didn't hold it

    unsettled.add("reel-1")
    clock[0] += poller.IN_FLIGHT_SECONDS - 1
    await poller.discover_work()
    assert len(work.pending_kinds) == 1
    clock[0] += 1
    await poller.discover_work()
    assert len(work.pending_kinds) == 2


@pytest.mark.asyncio
async def test_the_schedule_is_refreshed_only_when_due(tmp_path):
    ttt = _mk_ttt()
    schedule = MagicMock()
    schedule.refresh_due.return_value = False
    poller = _mk_poller(tmp_path, FakeWorkSource(), ttt, schedule_service=schedule)
    await poller.discover_work()
    schedule.refresh.assert_not_called()
    ttt.ensure_signed_in.assert_not_called()  # not even the session gate
    schedule.refresh_due.return_value = True
    await poller.discover_work()
    schedule.refresh.assert_called_once()


@pytest.mark.asyncio
async def test_the_schedule_due_check_does_not_block_the_event_loop(tmp_path):
    """refresh_due reads the session, whose lock a renewal (a network call)
    may hold: it runs off the event loop, so everything else keeps going."""
    import threading

    released = threading.Event()
    waited = []

    def refresh_due():
        waited.append(released.wait(2))  # held up, as by a renewal in flight
        return False

    schedule = MagicMock()
    schedule.refresh_due.side_effect = refresh_due
    poller = _mk_poller(tmp_path, FakeWorkSource(), schedule_service=schedule)
    tick = asyncio.create_task(poller.discover_work())
    await asyncio.sleep(0.05)  # the loop is free while the check waits
    released.set()
    await tick
    assert waited == [True]


@pytest.mark.asyncio
async def test_another_account_signing_in_lists_its_work(tmp_path):
    """The counter is per account: a new account whose counter happens to
    equal the last one's still gets its work listed; the same account and
    counter stays quiet. The last account's tracked requests are dropped."""
    from pathlib import Path

    work = FakeWorkSource()
    poller, changes, clock = _gated(
        tmp_path, work, reprocess_request_processor=_mk_processor()
    )
    changes.note(work=1, schedule=1, account="a")
    await poller.discover_work()
    changes.note(work=1, schedule=1, account="a")
    await poller.discover_work()
    assert len(work.pending_kinds) == 1

    poller._reprocess_tracked["rp-a"] = Path(tmp_path)
    changes.note(work=1, schedule=1, account="b")  # same sum on its side
    await poller.discover_work()
    assert len(work.pending_kinds) == 2
    assert poller.has_work_in_flight() is False
    clock[0] += 3600
    await poller.discover_work()
    assert len(work.pending_kinds) == 2


@pytest.mark.asyncio
async def test_a_reprocess_request_no_longer_listed_is_untracked(tmp_path):
    """Finished or deleted on the other end: it stops keeping this install
    active and listing every minute."""
    _seed_reprocess(tmp_path, "processing", running_step="stabilize")
    work = _reprocess_work(_in_flight("claimed"))
    poller, _, clock = _gated(
        tmp_path, work, reprocess_request_processor=_mk_processor()
    )
    await poller.discover_work()
    assert poller.has_work_in_flight() is True

    work.items = []  # gone from the queue
    clock[0] += poller.IN_FLIGHT_SECONDS
    await poller.discover_work()
    assert poller.has_work_in_flight() is False
    listed = len(work.pending_kinds)
    clock[0] += 3600
    await poller.discover_work()
    assert len(work.pending_kinds) == listed


@pytest.mark.asyncio
async def test_a_reprocess_request_is_kept_when_the_listing_failed(tmp_path):
    from video_grouper.integrations.work.fake import FakeWorkSource as _Fake

    class _Incomplete(_Fake):
        async def pending(self, kinds=None):
            items = await super().pending(kinds)
            self.last_pending_complete = not self.fail
            return [] if self.fail else items

    _seed_reprocess(tmp_path, "processing", running_step="stabilize")
    work = _Incomplete(
        [_in_flight("claimed")],
        details={"rp1": {"recording": {"id": "rec-1", "file_group": _GROUP}}},
    )
    work.fail = False
    poller, _, clock = _gated(
        tmp_path, work, reprocess_request_processor=_mk_processor()
    )
    await poller.discover_work()
    work.fail = True
    clock[0] += poller.IN_FLIGHT_SECONDS
    await poller.discover_work()
    assert poller.has_work_in_flight() is True  # unknown is not "gone"


@pytest.mark.asyncio
async def test_a_game_video_restored_without_a_status_change_lists_work_again(
    tmp_path,
):
    """The trimmed video of a ``complete`` game was missing and is put back:
    no status changes, but the reel waiting for it is listed again."""
    from pathlib import Path

    from video_grouper.models import MatchInfo
    from video_grouper.utils.paths import get_trimmed_video_path

    name = "2026.01.01-10.00.00"
    _recording(tmp_path, name, "complete")
    group = tmp_path / name
    (group / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Flash\nopponent_team_name = IYSA\n"
        "location = home\nstart_time_offset = 00:05:00\n"
    )
    info = MatchInfo.from_file(str(group / "match_info.ini"))
    raw = Path(
        get_trimmed_video_path(str(group), info, str(tmp_path), create_dir=False)
    )
    raw.parent.mkdir(parents=True, exist_ok=True)

    work = FakeWorkSource([WorkItem(HIGHLIGHT_REEL, "r1", {"id": "r1"})])
    poller, _, clock = _gated(tmp_path, work, highlight_reel_processor=_mk_processor())
    await poller.discover_work()
    clock[0] += 60
    await poller.discover_work()
    assert len(work.pending_kinds) == 1

    raw.write_bytes(b"\x00" * 16)  # restored; state.json untouched
    clock[0] += 60
    await poller.discover_work()
    assert len(work.pending_kinds) == 2


@pytest.mark.asyncio
async def test_with_reels_wired_work_is_listed_again_after_the_maximum_age(tmp_path):
    """A render that stopped on another computer is moved on only when its reel is read: TTT
    lapses leases on reads, with no scheduler, and the lapse changes no counter until then.
    So nothing announcing a change is no reason never to list again."""
    work = FakeWorkSource()
    poller, _, clock = _gated(tmp_path, work, highlight_reel_processor=_mk_processor())
    await poller.discover_work()
    assert len(work.pending_kinds) == 1
    clock[0] += poller.MAX_LISTING_AGE_SECONDS - 1
    await poller.discover_work()
    assert len(work.pending_kinds) == 1
    clock[0] += 1
    await poller.discover_work()
    assert len(work.pending_kinds) == 2


# ---------------------------------------------------------------------------
# Remote processing is opt-in per team (TTT): pending work of an opted-out
# team stays queued there, so it is not enqueued here
# ---------------------------------------------------------------------------


def _opt_out_ttt(
    opted_out: set[str] | None = None, *, teams: tuple[str, ...] = ("t-out",)
):
    ttt = _mk_ttt()
    opted_out = opted_out or {"t-out"}
    ttt.get_team_assignments.return_value = [
        {
            "camera_manager_id": f"cm-{team}",
            "team_id": team,
            "team_name": team,
            "remote_processing_opt_in": team not in opted_out,
        }
        for team in teams
    ]
    return ttt


@pytest.mark.asyncio
async def test_pending_work_of_an_opted_out_team_is_not_enqueued(tmp_path):
    work = FakeWorkSource(
        [
            WorkItem(CLIP, "c1", {"id": "c1", "team_id": "t-out"}),
            WorkItem(CLIP, "c2", {"id": "c2", "team_id": "t-in"}),
        ]
    )
    p_clip = _mk_processor()
    poller = _mk_poller(tmp_path, work, _opt_out_ttt(), clip_request_processor=p_clip)

    await poller.discover_work()

    assert [t.ttt_id for t in _enqueued(p_clip)] == ["c2"]


@pytest.mark.asyncio
async def test_work_of_an_opted_out_team_is_gated_for_every_kind(tmp_path):
    work = FakeWorkSource(
        [
            WorkItem(PROCESS_RECORDING, "j1", {"id": "j1", "team_id": "t-out"}),
            WorkItem(
                REPROCESS,
                "rp1",
                {"id": "rp1", "team_id": "t-out"},
                "pending",
            ),
        ]
    )
    p_job = _mk_processor()
    p_rp = _mk_processor()
    poller = _mk_poller(
        tmp_path,
        work,
        _opt_out_ttt(),
        ttt_job_processor=p_job,
        reprocess_request_processor=p_rp,
    )

    await poller.discover_work()

    p_job.add_work.assert_not_called()
    p_rp.add_work.assert_not_called()


@pytest.mark.asyncio
async def test_pending_work_gated_by_the_row_source_team(tmp_path):
    """An exact-recording clip request names its team only in its source."""
    work = FakeWorkSource(
        [
            WorkItem(
                CLIP,
                "c1",
                {
                    "id": "c1",
                    "recording_source": {"recording_id": "rec-1", "team_id": "t-out"},
                },
            ),
        ]
    )
    p_clip = _mk_processor()
    poller = _mk_poller(tmp_path, work, _opt_out_ttt(), clip_request_processor=p_clip)

    await poller.discover_work()

    p_clip.add_work.assert_not_called()


@pytest.mark.asyncio
async def test_in_flight_clip_of_an_opted_out_team_still_resumes(tmp_path):
    """An in-progress clip request is finished even after the opt-out: the
    listing hands it to the install that claimed it (its row says so)."""
    work = FakeWorkSource(
        [
            WorkItem(
                CLIP, "c1", {"id": "c1", "team_id": "t-out", "status": "in_progress"}
            )
        ]
    )
    p_clip = _mk_processor()
    poller = _mk_poller(tmp_path, work, _opt_out_ttt(), clip_request_processor=p_clip)

    await poller.discover_work()

    assert [t.ttt_id for t in _enqueued(p_clip)] == ["c1"]


@pytest.mark.asyncio
async def test_in_flight_reprocess_of_an_opted_out_team_is_not_held(tmp_path, caplog):
    """A reprocess request this install claimed comes back to resume
    (cancel + progress reporting inline, never queued): the opt-out does not
    hold it, and handling it raises nothing."""
    work = FakeWorkSource(
        [WorkItem(REPROCESS, "rp1", {"id": "rp1", "team_id": "t-out"}, "running")]
    )
    p_rp = _mk_processor()
    poller = _mk_poller(
        tmp_path, work, _opt_out_ttt(), reprocess_request_processor=p_rp
    )

    await poller.discover_work()

    p_rp.add_work.assert_not_called()  # in-flight rows are inline, not queued
    assert not any("held" in rec.message for rec in caplog.records)
    assert not any(
        "raised; other work unaffected" in rec.message for rec in caplog.records
    )


@pytest.mark.asyncio
async def test_a_listing_without_team_attributable_pending_work_is_not_looked_up(
    tmp_path,
):
    """A reel row names no team (TTT holds those back itself), so the
    assignments are not fetched: idle installs keep their polling budget."""
    work = FakeWorkSource([WorkItem(HIGHLIGHT_REEL, "r1", {"id": "r1"})])
    ttt = _mk_ttt()
    poller = _mk_poller(tmp_path, work, ttt, highlight_reel_processor=_mk_processor())

    await poller.discover_work()

    ttt.get_team_assignments.assert_not_called()
    assert len(_enqueued(poller._processors[HIGHLIGHT_REEL])) == 1


@pytest.mark.asyncio
async def test_an_unavailable_assignments_lookup_gates_nothing(tmp_path):
    ttt = _mk_ttt()
    ttt.get_team_assignments.side_effect = RuntimeError("down")
    work = FakeWorkSource([WorkItem(CLIP, "c1", {"id": "c1", "team_id": "t-out"})])
    p_clip = _mk_processor()
    poller = _mk_poller(tmp_path, work, ttt, clip_request_processor=p_clip)

    await poller.discover_work()

    assert [t.ttt_id for t in _enqueued(p_clip)] == ["c1"]


@pytest.mark.asyncio
async def test_assignments_without_the_flag_gate_nothing(tmp_path):
    """An older TTT (no flag on its assignments) behaves as before: the work
    flows."""
    ttt = _mk_ttt()
    ttt.get_team_assignments.return_value = [
        {"camera_manager_id": "cm-1", "team_id": "t-out", "team_name": "Team"}
    ]
    work = FakeWorkSource([WorkItem(CLIP, "c1", {"id": "c1", "team_id": "t-out"})])
    p_clip = _mk_processor()
    poller = _mk_poller(tmp_path, work, ttt, clip_request_processor=p_clip)

    await poller.discover_work()

    assert [t.ttt_id for t in _enqueued(p_clip)] == ["c1"]


@pytest.mark.asyncio
async def test_no_ttt_client_gates_nothing(tmp_path):
    work = FakeWorkSource([WorkItem(CLIP, "c1", {"id": "c1", "team_id": "t-out"})])
    p_clip = _mk_processor()
    poller = TTTPoller(
        storage_path=str(tmp_path),
        config=_mk_config(),
        ttt_client=None,
        work=work,
        clip_request_processor=p_clip,
    )

    await poller.discover_work()

    assert [t.ttt_id for t in _enqueued(p_clip)] == ["c1"]
