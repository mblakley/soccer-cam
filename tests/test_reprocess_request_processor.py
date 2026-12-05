"""Tests for the soccer-cam side of the cross-network reprocess flow.

The processor handles the discrete "claim + write marker" work, against the
work-source interface (FakeWorkSource). Cancel propagation + progress
reporting for in-flight rows are owned by TTTPoller — their tests live in
test_ttt_poller.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from video_grouper.integrations.work import REPROCESS
from video_grouper.integrations.work.fake import FakeWorkSource, WorkCall
from video_grouper.integrations.work.sources.ttt import TTTWorkSource
from video_grouper.task_processors.reprocess_request_processor import (
    ReprocessRequestProcessor,
)
from video_grouper.task_processors.tasks.ttt.reprocess_request_task import (
    ReprocessRequestTask,
)

_GROUP = "2026.06.06-15.01.33"


@pytest.fixture(autouse=True)
def mock_ffmpeg():  # noqa: PT004
    yield None


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004
    yield None


def _mk_processor(storage_path, work=None):
    return ReprocessRequestProcessor(
        storage_path=str(storage_path),
        config=MagicMock(),
        work=work,
        resource_manager=None,
    )


def _claimed(**over):
    row = {
        "id": "req-1",
        "status": "claimed",
        "recording_id": "rec-1",
        "stabilization_strength": "extreme",
        "skip_detect": True,
        "cancel_requested": False,
        "created_at": "2026-06-10T12:00:00Z",
        "requested_by": "user-uuid",
    }
    row.update(over)
    return row


def _mk_work(claimed=None, file_group=_GROUP, **kw):
    claimed = claimed if claimed is not None else _claimed()
    return FakeWorkSource(
        claims={"req-1": claimed},
        details={"req-1": {"recording": {"id": "rec-1", "file_group": file_group}}},
        **kw,
    )


def _seed_group(storage, file_group: str, state_status: str = "pipeline_complete"):
    g = storage / file_group
    g.mkdir(parents=True)
    (g / "state.json").write_text(json.dumps({"status": state_status}))
    return g


def _task(status="pending"):
    # As the queue lists it: the row, with its recording and status.
    return ReprocessRequestTask(
        ttt_id="req-1",
        payload={"id": "req-1", "recording_id": "rec-1", "status": status},
    )


# ---------------------------------------------------------------------------
# process_item happy path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_process_item_claims_and_writes_marker(tmp_path: Path):
    group = _seed_group(tmp_path, _GROUP)
    work = _mk_work()
    proc = _mk_processor(tmp_path, work)

    await proc.process_item(_task())

    # The recording first (is its footage here?), then the claim; a
    # stabilization request reports nothing more (the pipeline picks the
    # marker up).
    assert work.calls == [
        WorkCall("details", REPROCESS, "req-1"),
        WorkCall("claim", REPROCESS, "req-1"),
    ]
    local = json.loads((group / "reprocess_request.json").read_text())
    assert local["stabilization_strength"] == "extreme"
    assert local["skip_detect"] is True
    assert local["requested_by"] == "ttt:user-uuid"
    state = json.loads((group / "state.json").read_text())
    assert state["status"] == "pipeline_queued_reprocess"


@pytest.mark.asyncio
async def test_process_item_claim_failure_is_quiet(tmp_path: Path):
    """If another camera-manager won the claim race, process_item
    returns without writing anything — not a crash."""
    _seed_group(tmp_path, _GROUP)
    work = _mk_work(errors={"claim": RuntimeError("409 already claimed")})
    proc = _mk_processor(tmp_path, work)

    await proc.process_item(_task())

    assert not (tmp_path / _GROUP / "reprocess_request.json").exists()
    assert work.called("fail") == []


@pytest.mark.asyncio
async def test_process_item_lost_claim_is_quiet(tmp_path: Path):
    _seed_group(tmp_path, _GROUP)
    work = _mk_work()
    work.claims["req-1"] = None
    proc = _mk_processor(tmp_path, work)

    await proc.process_item(_task())

    assert not (tmp_path / _GROUP / "reprocess_request.json").exists()
    assert [c.verb for c in work.calls] == ["details", "claim"]


@pytest.mark.asyncio
async def test_footage_held_elsewhere_leaves_the_request_alone(tmp_path: Path):
    """Two installs (free launch audit finding 5): this one does not hold the
    recording's folder. It must neither claim nor fail the request, so the
    install that holds the footage still gets it."""
    work = _mk_work(_claimed(kind="restart", phases={"from_step": "upload"}))
    proc = _mk_processor(tmp_path, work)

    await proc.process_item(_task())

    assert [c.verb for c in work.calls] == ["details"]
    assert not any(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_own_request_whose_folder_is_gone_reports_failure(tmp_path: Path):
    """A request this install already claimed (TTT names the claiming
    install), whose folder has since gone: that one is ours to fail."""
    work = _mk_work(
        _claimed(
            kind="restart", phases={"from_step": "upload"}, claimed_machine_id="m-pk"
        )
    )
    proc = _mk_processor(tmp_path, work)

    await proc.process_item(_task(status="claimed"))

    (call,) = work.called("fail")
    assert call.id == "req-1"
    assert "no longer" in call.args[0].lower()


@pytest.mark.asyncio
async def test_in_flight_without_a_named_install_is_not_failed_here(tmp_path: Path):
    """Claimed before installs named themselves: it may be another install's
    request, so a missing folder here is no reason to fail it."""
    work = _mk_work(_claimed(kind="restart", phases={"from_step": "upload"}))
    proc = _mk_processor(tmp_path, work)

    await proc.process_item(_task(status="claimed"))

    assert work.called("fail") == []


@pytest.mark.asyncio
async def test_a_folder_without_state_is_not_the_footage(tmp_path: Path):
    """An empty or leftover folder of the same name does not hold the
    recording: the request is left for the install that does."""
    (tmp_path / _GROUP).mkdir()
    work = _mk_work(_claimed(kind="restart", phases={"from_step": "upload"}))
    proc = _mk_processor(tmp_path, work)

    await proc.process_item(_task())

    assert [c.verb for c in work.calls] == ["details"]


@pytest.mark.asyncio
async def test_process_item_recording_fetch_error_is_retried(tmp_path: Path):
    """TTT could not be asked about the recording: nothing is claimed or
    failed, and the queue retries the item."""
    _seed_group(tmp_path, _GROUP)
    work = _mk_work(errors={"details": RuntimeError("502")})
    proc = _mk_processor(tmp_path, work)

    with pytest.raises(RuntimeError):
        await proc.process_item(_task())

    assert work.called("claim") == []
    assert work.called("fail") == []
    assert not (tmp_path / _GROUP / "reprocess_request.json").exists()


@pytest.mark.asyncio
async def test_failure_report_error_is_logged_not_raised(tmp_path: Path):
    _seed_group(tmp_path, _GROUP)
    work = _mk_work(
        _claimed(kind="restart", phases={}), errors={"fail": RuntimeError("502")}
    )
    proc = _mk_processor(tmp_path, work)

    await proc.process_item(_task())  # must not raise

    assert len(work.called("fail")) == 1


@pytest.mark.asyncio
async def test_no_work_source_claims_nothing(tmp_path: Path):
    """With TTT off the processor has the Null work source: nothing to claim,
    nothing written."""
    _seed_group(tmp_path, _GROUP)
    proc = _mk_processor(tmp_path)

    await proc.process_item(_task())

    assert not (tmp_path / _GROUP / "reprocess_request.json").exists()


@pytest.mark.asyncio
async def test_through_the_ttt_work_source(tmp_path: Path):
    """Wiring: the recording is looked up from the listed row BEFORE the
    claim, the claim names this install, and a final status from claimed goes
    through running."""
    group = _seed_group(tmp_path, _GROUP)
    client = MagicMock()
    client.claim_reprocess_request.return_value = _claimed(kind="restart", phases={})
    client.get_camera_recording.return_value = {"id": "rec-1", "file_group": _GROUP}
    proc = _mk_processor(tmp_path, TTTWorkSource(client, SimpleNamespace()))

    await proc.process_item(_task())

    client.claim_reprocess_request.assert_called_once_with("req-1", None)
    client.get_camera_recording.assert_called_once_with("rec-1")
    assert [c.args for c in client.update_reprocess_status.call_args_list] == [
        ("req-1", "running", None, None),
        (
            "req-1",
            "failed",
            None,
            "restart request missing required from_step field",
        ),
    ]
    assert not (group / "reprocess_request.json").exists()


# ---------------------------------------------------------------------------
# add_work dedup
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_add_work_dedups_on_ttt_id(tmp_path: Path):
    proc = _mk_processor(tmp_path, FakeWorkSource())
    await proc.add_work(ReprocessRequestTask(ttt_id="r-1", payload={"id": "r-1"}))
    await proc.add_work(ReprocessRequestTask(ttt_id="r-1", payload={"id": "r-1"}))
    await proc.add_work(ReprocessRequestTask(ttt_id="r-2", payload={"id": "r-2"}))
    assert proc._queue.qsize() == 2


# ---------------------------------------------------------------------------
# Task round-trip
# ---------------------------------------------------------------------------


def test_task_round_trip():
    task = ReprocessRequestTask(ttt_id="r-1", payload={"id": "r-1", "x": "y"})
    data = task.serialize()
    assert data["task_type"] == "ttt_reprocess_request"
    restored = ReprocessRequestTask.deserialize(data)
    assert restored.ttt_id == "r-1"
    assert restored.payload == {"id": "r-1", "x": "y"}
