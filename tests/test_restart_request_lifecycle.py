"""A restart request's lifecycle on this side (free launch audit finding 5, 2026-12-05).

TTT moves a restart request pending -> claimed -> running -> completed | failed |
cancelled; this install moves it once it holds the request. The contract is in
team-tech-tools ``.claude/features/soccer-cam-integration/restart-requests.md``;
the decisions are recorded in ``training/docs/DECISIONS.md`` (2026-12-05).

Covered here, all against folders on disk and a fake work source (no camera,
no YouTube, no TTT; the real-TTT check is
``tests/integration/ttt/test_ttt_restart_request_lifecycle.py``):

- the request completes when the re-run reaches a new upload, not when the
  restart is applied; ``upload_blocked`` completes with that outcome;
- a Download restart fetches only what is missing, waits for an offline camera
  without failing, and fails when the camera no longer has the files;
- two installs: the one without the footage never claims or fails the owner's
  request, and the owner's folder is left alone;
- a lost response and a service restart: applied once, reported until acknowledged.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from video_grouper.integrations.work import REPROCESS, WorkItem
from video_grouper.integrations.work.fake import FakeWorkSource
from video_grouper.pipeline.reprocess import (
    apply_restart,
    restart_progress,
    restart_receipt,
    write_restart_receipt,
)
from video_grouper.task_processors.reprocess_request_processor import (
    ReprocessRequestProcessor,
)
from video_grouper.task_processors.tasks.ttt.reprocess_request_task import (
    ReprocessRequestTask,
)
from video_grouper.task_processors.ttt_poller import TTTPoller

_GROUP = "2026.12.05-10.00.00"


@pytest.fixture(autouse=True)
def mock_ffmpeg():  # noqa: PT004
    yield None


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004
    yield None


def _group(storage: Path, status: str, files: dict[str, dict] | None = None) -> Path:
    """A recording folder. ``files``: name -> {status, on_disk, failed_attempts, skip}."""
    g = storage / _GROUP
    g.mkdir(parents=True, exist_ok=True)
    entries = {}
    for name, f in (files or {}).items():
        path = g / name
        if f.get("on_disk"):
            path.write_bytes(b"x")
        entries[str(path)] = {
            "file_path": str(path),
            "status": f.get("status", "downloaded"),
            "skip": f.get("skip", False),
            "failed_attempts": f.get("failed_attempts", 0),
            "metadata": {},
        }
    (g / "state.json").write_text(json.dumps({"status": status, "files": entries}))
    return g


def _state(g: Path) -> dict:
    return json.loads((g / "state.json").read_text())


def _file_statuses(g: Path) -> dict[str, tuple[str, int]]:
    return {
        Path(k).name: (v["status"], v.get("failed_attempts", 0))
        for k, v in _state(g)["files"].items()
    }


def _set_files(g: Path, **by_name: tuple[str, int]) -> None:
    data = _state(g)
    for k, v in data["files"].items():
        if Path(k).name in by_name:
            v["status"], v["failed_attempts"] = by_name[Path(k).name]
    (g / "state.json").write_text(json.dumps(data))


# ---------------------------------------------------------------------------
# Download restart: fetch only what is missing
# ---------------------------------------------------------------------------


def test_download_restart_refetches_only_missing_files(tmp_path):
    g = _group(
        tmp_path,
        "upload_blocked",
        {
            "a.dav": {"on_disk": True},
            "b.dav": {"on_disk": False},  # cleaned up after combining
            "c.dav": {"on_disk": False, "status": "abandoned", "failed_attempts": 3},
            "d.dav": {"on_disk": False, "skip": True, "status": "skipped"},
        },
    )
    (g / "combined.mp4").write_bytes(b"old")

    info = apply_restart(g, "download", None, storage_path=tmp_path, requested_by="t")

    assert sorted(info["missing"]) == ["b.dav", "c.dav"]
    assert info["files"] == 3
    assert _file_statuses(g) == {
        "a.dav": ("downloaded", 0),
        "b.dav": ("pending", 0),
        "c.dav": ("pending", 0),
        "d.dav": ("skipped", 0),
    }
    assert _state(g)["status"] == "pending"
    assert not (g / "combined.mp4").exists()
    assert (g / "a.dav").exists()


def test_download_restart_with_everything_on_disk_recombines(tmp_path):
    g = _group(tmp_path, "complete", {"a.dav": {"on_disk": True}})
    info = apply_restart(g, "download", None, storage_path=tmp_path, requested_by="t")
    assert info == {"missing": [], "files": 1}
    assert _state(g)["status"] == "downloaded"


def _download_receipt(g: Path) -> dict:
    info = apply_restart(g, "download", None, storage_path=g.parent, requested_by="t")
    return write_restart_receipt(g, "r1", from_step="download", applied=True, **info)


def test_offline_camera_waits_and_never_fails(tmp_path):
    """The camera is usually at the field or off: the download processor leaves
    the file pending without a strike, and the request keeps running."""
    g = _group(tmp_path, "complete", {"a.dav": {"on_disk": True}, "b.dav": {}})
    receipt = _download_receipt(g)
    assert restart_progress(g, receipt) == {
        "status": "running",
        "step": "waiting for camera",
        "error": None,
        "outcome": None,
    }
    _set_files(g, **{"b.dav": ("downloading", 0)})
    assert restart_progress(g, receipt)["step"] == "download"


def test_camera_no_longer_has_the_files_fails(tmp_path):
    g = _group(tmp_path, "complete", {"a.dav": {}, "b.dav": {}, "c.dav": {}})
    receipt = _download_receipt(g)
    _set_files(g, **{"a.dav": ("abandoned", 1), "b.dav": ("abandoned", 1)})
    progress = restart_progress(g, receipt)
    assert progress["status"] == "failed"
    assert progress["error"] == "Camera no longer has 2 of 3 files"


def test_download_error_after_the_camera_answered_fails(tmp_path):
    g = _group(tmp_path, "complete", {"a.dav": {}})
    receipt = _download_receipt(g)
    _set_files(g, **{"a.dav": ("download_failed", 1)})
    progress = restart_progress(g, receipt)
    assert progress["status"] == "failed"
    assert "a.dav" in progress["error"]


# ---------------------------------------------------------------------------
# Completion means a new upload
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "local, expected",
    [
        ("pipeline_complete", ("running", "upload", None)),  # before the upload
        ("complete", ("completed", None, "uploaded")),
        ("archived", ("completed", None, "uploaded")),
        ("upload_blocked", ("completed", None, "upload_blocked")),
        ("pipeline_cancelled", ("cancelled", None, None)),
        ("combine_failed", ("failed", None, None)),
        ("trim_failed", ("failed", None, None)),
        ("combined", ("running", "trim", None)),
    ],
)
def test_progress_by_local_status(tmp_path, local, expected):
    g = _group(tmp_path, local)
    p = restart_progress(g, {"from_step": "upload", "applied": True})
    assert (p["status"], p["step"], p["outcome"]) == expected
    if p["status"] == "failed":
        assert p["error"]


def test_failed_pipeline_step_names_the_step(tmp_path):
    g = _group(tmp_path, "pipeline_failed")
    (g / "pipeline_state.json").write_text(
        json.dumps({"steps": [{"step_id": "render", "status": "failed", "error": "x"}]})
    )
    p = restart_progress(g, {"from_step": "render", "applied": True})
    assert (p["status"], p["error"]) == ("failed", "render: x")


# ---------------------------------------------------------------------------
# Two installs: the wrong install leaves the owner's request and footage alone
# ---------------------------------------------------------------------------


def _processor(storage: Path, work) -> ReprocessRequestProcessor:
    return ReprocessRequestProcessor(
        storage_path=str(storage), config=MagicMock(), work=work, resource_manager=None
    )


def _restart_row(**over) -> dict:
    row = {
        "id": "r1",
        "kind": "restart",
        "status": "pending",
        "recording_id": "rec-1",
        "phases": {"from_step": "upload", "config_preset": None},
        "cancel_requested": False,
    }
    row.update(over)
    return row


def _task(row: dict) -> ReprocessRequestTask:
    return ReprocessRequestTask(ttt_id=row["id"], payload=row)


def _work(claim) -> FakeWorkSource:
    return FakeWorkSource(
        claims={"r1": claim},
        details={"r1": {"recording": {"id": "rec-1", "file_group": _GROUP}}},
    )


@pytest.mark.asyncio
async def test_two_installs_only_the_owner_takes_the_request(tmp_path):
    owner_storage = tmp_path / "field-laptop"
    other_storage = tmp_path / "home-pc"
    other_storage.mkdir()
    owner = _group(owner_storage, "upload_blocked", {"a.dav": {"on_disk": True}})
    before = {p.name: p.read_bytes() for p in owner.iterdir()}

    # The install without the footage: looks, does not claim, does not fail.
    other_work = _work(_restart_row(status="claimed"))
    await _processor(other_storage, other_work).process_item(_task(_restart_row()))
    assert [c.verb for c in other_work.calls] == ["details"]
    assert list(other_storage.iterdir()) == []
    assert {p.name: p.read_bytes() for p in owner.iterdir()} == before

    # The owner: claims, applies once, reports running.
    owner_work = _work(_restart_row(status="claimed"))
    await _processor(owner_storage, owner_work).process_item(_task(_restart_row()))
    assert [c.verb for c in owner_work.calls] == ["details", "claim", "progress"]
    assert _state(owner)["status"] == "pipeline_complete"
    assert (owner / "a.dav").exists()


@pytest.mark.asyncio
async def test_same_folder_name_on_the_wrong_install_is_refused_by_ttt(tmp_path):
    """Another install with a folder of the same name: TTT refuses its claim
    (the request is for the install that downloaded the recording), so it
    neither applies nor fails anything."""
    g = _group(tmp_path, "complete", {"a.dav": {"on_disk": True}})
    work = _work(None)  # 409 from TTT: the source returns None
    await _processor(tmp_path, work).process_item(_task(_restart_row()))
    assert [c.verb for c in work.calls] == ["details", "claim"]
    assert _state(g)["status"] == "complete"
    assert restart_receipt(g, "r1") is None


# ---------------------------------------------------------------------------
# Lost responses and service restarts (the poller's side)
# ---------------------------------------------------------------------------


def _poller(storage: Path, work, processor) -> TTTPoller:
    config = MagicMock()
    config.ttt.enabled = True
    ttt = MagicMock()
    ttt.ensure_signed_in.return_value = True
    return TTTPoller(
        storage_path=str(storage),
        config=config,
        ttt_client=ttt,
        work=work,
        reprocess_request_processor=processor,
    )


def _queue_proc():
    p = MagicMock()
    p.add_work = AsyncMock()
    return p


def _in_flight(status="running", **over) -> WorkItem:
    row = _restart_row(status=status, **over)
    return WorkItem(REPROCESS, "r1", row, status)


def _listing(item: WorkItem, **kw) -> FakeWorkSource:
    return FakeWorkSource(
        [item],
        details={"r1": {"recording": {"id": "rec-1", "file_group": _GROUP}}},
        **kw,
    )


@pytest.mark.asyncio
async def test_claimed_but_never_applied_is_handed_to_the_processor(tmp_path):
    """The service stopped (or the claim's response was lost) between claim and
    apply: the claimed row comes back in the listing and is applied then."""
    _group(tmp_path, "upload_blocked")
    proc = _queue_proc()
    work = _listing(_in_flight("claimed"))
    await _poller(tmp_path, work, proc).discover_work()
    (task,) = [c.args[0] for c in proc.add_work.await_args_list]
    assert task.ttt_id == "r1"
    assert work.called("progress") == []


@pytest.mark.asyncio
async def test_applied_restart_is_not_applied_again_after_a_service_restart(tmp_path):
    g = _group(tmp_path, "pipeline_complete")
    write_restart_receipt(g, "r1", from_step="upload", applied=True)
    proc = _queue_proc()
    work = _listing(_in_flight("claimed"))
    await _poller(tmp_path, work, proc).discover_work()
    proc.add_work.assert_not_called()
    (call,) = work.called("progress")
    assert call.args[0] == "upload"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "local, outcome", [("complete", "uploaded"), ("upload_blocked", "upload_blocked")]
)
async def test_new_upload_completes_the_request_with_its_outcome(
    tmp_path, local, outcome
):
    g = _group(tmp_path, local)
    write_restart_receipt(g, "r1", from_step="upload", applied=True)
    work = _listing(_in_flight("running", current_step="upload"))
    poller = _poller(tmp_path, work, _queue_proc())
    await poller.discover_work()
    (call,) = work.called("complete")
    assert call.args == ({"outcome": outcome},)
    assert restart_receipt(g, "r1")["reported"] == "completed"
    assert "r1" not in poller._reprocess_tracked


@pytest.mark.asyncio
async def test_lost_final_report_is_sent_again(tmp_path):
    g = _group(tmp_path, "complete")
    write_restart_receipt(g, "r1", from_step="upload", applied=True)
    failing = _listing(
        _in_flight("running"), errors={"complete": RuntimeError("timeout")}
    )
    poller = _poller(tmp_path, failing, _queue_proc())
    clock = [1000.0]
    poller._clock = lambda: clock[0]
    await poller.discover_work()
    assert restart_receipt(g, "r1").get("reported") is None
    assert "r1" in poller._reprocess_tracked  # still in flight: listed again

    # A minute later TTT still shows it running; the report goes again.
    poller.work = _listing(_in_flight("running"))
    clock[0] += TTTPoller.IN_FLIGHT_SECONDS
    await poller.discover_work()
    assert len(poller.work.called("complete")) == 1
    assert restart_receipt(g, "r1")["reported"] == "completed"


@pytest.mark.asyncio
async def test_cancel_while_waiting_for_the_camera_settles_the_request(tmp_path):
    g = _group(tmp_path, "complete", {"a.dav": {}})
    receipt = _download_receipt(g)
    assert restart_progress(g, receipt)["step"] == "waiting for camera"
    work = _listing(_in_flight("running", cancel_requested=True))
    await _poller(tmp_path, work, _queue_proc()).discover_work()
    assert len(work.called("cancelled")) == 1
    assert not (g / "cancel_request.json").exists()


@pytest.mark.asyncio
async def test_cancel_while_a_step_runs_asks_the_runner_to_stop(tmp_path):
    g = _group(tmp_path, "trimmed")
    write_restart_receipt(g, "r1", from_step="render", applied=True)
    (g / "pipeline_state.json").write_text(
        json.dumps({"steps": [{"step_id": "render", "status": "running"}]})
    )
    work = _listing(_in_flight("running", cancel_requested=True, current_step="render"))
    await _poller(tmp_path, work, _queue_proc()).discover_work()
    assert (g / "cancel_request.json").exists()
    assert work.called("cancelled") == []


# ---------------------------------------------------------------------------
# Review follow-ups (2026-12-05)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancelled_before_it_was_applied_leaves_the_recording(tmp_path):
    """Claimed, then the service stopped, then the manager cancelled: on the
    next start the restart is reported cancelled and never applied."""
    g = _group(tmp_path, "complete", {"a.dav": {"on_disk": True}})
    (g / "combined.mp4").write_bytes(b"keep")
    row = _restart_row(
        status="claimed", cancel_requested=True, phases={"from_step": "download"}
    )
    work = _work(row)
    await _processor(tmp_path, work).process_item(_task(row))
    assert len(work.called("cancelled")) == 1
    assert _state(g)["status"] == "complete"
    assert (g / "combined.mp4").exists()
    assert restart_receipt(g, "r1").get("applied") is not True


@pytest.mark.asyncio
async def test_a_final_verdict_is_kept_until_ttt_has_it(tmp_path):
    """A download failed after the camera answered, but the report was lost;
    meanwhile the download is retried. The failure is what gets reported."""
    g = _group(tmp_path, "complete", {"a.dav": {}})
    _download_receipt(g)
    _set_files(g, **{"a.dav": ("download_failed", 1)})
    poller = _poller(
        tmp_path,
        _listing(_in_flight("running"), errors={"fail": RuntimeError("timeout")}),
        _queue_proc(),
    )
    clock = [1000.0]
    poller._clock = lambda: clock[0]
    await poller.discover_work()
    assert restart_receipt(g, "r1")["verdict"]["status"] == "failed"

    _set_files(g, **{"a.dav": ("downloading", 1)})  # the retry started
    poller.work = _listing(_in_flight("running"))
    clock[0] += TTTPoller.IN_FLIGHT_SECONDS
    await poller.discover_work()
    (call,) = poller.work.called("fail")
    assert "a.dav" in call.args[0]
    assert poller.work.called("progress") == []


def test_a_folder_that_lost_its_state_fails_the_restart(tmp_path):
    g = _group(tmp_path, "pipeline_complete")
    (g / "state.json").unlink()
    p = restart_progress(g, {"from_step": "upload", "applied": True})
    assert p["status"] == "failed"
    assert "state.json" in p["error"]


@pytest.mark.asyncio
async def test_a_removed_folder_is_looked_up_again(tmp_path):
    g = _group(tmp_path, "pipeline_complete")
    write_restart_receipt(g, "r1", from_step="upload", applied=True)
    proc = _queue_proc()
    poller = _poller(tmp_path, _listing(_in_flight("running")), proc)
    clock = [1000.0]
    poller._clock = lambda: clock[0]
    await poller.discover_work()
    assert poller._reprocess_tracked["r1"] == g

    for f in g.iterdir():
        f.unlink()
    g.rmdir()
    poller.work = _listing(_in_flight("running"))
    clock[0] += TTTPoller.IN_FLIGHT_SECONDS
    await poller.discover_work()
    # Gone: the processor gets it, and reports the missing folder to TTT.
    assert len(proc.add_work.await_args_list) == 1
    assert "r1" not in poller._reprocess_tracked
