"""Restart requests against the real TTT handler (free launch audit finding 5, 2026-12-05).

Two installs of the same camera manager share one TTT account: A downloaded the
recording (its footage is in A's folder), B did not. Driven through the real
soccer-cam classes (TTTApiClient, TTTWorkSource, ReprocessRequestProcessor,
TTTPoller) against a local TTT stack; recording folders are simulated on disk
(no camera, no YouTube upload: the upload's end is written into ``state.json``).

Needs a local TTT backend + Supabase with the seed data (see conftest.py); skips
otherwise.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from video_grouper.api_integrations.ttt_api import TTTApiError
from video_grouper.integrations.work.sources.ttt import TTTWorkSource
from video_grouper.task_processors.reprocess_request_processor import (
    ReprocessRequestProcessor,
)
from video_grouper.task_processors.tasks.ttt.reprocess_request_task import (
    ReprocessRequestTask,
)
from video_grouper.task_processors.ttt_poller import TTTPoller

from .conftest import CAMERA_ID, TEAM_ID

pytestmark = pytest.mark.integration


def _register_recording(client, machine_id: str | None) -> tuple[str, str]:
    ts = datetime.now(UTC)
    group = f"restart-test-{ts.strftime('%Y%m%d%H%M%S%f')}"
    (rec,) = client.register_recordings(
        CAMERA_ID,
        TEAM_ID,
        [
            {
                "file_name": f"{group}.mp4",
                "file_group": group,
                "file_size_bytes": 1024,
                "duration_seconds": 60.0,
                "recording_start": ts.isoformat(),
                "recording_end": ts.isoformat(),
            }
        ],
        machine_id=machine_id,
    )
    return rec["id"], group


def _restart(client, recording_id: str, from_step: str = "upload") -> dict:
    return client._request(
        "POST",
        f"{client.api_base_url}/api/camera-recordings/{recording_id}/restart",
        json={"from_step": from_step},
    )


def _history(client, recording_id: str) -> list[dict]:
    return client._request(
        "GET",
        f"{client.api_base_url}/api/camera-recordings/{recording_id}/reprocess-requests",
    )


def _request(client, recording_id: str, request_id: str) -> dict:
    return next(r for r in _history(client, recording_id) if r["id"] == request_id)


def _folder(storage: Path, group: str, status: str) -> Path:
    g = storage / group
    g.mkdir(parents=True)
    (g / "state.json").write_text(json.dumps({"status": status}))
    (g / "combined.mp4").write_bytes(b"footage")
    return g


class _Install:
    """One soccer-cam install: its own id, storage and work source."""

    def __init__(self, client, storage: Path, name: str):
        self.id = str(uuid.uuid4())
        self.name = name
        self.storage = storage
        storage.mkdir(parents=True, exist_ok=True)
        client.register_machine(self.id, name)
        self.work = TTTWorkSource(client, MagicMock(), machine_id=self.id)
        self.processor = ReprocessRequestProcessor(
            storage_path=str(storage),
            config=MagicMock(),
            work=self.work,
            resource_manager=None,
        )
        config = MagicMock()
        config.ttt.enabled = True
        ttt = MagicMock()
        ttt.ensure_signed_in.return_value = True
        self.poller = TTTPoller(
            storage_path=str(storage),
            config=config,
            ttt_client=ttt,
            work=self.work,
            reprocess_request_processor=self.processor,
        )

    async def take(self, request_id: str) -> None:
        """Process the request as this install's queue would, from its listing."""
        (item,) = [
            i for i in await self.work.pending(["reprocess"]) if i.id == request_id
        ]
        await self.processor.process_item(
            ReprocessRequestTask(ttt_id=item.id, payload=item.payload)
        )

    async def listed(self) -> set[str]:
        return {i.id for i in await self.work.pending(["reprocess"])}


@pytest.fixture
def installs(ttt_client, tmp_path):
    return (
        _Install(ttt_client, tmp_path / "a", "Restart test: field laptop"),
        _Install(ttt_client, tmp_path / "b", "Restart test: home PC"),
    )


@pytest.mark.asyncio
async def test_restart_completes_on_the_owning_install_only(ttt_client, installs):
    a, b = installs
    rec_id, group = _register_recording(ttt_client, a.id)
    owner = _folder(a.storage, group, "upload_blocked")
    # Worst case on B: a folder of the same name (another copy, or a clash).
    stray = _folder(b.storage, group, "complete")

    req = _restart(ttt_client, rec_id)
    assert req["status"] == "pending"
    assert req["target_machine_name"] in (None, a.name)  # create returns the row

    # B is not offered it, and a direct claim from B is refused (409).
    assert req["id"] not in await b.listed()
    with pytest.raises(TTTApiError) as refused:
        ttt_client.claim_reprocess_request(req["id"], b.id)
    assert refused.value.status_code == 409
    row = _request(ttt_client, rec_id, req["id"])
    assert (row["status"], row["error_message"]) == ("pending", None)
    assert row["target_machine_name"] == a.name
    assert json.loads((stray / "state.json").read_text())["status"] == "complete"

    # A takes it: claimed, applied once, running (the upload queued again).
    await a.take(req["id"])
    row = _request(ttt_client, rec_id, req["id"])
    assert row["status"] == "running"
    assert (
        json.loads((owner / "state.json").read_text())["status"] == "pipeline_complete"
    )

    # Before the upload: still running, now that the poller reports.
    await a.poller.discover_work()
    assert _request(ttt_client, rec_id, req["id"])["status"] == "running"

    # The upload ends blocked by YouTube: completed, with that outcome.
    (owner / "state.json").write_text(json.dumps({"status": "upload_blocked"}))
    a.poller._listed_at = None  # list now rather than in a minute
    a.poller._work_watch = MagicMock(due=MagicMock(return_value=True))
    await a.poller.discover_work()
    row = _request(ttt_client, rec_id, req["id"])
    assert (row["status"], row["outcome"]) == ("completed", "upload_blocked")

    # The final report again (its response was lost): accepted, nothing changes.
    ttt_client.update_reprocess_status(
        req["id"], "completed", outcome="uploaded", machine_id=a.id
    )
    again = _request(ttt_client, rec_id, req["id"])
    assert (again["status"], again["outcome"], again["completed_at"]) == (
        "completed",
        "upload_blocked",
        row["completed_at"],
    )

    # Settled: another restart can be asked for; cancelled before anyone claims.
    second = _restart(ttt_client, rec_id)
    cancelled = ttt_client._request(
        "POST",
        f"{ttt_client.api_base_url}/api/reprocess-requests/{second['id']}/cancel",
    )
    assert cancelled["status"] == "cancelled"


@pytest.mark.asyncio
async def test_legacy_recording_is_adopted_by_the_install_with_the_footage(
    ttt_client, installs
):
    a, b = installs
    rec_id, group = _register_recording(ttt_client, None)  # no install recorded
    owner = _folder(a.storage, group, "complete")

    req = _restart(ttt_client, rec_id)
    assert req["id"] in await b.listed()  # untargeted: every install sees it

    # B has no footage: it leaves the request alone (it used to fail it).
    await b.take(req["id"])
    row = _request(ttt_client, rec_id, req["id"])
    assert (row["status"], row["error_message"]) == ("pending", None)
    assert list(b.storage.iterdir()) == []

    await a.take(req["id"])
    assert _request(ttt_client, rec_id, req["id"])["status"] == "running"
    assert (
        json.loads((owner / "state.json").read_text())["status"] == "pipeline_complete"
    )

    # Adopted: the next request for this recording is A's alone.
    ttt_client.update_reprocess_status(
        req["id"], "completed", outcome="uploaded", machine_id=a.id
    )
    nxt = _restart(ttt_client, rec_id)
    assert _request(ttt_client, rec_id, nxt["id"])["target_machine_name"] == a.name
    assert nxt["id"] not in await b.listed()
    ttt_client._request(
        "POST", f"{ttt_client.api_base_url}/api/reprocess-requests/{nxt['id']}/cancel"
    )
