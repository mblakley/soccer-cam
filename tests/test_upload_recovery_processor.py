"""UploadRecoveryProcessor: which groups get a YouTube upload queued."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from video_grouper.task_processors.upload_recovery_processor import (
    UploadRecoveryProcessor,
)


@pytest.fixture(autouse=True)
def mock_file_system():
    yield None


def _group(storage, name, state):
    g = storage / name
    g.mkdir()
    (g / "state.json").write_text(json.dumps(state), encoding="utf-8")
    return g


def _processor(storage):
    cfg = MagicMock()
    cfg.youtube.enabled = True
    upload = MagicMock()
    upload.add_work = AsyncMock()
    return UploadRecoveryProcessor(str(storage), cfg, upload), upload


def _queued(upload):
    return sorted(c.args[0].group_dir for c in upload.add_work.await_args_list)


@pytest.mark.asyncio
async def test_failed_processing_still_recovers_the_full_field_upload(tmp_path):
    _group(tmp_path, "failed_not_uploaded", {"status": "pipeline_failed"})
    _group(
        tmp_path,
        "failed_uploaded",
        {"status": "pipeline_failed", "uploaded_videos": {"raw": "ID"}},
    )
    _group(tmp_path, "done", {"status": "pipeline_complete"})
    _group(tmp_path, "running", {"status": "trimmed"})
    proc, upload = _processor(tmp_path)
    await proc.discover_work()
    assert _queued(upload) == ["done", "failed_not_uploaded"]


@pytest.mark.asyncio
async def test_a_group_completed_by_a_retry_is_queued_again(tmp_path):
    """Recovered once for its full-field video while failed, then again once a
    retry completes processing: the processed video still has to go up."""
    g = _group(tmp_path, "game", {"status": "pipeline_failed"})
    proc, upload = _processor(tmp_path)
    await proc.discover_work()
    await proc.discover_work()
    assert _queued(upload) == ["game"]

    (g / "state.json").write_text(
        json.dumps({"status": "pipeline_complete", "uploaded_videos": {"raw": "ID"}}),
        encoding="utf-8",
    )
    await proc.discover_work()
    assert _queued(upload) == ["game", "game"]
