"""Tests for the periodic YouTube token health check."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from video_grouper.task_processors.youtube_token_health_processor import (
    YouTubeTokenHealthProcessor,
)
from video_grouper.utils.config import create_default_config

_EXISTS = "video_grouper.task_processors.youtube_token_health_processor.os.path.exists"
_ENSURE = "video_grouper.utils.youtube_upload.ensure_valid_token"


def _proc(tmp_path, *, enabled=True, ntfy=None):
    config = create_default_config(tmp_path / "config.ini", str(tmp_path))
    config.youtube.enabled = enabled
    return YouTubeTokenHealthProcessor(str(tmp_path), config, ntfy_service=ntfy)


@pytest.mark.asyncio
async def test_noop_when_youtube_disabled(tmp_path):
    proc = _proc(tmp_path, enabled=False)
    with patch(_ENSURE) as m:
        await proc.discover_work()
    m.assert_not_called()


@pytest.mark.asyncio
async def test_noop_when_not_connected(tmp_path):
    proc = _proc(tmp_path, enabled=True)
    with patch(_EXISTS, return_value=False), patch(_ENSURE) as m:
        await proc.discover_work()
    m.assert_not_called()


@pytest.mark.asyncio
async def test_valid_token_clears_flag(tmp_path):
    proc = _proc(tmp_path, enabled=True)
    with (
        patch(_EXISTS, return_value=True),
        patch(_ENSURE, return_value=(True, "ok")),
        patch("video_grouper.web.auth_status.clear_auth_needed") as clear,
        patch("video_grouper.web.auth_status.write_auth_needed") as write,
    ):
        await proc.discover_work()
    clear.assert_called_once_with(str(tmp_path), "youtube")
    write.assert_not_called()


@pytest.mark.asyncio
async def test_invalid_token_flags_and_notifies(tmp_path):
    ntfy = MagicMock()
    ntfy.send_notification = AsyncMock()
    proc = _proc(tmp_path, enabled=True, ntfy=ntfy)
    with (
        patch(_EXISTS, return_value=True),
        patch(_ENSURE, return_value=(False, "expired")),
        patch("video_grouper.web.auth_status.write_auth_needed") as write,
        patch("video_grouper.web.auth_status.clear_auth_needed") as clear,
    ):
        await proc.discover_work()
    write.assert_called_once_with(str(tmp_path), "youtube", "expired")
    clear.assert_not_called()
    ntfy.send_notification.assert_awaited_once()
