"""Unit tests for MomentApiClient with mocked httpx."""

from contextlib import aclosing
from unittest.mock import AsyncMock, MagicMock, Mock

import httpx
import pytest
import pytest_asyncio

from video_grouper.api_integrations.moment_api_client import (
    MomentApiClient,
    _SessionAuth,
)


@pytest_asyncio.fixture
async def client():
    """Create a MomentApiClient with a mocked httpx transport."""
    c = MomentApiClient.__new__(MomentApiClient)
    c._base_url = "http://test:8000"
    c._client = AsyncMock()
    c._allow_legacy_pending = True
    yield c


def _ok_response(json_data, status_code=200):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data
    resp.raise_for_status = MagicMock()
    return resp


def _error_response(status_code=500):
    resp = MagicMock()
    resp.status_code = status_code
    resp.raise_for_status = MagicMock(
        side_effect=httpx.HTTPStatusError("error", request=MagicMock(), response=resp)
    )
    return resp


@pytest.mark.asyncio
async def test_shared_sign_in_auth_reads_the_current_token_for_every_request():
    auth = _SessionAuth(Mock(side_effect=["first", "refresh", None]))
    for token in ("first", "refresh"):
        request = httpx.Request("GET", "http://example.test/api/moment-tags")
        async with aclosing(auth.async_auth_flow(request)) as flow:
            prepared = await anext(flow)
        assert prepared.headers["Authorization"] == f"Bearer {token}"

    request = httpx.Request("GET", "http://example.test/api/moment-tags")
    with pytest.raises(httpx.RequestError, match="sign-in is unavailable"):
        await anext(auth.async_auth_flow(request))
    assert "Authorization" not in request.headers


# ---------------------------------------------------------------------------
# get_game_session_by_dir
# ---------------------------------------------------------------------------


class TestGetGameSessionByDir:
    @pytest.mark.asyncio
    async def test_returns_first_match(self, client):
        client._client.get.return_value = _ok_response(
            [{"id": "gs-1", "recording_group_dir": "2026-01-15"}]
        )
        result = await client.get_game_session_by_dir("2026-01-15")
        assert result["id"] == "gs-1"
        client._client.get.assert_called_once()

    @pytest.mark.asyncio
    async def test_returns_none_when_empty(self, client):
        client._client.get.return_value = _ok_response([])
        result = await client.get_game_session_by_dir("nonexistent")
        assert result is None

    @pytest.mark.asyncio
    async def test_returns_none_on_error(self, client):
        client._client.get.return_value = _error_response()
        result = await client.get_game_session_by_dir("test")
        assert result is None
        assert client.error_count == 1  # an error, not "no session"


# ---------------------------------------------------------------------------
# get_pending_tags
# ---------------------------------------------------------------------------


class TestGetPendingTags:
    @pytest.mark.asyncio
    async def test_returns_tags(self, client):
        tags = [{"id": "t1"}, {"id": "t2"}]
        client._client.get.return_value = _ok_response(tags)
        result = await client.get_pending_tags("gs-1")
        assert len(result) == 2
        assert all(tag["retry_safe_clip"] for tag in result)
        assert client._client.get.call_args.args == (
            "/api/internal/moment-tags/pending-clips",
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status_code", [404, 405])
    async def test_uses_legacy_queue_when_server_does_not_have_the_route(
        self, client, status_code
    ):
        tags = [{"id": "legacy"}]
        client._client.get.side_effect = [
            _error_response(status_code),
            _ok_response([*tags, {"id": "private", "goal_sentiment": "improvement"}]),
        ]
        assert await client.get_pending_tags("gs-1") == tags
        assert client._client.get.call_args.kwargs["params"]["pending_offset"] == "true"

    @pytest.mark.asyncio
    async def test_normal_install_waits_for_a_server_that_supports_clip_retries(
        self, client
    ):
        client._allow_legacy_pending = False
        client._client.get.return_value = _error_response(405)
        assert await client.get_pending_tags("gs-1") == []
        client._client.get.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status_code", [403, 500])
    async def test_returns_empty_on_error(self, client, status_code):
        client._client.get.return_value = _error_response(status_code)
        result = await client.get_pending_tags("gs-1")
        assert result == []
        client._client.get.assert_awaited_once()


# ---------------------------------------------------------------------------
# update_tag_offset
# ---------------------------------------------------------------------------


class TestSyncPresses:
    @pytest.mark.asyncio
    async def test_returns_the_presses_of_the_recording(self, client):
        client._client.get.return_value = _ok_response([{"id": "a1"}])
        assert await client.get_sync_presses("gs1") == [{"id": "a1"}]
        client._client.get.assert_awaited_once_with(
            "/api/internal/sync-anchors", params={"game_session_id": "gs1"}
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status_code", [403, 404, 405])
    async def test_a_server_without_the_route_has_none(self, client, status_code):
        client._client.get.return_value = _error_response(status_code)
        assert await client.get_sync_presses("gs1") == []
        assert client.error_count == 0

    @pytest.mark.asyncio
    async def test_an_error_is_counted(self, client):
        client._client.get.return_value = _error_response(500)
        assert await client.get_sync_presses("gs1") == []
        assert client.error_count == 1

    @pytest.mark.asyncio
    async def test_saves_only_what_it_is_given(self, client):
        client._client.patch.return_value = _ok_response({})
        assert await client.update_sync_press("a1", status="failed")
        client._client.patch.assert_awaited_once_with(
            "/api/internal/sync-anchors/a1", json={"status": "failed"}
        )
        client._client.patch.return_value = _error_response(500)
        assert not await client.update_sync_press("a1", status="failed")
        assert client.error_count == 1


class TestUpdateTagOffset:
    @pytest.mark.asyncio
    async def test_updates_both_offsets(self, client):
        client._client.patch.return_value = _ok_response(
            {"id": "t1", "video_offset_seconds": 120.0, "trimmed_offset_seconds": 90.0}
        )
        result = await client.update_tag_offset("t1", 120.0, 90.0)
        assert result["video_offset_seconds"] == 120.0
        call_args = client._client.patch.call_args
        payload = call_args.kwargs["json"]
        assert payload["video_offset_seconds"] == 120.0
        assert payload["trimmed_offset_seconds"] == 90.0

    @pytest.mark.asyncio
    async def test_updates_video_offset_only(self, client):
        client._client.patch.return_value = _ok_response({"id": "t1"})
        await client.update_tag_offset("t1", 60.0)
        payload = client._client.patch.call_args.kwargs["json"]
        assert "trimmed_offset_seconds" not in payload


# ---------------------------------------------------------------------------
# create_clip
# ---------------------------------------------------------------------------


class TestCreateClip:
    @pytest.mark.asyncio
    async def test_creates_clip(self, client):
        client._client.post.return_value = _ok_response(
            {"id": "c1", "status": "pending"}
        )
        result = await client.create_clip("t1", "gs-1", 85.0, 115.0, 30.0)
        assert result["id"] == "c1"

    @pytest.mark.asyncio
    async def test_returns_none_on_error(self, client):
        client._client.post.return_value = _error_response()
        result = await client.create_clip("t1", "gs-1")
        assert result is None


# ---------------------------------------------------------------------------
# update_clip
# ---------------------------------------------------------------------------


class TestUpdateClip:
    @pytest.mark.asyncio
    async def test_updates_status(self, client):
        client._client.patch.return_value = _ok_response(
            {"id": "c1", "status": "ready"}
        )
        result = await client.update_clip("c1", status="ready", youtube_video_id="yt1")
        assert result["status"] == "ready"
