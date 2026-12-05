"""
API client for the team-tech-tools moment tagging endpoints.

Authenticates with a TTT user JWT (the camera manager who owns this
soccer-cam install). The TTT side enforces authorization by verifying the
caller is a camera_manager for the team that owns each tag's game_session.
Worker PATCH lives under /api/internal/moment-tags/{id} (no feature-flag
gate, per the api-namespaces convention in TTT).
"""

import asyncio
import logging
from collections.abc import AsyncGenerator, Callable
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# Timeout for all requests (seconds)
REQUEST_TIMEOUT = 30.0


class _SessionAuth(httpx.Auth):
    def __init__(self, get_token: Callable[[], str | None]) -> None:
        self._get_token = get_token

    async def async_auth_flow(
        self, request: httpx.Request
    ) -> AsyncGenerator[httpx.Request, httpx.Response]:
        token = await asyncio.to_thread(self._get_token)
        if not token:
            raise httpx.RequestError("TTT sign-in is unavailable", request=request)
        request.headers["Authorization"] = f"Bearer {token}"
        yield request


class MomentApiClient:
    """HTTP client for the team-tech-tools moment tagging API."""

    # Requests that failed (and were answered as "nothing"), so a caller can
    # tell an empty answer from an error.
    error_count = 0

    def __init__(
        self,
        api_base_url: str,
        bearer_token: str = "",
        *,
        get_token: Callable[[], str | None] | None = None,
        allow_legacy_pending: bool = True,
    ):
        """
        Args:
            api_base_url: TTT API root (e.g., https://app.example.com)
            bearer_token: TTT user JWT for the camera-manager account that
                owns this soccer-cam install. The TTT route authorizes via
                the camera_managers table (caller must be on the team that
                owns each tag's game_session).
            get_token: Token provider for the shared, refreshing device sign-in.
            allow_legacy_pending: Opt into the old pending-offset protocol.
        """
        self._base_url = api_base_url.rstrip("/")
        self._allow_legacy_pending = allow_legacy_pending
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers={"Authorization": f"Bearer {bearer_token}"}
            if bearer_token
            else None,
            auth=_SessionAuth(get_token) if get_token else None,
            timeout=REQUEST_TIMEOUT,
        )

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()

    # ------------------------------------------------------------------
    # Game sessions
    # ------------------------------------------------------------------

    async def get_game_session_by_dir(
        self, recording_group_dir: str
    ) -> dict[str, Any] | None:
        """Find a game session by its recording_group_dir."""
        try:
            resp = await self._client.get(
                "/api/game-sessions",
                params={"recording_group_dir": recording_group_dir},
            )
            resp.raise_for_status()
            sessions = resp.json()
            return sessions[0] if sessions else None
        except httpx.HTTPError as exc:
            self.error_count += 1
            logger.error(
                "Failed to get game session by dir %s: %s", recording_group_dir, exc
            )
            return None

    # ------------------------------------------------------------------
    # Moment tags
    # ------------------------------------------------------------------

    async def get_pending_tags(self, game_session_id: str) -> list[dict[str, Any]]:
        """List tags needing a clip handoff, with support for older TTT servers."""
        try:
            resp = await self._client.get(
                "/api/internal/moment-tags/pending-clips",
                params={"game_session_id": game_session_id, "render_leases": "true"},
            )
            if resp.status_code in (404, 405):
                if not self._allow_legacy_pending:
                    return []
                resp = await self._client.get(
                    "/api/moment-tags",
                    params={
                        "game_session_id": game_session_id,
                        "pending_offset": "true",
                    },
                )
                resp.raise_for_status()
                return [
                    tag
                    for tag in resp.json()
                    if not (tag.get("goal_id") or tag.get("goal_sentiment"))
                ]
            resp.raise_for_status()
            return [{**tag, "retry_safe_clip": True} for tag in resp.json()]
        except httpx.HTTPError as exc:
            self.error_count += 1
            logger.error(
                "Failed to get pending tags for session %s: %s", game_session_id, exc
            )
            return []

    async def update_tag_offset(
        self,
        tag_id: str,
        video_offset: float,
        trimmed_offset: float | None = None,
    ) -> dict[str, Any] | None:
        """Update a moment tag's computed offsets.

        PATCH /api/internal/moment-tags/{tag_id} — see TTT
        backend/.claude/rules/api-namespaces.md.
        """
        payload: dict[str, Any] = {"video_offset_seconds": video_offset}
        if trimmed_offset is not None:
            payload["trimmed_offset_seconds"] = trimmed_offset
        try:
            resp = await self._client.patch(
                f"/api/internal/moment-tags/{tag_id}", json=payload
            )
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as exc:
            self.error_count += 1
            logger.error("Failed to update tag offset %s: %s", tag_id, exc)
            return None

    # ------------------------------------------------------------------
    # Moment clips
    # ------------------------------------------------------------------

    async def get_clip(self, clip_id: str) -> dict[str, Any] | None:
        """Check the current clip before resuming a persisted extraction task."""
        resp = await self._client.get(f"/api/moment-clips/{clip_id}")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()

    async def create_clip(
        self,
        moment_tag_id: str,
        game_session_id: str,
        clip_start: float | None = None,
        clip_end: float | None = None,
        clip_duration: float = 30.0,
    ) -> dict[str, Any] | None:
        """Create a moment clip record."""
        payload: dict[str, Any] = {
            "moment_tag_id": moment_tag_id,
            "game_session_id": game_session_id,
            "clip_duration": clip_duration,
        }
        if clip_start is not None:
            payload["clip_start_offset"] = clip_start
        if clip_end is not None:
            payload["clip_end_offset"] = clip_end
        try:
            resp = await self._client.post("/api/moment-clips", json=payload)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as exc:
            self.error_count += 1
            logger.error("Failed to create clip for tag %s: %s", moment_tag_id, exc)
            return None

    async def update_clip(
        self,
        clip_id: str,
        *,
        status: str | None = None,
        file_path: str | None = None,
        youtube_video_id: str | None = None,
        strict: bool = False,
    ) -> dict[str, Any] | None:
        """Update a moment clip's status, file_path, or youtube_video_id."""
        payload: dict[str, Any] = {}
        if status is not None:
            payload["status"] = status
        if file_path is not None:
            payload["file_path"] = file_path
        if youtube_video_id is not None:
            payload["youtube_video_id"] = youtube_video_id
        try:
            resp = await self._client.patch(
                f"/api/moment-clips/{clip_id}", json=payload
            )
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as exc:
            self.error_count += 1
            if strict and (
                not isinstance(exc, httpx.HTTPStatusError)
                or exc.response.status_code != 404
            ):
                raise
            logger.error("Failed to update clip %s: %s", clip_id, exc)
            return None

    async def claim_clip(
        self, clip_id: str, render_plan: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Claim or renew the render window for one durable attempt."""
        return await self._clip_lease_request("POST", clip_id, render_plan)

    async def finish_clip(
        self, clip_id: str, attempt_id: str, status: str, youtube_video_id: str | None
    ) -> dict[str, Any] | None:
        """Commit or release only the render attempt that still owns the clip."""
        return await self._clip_lease_request(
            "PATCH",
            clip_id,
            {
                "attempt_id": attempt_id,
                "status": status,
                "youtube_video_id": youtube_video_id,
            },
        )

    async def _clip_lease_request(
        self, method: str, clip_id: str, payload: dict[str, Any]
    ) -> dict[str, Any] | None:
        response = await self._client.request(
            method, f"/api/internal/moment-clips/{clip_id}/claim", json=payload
        )
        if response.status_code in (404, 409):
            return None
        response.raise_for_status()
        return response.json()

    # ------------------------------------------------------------------
    # Highlights
    # ------------------------------------------------------------------

    async def get_pending_highlights(self) -> list[dict[str, Any]]:
        """Get highlight reels with status='pending'."""
        try:
            resp = await self._client.get(
                "/api/highlights", params={"status": "pending"}
            )
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as exc:
            self.error_count += 1
            logger.error("Failed to get pending highlights: %s", exc)
            return []

    async def get_highlight(self, highlight_id: str) -> dict[str, Any] | None:
        """The highlight reel as TTT has it now (None when it no longer exists)."""
        resp = await self._client.get(f"/api/highlights/{highlight_id}")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()

    async def get_highlight_clips(self, highlight_id: str) -> list[dict[str, Any]]:
        """Get clips linked to a highlight reel, ordered by sequence."""
        try:
            resp = await self._client.get(f"/api/highlights/{highlight_id}/clips")
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as exc:
            self.error_count += 1
            logger.error("Failed to get highlight clips %s: %s", highlight_id, exc)
            return []

    async def update_highlight(
        self,
        highlight_id: str,
        *,
        status: str | None = None,
        file_path: str | None = None,
        youtube_video_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Update a highlight reel's status, file_path, or youtube_video_id."""
        payload: dict[str, Any] = {}
        if status is not None:
            payload["status"] = status
        if file_path is not None:
            payload["file_path"] = file_path
        if youtube_video_id is not None:
            payload["youtube_video_id"] = youtube_video_id
        try:
            resp = await self._client.patch(
                f"/api/highlights/{highlight_id}", json=payload
            )
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            # ValueError: a 200 that isn't JSON (a gateway's maintenance page)
            # isn't the server recording the update either.
            logger.error("Failed to update highlight %s: %s", highlight_id, exc)
            return None
