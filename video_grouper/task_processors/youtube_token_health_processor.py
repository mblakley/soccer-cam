"""Periodic YouTube token health check.

Keeps the stored OAuth refresh token warm — a refresh token unused for ~6 months
is revoked by Google — and surfaces a needed re-auth EARLY: it writes the
cross-process ``youtube_auth_needed`` flag (dashboard banner) and sends an NTFY
push, so the user reconnects from the dashboard *before* an upload is ever
blocked. Without this, a lapsed token is only discovered when a game fails to
upload.

Runs only when YouTube upload is enabled and the user has actually connected
(both ``client_secret.json`` and ``token.json`` present); otherwise it's a no-op.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from video_grouper.utils.config import Config

from .base_polling_processor import PollingProcessor

logger = logging.getLogger(__name__)

# Six hours: comfortably beats the ~6-month refresh-token inactivity window and
# catches a revoked/expired token long before the next game upload.
DEFAULT_POLL_INTERVAL = 6 * 60 * 60


class YouTubeTokenHealthProcessor(PollingProcessor):
    """Polls the stored YouTube token, keeping it warm and flagging re-auth early."""

    def __init__(
        self,
        storage_path: str,
        config: Config,
        ntfy_service: Any | None = None,
        poll_interval: int = DEFAULT_POLL_INTERVAL,
    ) -> None:
        super().__init__(
            storage_path=storage_path, config=config, poll_interval=poll_interval
        )
        self.ntfy_service = ntfy_service

    async def discover_work(self) -> None:
        if not self.config.youtube.enabled:
            return

        from video_grouper.utils.youtube_upload import (
            ensure_valid_token,
            get_youtube_paths,
        )

        credentials_file, token_file = get_youtube_paths(self.storage_path)
        # User hasn't connected YouTube yet — nothing to keep alive.
        if not os.path.exists(credentials_file) or not os.path.exists(token_file):
            return

        # Network refresh may run here; keep the event loop free.
        ok, message = await asyncio.to_thread(
            ensure_valid_token, credentials_file, token_file
        )

        # Imported lazily so a bundle without the web package still loads.
        from video_grouper.web.auth_status import clear_auth_needed, write_auth_needed

        if ok:
            clear_auth_needed(self.storage_path, "youtube")
            logger.debug("YouTube token health: OK")
            return

        logger.warning("YouTube token health: re-auth needed (%s)", message)
        write_auth_needed(self.storage_path, "youtube", message)
        if self.ntfy_service:
            try:
                await self.ntfy_service.send_notification(
                    title="YouTube Authentication Required",
                    message=message,
                )
            except Exception as exc:  # pragma: no cover - best-effort notify
                logger.warning("YouTube token health: NTFY failed: %s", exc)
