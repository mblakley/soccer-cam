"""Service-side auto-upgrade poller.

Owns the GitHub Releases poll, the quiescence gate, and the
``/api/update/status`` state. Lives in the service (not the tray) so
headless installs (Linux/Docker, or a Windows box with the tray
closed) still update.

Flow:

  check → quiescence → download + verify → (install → shutdown)

This service runs under a limited account, so it only checks and decides when.
Downloading, verifying and installing are done by a second service with
administrator rights, which this one can start and tell nothing else
(``update/updater.py``).

The terminal step is gated by ``config.app.auto_update``:

  - ``true`` (default, Chrome-style): once the updater holds a verified
    installer, the processor has it run ``SoccerCamSetup.exe /S`` and
    triggers a clean service shutdown. NSIS takes over and brings
    the new service + tray back up.
  - ``false``: no scheduled check at all (no request to GitHub) until
    the user asks for one (``POST /api/update/check-now``). A requested
    check stops after verify. The artifact stays with the updater; the tray polls
    ``/api/update/status``, surfaces "Install v...", and the user's
    click drives ``POST /api/update/apply`` which calls
    ``apply_pending()`` here.

Only the installed Windows app can install a release (the asset is the
NSIS installer). Elsewhere (Docker, a source checkout) a check stops at
"update available": nothing is downloaded or run, and the status says to
update the image or checkout instead.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from video_grouper.task_processors.base_polling_processor import PollingProcessor
from video_grouper.update import updater
from video_grouper.update.journal import (
    UpdateJournalEntry,
    UpdateLoggerAdapter,
    append_entry,
    new_update_id,
)
from video_grouper.update.nsis_marker import read_and_clear_marker
from video_grouper.update.update_manager import (
    NetworkError,
    UpdateCheckError,
    UpdateError,
    UpdateManager,
    resolve_api_url,
)
from video_grouper.utils.config import Config


def installs_on_this_platform() -> bool:
    """Whether a release can be installed here. Its asset is the Windows
    installer, so only the installed Windows app (a frozen build) downloads
    and runs it; Docker and source checkouts, on any OS, only report it."""
    return sys.platform == "win32" and bool(getattr(sys, "frozen", False))


#: What a non-Windows install is told when a newer release exists.
UPDATE_ELSEWHERE_HINT = (
    "Download it from github.com/mblakley/soccer-cam/releases, quit Soccer-Cam, and "
    "put the new one in Applications."
    if sys.platform == "darwin" and getattr(sys, "frozen", False)
    else "Update your Docker image (docker pull) or source checkout (git pull) to get it."
)

logger = logging.getLogger(__name__)


# Returned by the quiescence callable. ``is_idle`` controls whether the
# upgrade may proceed; ``busy_reason`` (set only when not idle) is the
# human-readable string the journal and dashboard surface.
QuiescenceCheck = Callable[[], Awaitable[tuple[bool, str | None]]]


@dataclass
class UpdateStatus:
    """What ``/api/update/status`` returns. Built fresh from the
    processor's last-known state on every request."""

    current_version: str
    auto_update: bool
    source_url: str
    source: str  # "env" | "config" | "default"
    next_check_at: float
    currently_checking: bool = False
    last_check_at: float | None = None
    last_check_outcome: str | None = None
    last_check_deferred_reason: str | None = None
    last_check_error: str | None = None
    pending_version: str | None = None
    pending_digest: str | None = None
    pending_download_path: str | None = None
    nsis_phase_from_last_install: str | None = None
    # False on Docker / source installs: a newer release is reported, never
    # downloaded or installed.
    can_install: bool = True
    history: list[dict] = field(default_factory=list)


class UpdateCheckProcessor(PollingProcessor):
    # 1 hour matches the legacy tray-side cadence. The processor wakes
    # up earlier when a manual /api/update/check-now lands.
    DEFAULT_POLL_INTERVAL = 3600

    def __init__(
        self,
        storage_path: str,
        config: Config,
        current_version: str,
        quiescence_check: QuiescenceCheck,
        poll_interval: int = DEFAULT_POLL_INTERVAL,
        shutdown_callback: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(
            storage_path=storage_path, config=config, poll_interval=poll_interval
        )
        self.current_version = current_version
        self.quiescence_check = quiescence_check
        # Called once the installer runs so the service can exit
        # cleanly. NSIS will SCM-stop us anyway, but exiting first
        # avoids a forced termination mid-coroutine.
        self.shutdown_callback = shutdown_callback
        self._immediate_check = asyncio.Event()
        # The loop _run() waits on, so request_immediate_check() can wake it
        # from a web handler's worker thread (asyncio.Event is not
        # thread-safe).
        self._loop: asyncio.AbstractEventLoop | None = None
        # Set by request_immediate_check(): a check the user asked for runs
        # even when scheduled checks are off (auto_update=false).
        self._manual_check_requested = False
        self._check_off_logged = False
        self._status_lock = asyncio.Lock()
        self._last_check_at: float | None = None
        self._last_check_outcome: str | None = None
        self._last_check_deferred_reason: str | None = None
        self._last_check_error: str | None = None
        self._pending_version: str | None = None
        self._pending_digest: str | None = None
        self._pending_download_path: str | None = None
        self._applying: asyncio.Task | None = None
        self._currently_checking = False
        # NSIS leaves a phase marker at each install boundary. On
        # startup we read the marker, journal it as the previous
        # attempt's terminal state, then clear it. ``complete`` means
        # a clean upgrade -- anything else is the furthest point an
        # interrupted install reached.
        self._nsis_phase_from_last_install: str | None = None

    async def start(self) -> None:
        await super().start()
        self._consume_nsis_marker()

    def _consume_nsis_marker(self) -> None:
        phase = read_and_clear_marker()
        if not phase:
            return
        self._nsis_phase_from_last_install = phase
        entry = UpdateJournalEntry(
            id=new_update_id(),
            started_at=time.time(),
            from_version="(unknown)",
            source_url="(nsis)",
            auto_update=self.config.app.auto_update,
            nsis_phase=phase,
            user_action="post_install_marker",
        )
        if phase == "complete":
            entry.finalize("installed")
            logger.info("Previous upgrade completed cleanly (NSIS phase=%s)", phase)
        else:
            entry.finalize(
                "failed",
                error=f"NSIS install reached phase '{phase}' but did not complete",
            )
            logger.warning(
                "Previous upgrade did not complete (NSIS phase=%s) -- "
                "the install may need to be re-run manually",
                phase,
            )
        append_entry(self.storage_path, entry)

    async def discover_work(self) -> None:
        """One check cycle. Called by the polling loop.

        With ``auto_update = false`` there is no scheduled check at all: no
        request leaves this computer until the user asks for one with
        ``POST /api/update/check-now`` (the dashboard's Check for updates
        now button). A user-requested check stages the
        update and waits for ``/api/update/apply`` as before.
        """
        manual = self._manual_check_requested
        self._manual_check_requested = False
        if not self.config.app.auto_update and not manual:
            if not self._check_off_logged:
                logger.info(
                    "update check is off (auto_update=false); "
                    "checking only when asked from the dashboard"
                )
                self._check_off_logged = True
            # Keep a requested check's outcome (and staged update) on show;
            # "disabled" only stands in when nothing has been checked yet.
            if self._last_check_at is None:
                self._last_check_outcome = "disabled"
            return
        self._check_off_logged = False
        await self._run_one_check()

    def _source(self) -> tuple[str, str]:
        """The address asked for the latest release, and who set it. The installed
        app asks what its updater asks, which does not go by config.ini."""
        if installs_on_this_platform():
            return resolve_api_url(updater.GITHUB_REPO)
        return resolve_api_url(
            self.config.app.github_repo, self.config.app.update_api_url
        )

    async def _run_one_check(self) -> None:
        update_id = new_update_id()
        adapter = UpdateLoggerAdapter(logger, {"update_id": update_id})
        source_url, source = self._source()

        entry = UpdateJournalEntry(
            id=update_id,
            started_at=time.time(),
            from_version=self.current_version,
            source_url=source_url,
            auto_update=self.config.app.auto_update,
        )

        adapter.info(
            "check start | current=%s | url=%s (source=%s) | auto_update=%s",
            self.current_version,
            source_url,
            source,
            self.config.app.auto_update,
        )

        self._currently_checking = True
        try:
            await self._check_and_stage(adapter, entry)
        finally:
            self._currently_checking = False
            self._last_check_at = entry.ended_at or time.time()
            self._last_check_outcome = entry.outcome
            self._last_check_deferred_reason = entry.deferred_reason
            self._last_check_error = entry.error
            append_entry(self.storage_path, entry)

    async def _check_and_stage(
        self, adapter: UpdateLoggerAdapter, entry: UpdateJournalEntry
    ) -> None:
        installed = installs_on_this_platform()
        manager = UpdateManager(
            current_version=self.current_version,
            github_repo=updater.GITHUB_REPO
            if installed
            else self.config.app.github_repo,
            api_url_override=None if installed else self.config.app.update_api_url,
        )

        # ---------- check ----------
        try:
            has_update, version_info = await manager.check_for_updates()
        except (NetworkError, UpdateCheckError) as exc:
            adapter.warning("check failed: %s", exc)
            entry.finalize("failed", error=str(exc))
            return
        finally:
            manager.cleanup()
        entry.stages_completed.append("check")

        if not has_update or version_info is None:
            adapter.info("no update available")
            # One reported or staged earlier is no longer offered.
            self._pending_version = self._pending_download_path = None
            entry.finalize("skipped")
            return

        remote_version = version_info.get("version")
        entry.to_version = remote_version
        adapter.info("update available: %s -> %s", self.current_version, remote_version)

        if not installed:
            # The release asset is the Windows installer: never download or
            # run it here. Report the version; the user updates the image or
            # checkout.
            adapter.info("not installing here. %s", UPDATE_ELSEWHERE_HINT)
            entry.finalize("available")
            self._pending_version = remote_version
            return

        # ---------- quiescence ----------
        is_idle, busy_reason = await self.quiescence_check()
        entry.stages_completed.append("quiescence")
        if not is_idle:
            adapter.info("deferred -- pipeline busy: %s", busy_reason)
            entry.finalize("deferred", deferred_reason=busy_reason)
            # Surface the pending version so the dashboard shows
            # "0.3.7 detected, deferred until idle" between ticks -- unless
            # an installer is already staged: _pending_version names that one.
            if self._pending_download_path is None:
                self._pending_version = remote_version
            return

        # ---------- download and verify, in the updater ----------
        if not updater.is_staged(remote_version):
            adapter.info("asking the updater to download %s", remote_version)
            result = await self._ask_updater()
            entry.digest_expected = result.get("digest")
            if result.get("outcome") != updater.STAGED:
                error = result.get("error") or f"updater: {result.get('outcome')}"
                adapter.error("the updater did not download it: %s", error)
                entry.finalize("failed", error=error)
                return
            remote_version = result.get("version")
            entry.to_version = remote_version
            entry.stages_completed += ["download", "verify"]

        self._pending_version = remote_version
        self._pending_digest = updater.last_result().get("digest")
        self._pending_download_path = str(updater.folder())

        if not self.config.app.auto_update:
            adapter.info(
                "staged %s -- auto_update=false, waiting for /api/update/apply",
                remote_version,
            )
            entry.finalize("pending_user_approval")
            return

        # The download can take long enough for work to have started.
        is_idle, busy_reason = await self.quiescence_check()
        if not is_idle:
            adapter.info("deferred -- pipeline busy: %s", busy_reason)
            entry.finalize("deferred", deferred_reason=busy_reason)
            return

        # ---------- install, in the updater ----------
        await self._install(adapter, entry)

    @staticmethod
    async def _ask_updater() -> dict[str, Any]:
        """One run of the updater; a run that could not happen is a failed one."""
        try:
            return await updater.request()
        except UpdateError as exc:
            return {"outcome": updater.FAILED, "error": str(exc)}

    async def _install(
        self, adapter: UpdateLoggerAdapter, entry: UpdateJournalEntry
    ) -> None:
        """Have the updater run the installer it holds, then stop this service.
        Shared by the auto_update=true branch above and ``apply_pending``."""
        result = await self._ask_updater()
        if result.get("outcome") == updater.STAGED:
            # A newer release came out since: that one is downloaded now.
            entry.to_version = self._pending_version = result.get("version")
            result = await self._ask_updater()
        if result.get("outcome") != updater.INSTALLING:
            error = result.get("error") or f"updater: {result.get('outcome')}"
            adapter.error("the updater did not start the installer: %s", error)
            entry.finalize("failed", error=error)
            self._pending_download_path = None
            return
        entry.stages_completed.append("spawn")
        adapter.info("installer started -- service shutting down for NSIS handoff")
        entry.finalize("spawned")
        # Best-effort: trigger clean exit. NSIS would SCM-stop us
        # anyway, but exiting first means no half-cancelled tasks.
        if self.shutdown_callback is not None:
            try:
                self.shutdown_callback()
            except Exception as exc:
                logger.error("shutdown_callback raised: %s", exc, exc_info=True)

    async def apply_pending(self) -> tuple[bool, str]:
        """User-driven ``POST /api/update/apply`` entry point.

        Returns ``(ok, message)``. The HTTP layer maps this to a
        202/4xx response. Validates that we actually have a staged
        artifact and a fresh quiescence check before driving the
        spawn -- otherwise a tray click that races with new pipeline
        work would interrupt it.
        """
        if not installs_on_this_platform():
            return False, f"Updates are not installed here. {UPDATE_ELSEWHERE_HINT}"
        if not self._pending_version or not self._pending_download_path:
            return False, "No update pending."
        if self._applying is not None and not self._applying.done():
            return True, "installing"

        is_idle, busy_reason = await self.quiescence_check()
        if not is_idle:
            return False, f"Pipeline busy: {busy_reason}"

        self._applying = asyncio.create_task(self._apply())
        return True, "installing"

    async def _apply(self) -> None:
        update_id = new_update_id()
        adapter = UpdateLoggerAdapter(logger, {"update_id": update_id})
        source_url, _ = self._source()
        entry = UpdateJournalEntry(
            id=update_id,
            started_at=time.time(),
            from_version=self.current_version,
            source_url=source_url,
            auto_update=False,
            to_version=self._pending_version,
            stages_completed=["check", "quiescence", "download", "verify"],
            digest_expected=self._pending_digest,
            user_action="clicked_install",
        )
        try:
            await self._install(adapter, entry)
        finally:
            self._last_check_outcome = entry.outcome
            self._last_check_error = entry.error
            append_entry(self.storage_path, entry)

    def request_immediate_check(self) -> None:
        """Bump the polling loop so the next iteration happens now.

        Wired to ``POST /api/update/check-now``. Idempotent — multiple
        calls during a single sleep window collapse to one extra
        check. A requested check runs even when ``auto_update`` is off.
        """
        self._manual_check_requested = True
        loop = self._loop
        if loop is None or loop.is_closed():
            self._immediate_check.set()
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._immediate_check.set()
        else:
            # Called from another thread (FastAPI runs sync handlers in a
            # thread pool): hand the set() to the loop so its waiter wakes.
            loop.call_soon_threadsafe(self._immediate_check.set)

    async def _run(self) -> None:
        # Override PollingProcessor._run so we can be poked by
        # request_immediate_check() instead of waiting the full
        # poll_interval between cycles.
        self._loop = asyncio.get_running_loop()
        while not self._shutdown_event.is_set():
            try:
                await self.discover_work()
            except Exception as exc:  # never let the loop die
                logger.error("update-check loop error: %s", exc, exc_info=True)

            try:
                await asyncio.wait_for(
                    self._immediate_check.wait(), timeout=self.poll_interval
                )
                self._immediate_check.clear()
            except TimeoutError:
                pass

    def build_status(self) -> UpdateStatus:
        """Snapshot the processor state for ``/api/update/status``.

        Reads from the in-memory mirror so the endpoint stays fast
        even when the polling loop is mid-download.
        """
        source_url, source = self._source()
        next_check_at = (
            (self._last_check_at + self.poll_interval)
            if self._last_check_at
            else time.time() + self.poll_interval
        )
        return UpdateStatus(
            current_version=self.current_version,
            auto_update=self.config.app.auto_update,
            source_url=source_url,
            source=source,
            next_check_at=next_check_at,
            currently_checking=self._currently_checking,
            last_check_at=self._last_check_at,
            last_check_outcome=self._last_check_outcome,
            last_check_deferred_reason=self._last_check_deferred_reason,
            last_check_error=self._last_check_error,
            pending_version=self._pending_version,
            pending_digest=self._pending_digest,
            pending_download_path=self._pending_download_path,
            nsis_phase_from_last_install=self._nsis_phase_from_last_install,
            can_install=installs_on_this_platform(),
        )

    def get_queue_size(self) -> int:
        """Polling processors have no queue, but the orchestrator's
        ``get_queue_sizes()`` method calls this. Return 0 so the
        update-check pseudo-processor never registers as 'busy' in
        its own quiescence query."""
        return 0
