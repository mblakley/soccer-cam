"""Installing updates: the one part of Soccer-Cam with administrator rights.

The Windows service runs under a limited account and cannot install anything. The
installer also registers ``SoccerCamUpdater``, a service that runs as SYSTEM, only
when it is started, and that the limited account may start and do nothing else to.
Starting it is all the limited service can say. The updater asks the releases page
itself what is newest, and each run takes the next step:

* no newer release: nothing;
* a newer one that is not here yet: download it, check it, and keep it;
* a newer one that is already here: check it against the release again, and run it.

So the limited service decides *when* (no work running, or the user agreed), never
*what*. For the same reason the updater reads nothing the service can write. In
particular it does not read ``config.ini``: which repository, and the address to ask,
are fixed here, and only an administrator can change them (an environment variable
of the service, docs/DEVELOPMENT.md). Its files are in ``update`` beside the program,
under Program Files, which only administrators can write: nobody else can swap the
installer between the check and the run, or put a DLL beside it.

What the check proves: the file is the one the project's GitHub release lists, by
its SHA-256 over HTTPS. A release without one is refused. It does not prove who made
the release.

The upper half of this file runs in the updater, the lower half in the service.
"""

import asyncio
import contextlib
import json
import logging
import sys
import time
from collections.abc import Iterator
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from packaging.version import Version

from video_grouper.update.update_manager import (
    INSTALLER_ASSET,
    UpdateError,
    UpdateManager,
    VersionInfo,
)

logger = logging.getLogger(__name__)

SERVICE_NAME = "SoccerCamUpdater"
GITHUB_REPO = "mblakley/soccer-cam"

CURRENT = "current"  # nothing newer
STAGED = "staged"  # downloaded and checked; the next run installs it
INSTALLING = "installing"  # the installer was started
FAILED = "failed"

RESULT_FILE = "result.json"


def folder() -> Path:
    """Where the updater keeps its files. Everyone may read them."""
    return Path(sys.executable).resolve().parent / "update"


def last_result() -> dict[str, Any]:
    """What the updater wrote when it last ran, or {}."""
    try:
        result = json.loads((folder() / RESULT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return result if isinstance(result, dict) else {}


def staged_version() -> str | None:
    """The version that is downloaded, checked and waiting to be installed."""
    return last_result().get("staged")


def expected_digest(version_info: VersionInfo) -> str | None:
    """The SHA-256 GitHub publishes for the installer (``sha256:<hex>``)."""
    for asset in version_info.get("assets", []):
        if asset.get("name") == INSTALLER_ASSET:
            return asset.get("digest") or None
    return None


# ---- In the updater -----------------------------------------------------------


def run(current_version: str) -> dict[str, Any]:
    """One run of the updater: take the next step and write down the result."""
    if not getattr(sys, "frozen", False):
        raise UpdateError("Only the installed Windows app updates itself")
    where = folder()
    where.mkdir(exist_ok=True)
    result: dict[str, Any] = {
        "outcome": FAILED,
        "version": None,
        "staged": staged_version(),
        "digest": None,
        "error": None,
    }
    try:
        asyncio.run(_next_step(current_version, where, result))
    except Exception as exc:
        logger.exception("The update did not go through")
        result.update(outcome=FAILED, error=str(exc) or type(exc).__name__)
    _write(where, result)
    logger.info("Result: %s", result)
    return result


async def _next_step(current_version: str, where: Path, result: dict[str, Any]) -> None:
    manager = UpdateManager(current_version, GITHUB_REPO, folder=str(where))
    installer = Path(manager.installer_path())
    has_update, version_info = await manager.check_for_updates()
    if not has_update or version_info is None:
        installer.unlink(missing_ok=True)
        result.update(outcome=CURRENT, staged=None)
        return

    version, digest = version_info["version"], expected_digest(version_info)
    result.update(version=version, digest=digest)
    if not digest:
        raise UpdateError(f"Release {version} has no SHA-256 for its installer")

    if (
        result["staged"] == version
        and installer.exists()
        and manager.verify_digest(str(installer), digest)
    ):
        # Written first: the installer ends this program.
        result.update(outcome=INSTALLING, staged=None)
        _write(where, result)
        try:
            manager.spawn_installer(str(installer))
        except Exception:
            result["staged"] = version
            raise
        return

    result["staged"] = None
    installer.unlink(missing_ok=True)
    if not await manager.download_update(version_info):
        raise UpdateError("download_failed")
    if not manager.verify_digest(str(installer), digest):
        installer.unlink(missing_ok=True)
        raise UpdateError("digest_mismatch")
    result.update(outcome=STAGED, staged=version)


def _write(where: Path, result: dict[str, Any]) -> None:
    result["finished_at"] = time.time()
    (where / RESULT_FILE).write_text(json.dumps(result), encoding="utf-8")


def set_up_logging() -> None:
    """The updater's own log, beside its files: never in the service's folders."""
    where = folder()
    where.mkdir(exist_ok=True)
    handler = RotatingFileHandler(
        where / "updater.log", maxBytes=500_000, backupCount=1, encoding="utf-8"
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s - %(message)s")
    )
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)


# ---- In the service -----------------------------------------------------------


async def request(
    timeout_seconds: float = 2 * 3600, poll_seconds: float = 1
) -> dict[str, Any]:
    """Start the updater, wait for it to end, and return its result: a download can
    take many minutes. Raises UpdateError when there is no result."""
    asked_at = time.time()
    await asyncio.to_thread(_start)
    deadline = time.monotonic() + timeout_seconds
    while _is_running():
        if time.monotonic() > deadline:
            raise UpdateError("The updater did not finish")
        await asyncio.sleep(poll_seconds)
    result = last_result()
    if result.get("finished_at", 0) < asked_at:
        raise UpdateError(f"The updater left no result; see {folder()}")
    return result


def _start() -> None:
    import winerror
    from win32service import error as ServiceError

    try:
        with _service() as (win32service, service):
            win32service.StartService(service, None)
    except ServiceError as exc:
        # Already running, when a run was asked for before this service started:
        # wait for that one.
        if exc.winerror != winerror.ERROR_SERVICE_ALREADY_RUNNING:
            raise UpdateError(
                f"The updater could not be started ({exc.strerror}). "
                "Run the Soccer-Cam installer again."
            ) from exc


def _is_running() -> bool:
    with _service() as (win32service, service):
        state = win32service.QueryServiceStatus(service)[1]
        return bool(state != win32service.SERVICE_STOPPED)


@contextlib.contextmanager
def _service() -> Iterator[Any]:
    """The updater, opened with the only rights this service has on it."""
    import win32service

    manager = win32service.OpenSCManager(None, None, win32service.SC_MANAGER_CONNECT)
    try:
        service = win32service.OpenService(
            manager,
            SERVICE_NAME,
            win32service.SERVICE_START | win32service.SERVICE_QUERY_STATUS,
        )
        try:
            yield win32service, service
        finally:
            win32service.CloseServiceHandle(service)
    finally:
        win32service.CloseServiceHandle(manager)


def is_staged(version: str | None) -> bool:
    """Whether *version* is downloaded and checked, so the next run installs it."""
    staged = staged_version()
    return bool(version and staged) and Version(str(staged)) == Version(str(version))
