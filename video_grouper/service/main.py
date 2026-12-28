"""Windows Service wrapper for Soccer-Cam."""

import asyncio
import contextlib
import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import servicemanager
import win32event
import win32service
import win32serviceutil
import win32timezone  # noqa: F401 - required for pyinstaller

if TYPE_CHECKING:
    from video_grouper.utils.config import Config, TTTConfig


# How often a storage folder that cannot be used is looked at again.
STORAGE_CHECK_SECONDS = 15


def _resolve_storage_cwd(config: "Config") -> Path:
    """Return the directory the service should chdir into.

    Must be the configured ``[STORAGE] path`` rather than the
    config-file's parent. The two are usually different: config.ini
    lives under ``%ProgramData%\\SoccerCam`` (for write-access
    reasons), but the user's storage tree is typically on a separate
    drive. If CWD points at the config dir, then DirectoryState's
    bare-basename fallback and any ``.lock`` file written via a
    relative path land under ``%ProgramData%`` instead of the storage
    drive, producing ``FileNotFoundError`` on every lock acquire.
    """
    return Path(config.storage.path)


class SoccerCamService(win32serviceutil.ServiceFramework):
    _svc_name_ = "SoccerCamService"
    _svc_display_name_ = "Soccer-Cam Service"
    _svc_description_ = "Automated soccer video processing pipeline"

    def __init__(self, args):
        win32serviceutil.ServiceFramework.__init__(self, args)
        self.hWaitStop = win32event.CreateEvent(None, 0, 0, None)
        self.running = False
        self.loop = None

    def SvcStop(self):
        self.ReportServiceStatus(win32service.SERVICE_STOP_PENDING)
        win32event.SetEvent(self.hWaitStop)
        self.running = False
        if self.loop:
            self.loop.call_soon_threadsafe(self.loop.stop)

    def _log_started_event(self) -> None:
        """Write the "service started" Application event-log entry.

        The entry is informational only. Windows can refuse the write
        (``RegisterEventSource`` returns access denied while the event log
        service is still settling right after the service is installed), and
        an exception escaping ``SvcDoRun`` stops the whole service before it
        does any work, so a refused write is swallowed.
        """
        try:
            servicemanager.LogMsg(
                servicemanager.EVENTLOG_INFORMATION_TYPE,
                servicemanager.PYS_SERVICE_STARTED,
                (self._svc_name_, ""),
            )
        except Exception:
            pass

    def SvcDoRun(self):
        self._log_started_event()
        # Report RUNNING immediately so SCM doesn't time out during the
        # slow Python import + config load phase. The asyncio loop is
        # spun up in self.main() afterward. Without this, `sc start`
        # fails with 1053 on cold-start even though the service is fine.
        self.ReportServiceStatus(win32service.SERVICE_RUNNING)
        self.running = True
        self.main()

    def _wait_for_storage(
        self,
        folder: Path,
        logger: logging.Logger,
        config_path: Path,
        web: "TTTConfig | None" = None,
        now_configured: Callable[[], Path | None] = lambda: None,
    ) -> Path | None:
        """Wait until files can be saved in *folder*: it may be on a USB drive
        that is not plugged in. A page says so meanwhile, where *web* puts the
        app's own. Returns the folder: another one when the settings name one now
        (*now_configured*). None when the service is stopped before that."""
        from video_grouper.utils import service_access

        problem = service_access.cannot_save_in(folder)
        if not problem:
            return folder
        page: contextlib.AbstractContextManager = contextlib.nullcontext()
        if web is not None and web.auth_server_enabled:
            from video_grouper.web import waiting_page

            page = waiting_page.shown(
                lambda: folder,
                lambda: problem,
                config_path,
                web.auth_server_bind,
                web.auth_server_port,
            )
        reported = ""
        with page:
            while problem:
                if problem != reported:
                    logger.error(
                        "%s Waiting until it can: plug in the drive if it is not "
                        "connected, or choose another folder in Settings.",
                        problem,
                    )
                    reported = problem
                stopped = win32event.WaitForSingleObject(
                    self.hWaitStop, STORAGE_CHECK_SECONDS * 1000
                )
                if stopped == win32event.WAIT_OBJECT_0:
                    return None
                folder = now_configured() or folder
                problem = service_access.cannot_save_in(folder)
        logger.info("Files can be saved in %s now", folder)
        return folder

    def main(self):
        from video_grouper.utils.config import load_config
        from video_grouper.utils.locking import FileLock
        from video_grouper.utils.logger import setup_logging
        from video_grouper.video_grouper_app import SoccerCamApp

        setup_logging(level="INFO", app_name="video_grouper")
        logger = logging.getLogger(__name__)

        # Find config: env var > registry > exe directory
        config_path = None
        env_config = os.environ.get("VIDEOGROUPER_CONFIG")
        if env_config:
            config_path = Path(env_config)
            logger.info(f"Using config from VIDEOGROUPER_CONFIG: {config_path}")

        if not config_path or not config_path.exists():
            try:
                import winreg

                key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"Software\SoccerCam")
                storage_path = winreg.QueryValueEx(key, "StoragePath")[0]
                winreg.CloseKey(key)
                config_path = Path(storage_path) / "config.ini"
            except Exception:
                pass

        if not config_path or not config_path.exists():
            # Fallback to %PROGRAMDATA%\SoccerCam. Writing config + state
            # under Program Files (the install dir) requires admin and litters
            # protected paths; ProgramData is the canonical Windows home for
            # per-machine app state.
            program_data = Path(os.environ.get("ProgramData", r"C:\ProgramData"))
            config_path = program_data / "SoccerCam" / "config.ini"

        if not config_path.exists():
            # Phase 2 done-criterion: a fresh shared_data with no
            # config.ini still boots the service; the dashboard will
            # bounce the user to /setup/welcome.
            from video_grouper.utils.config import create_default_config

            logger.info(f"No config at {config_path}; writing onboarding stub.")
            config_path.parent.mkdir(parents=True, exist_ok=True)
            create_default_config(config_path, str(config_path.parent))
            from video_grouper.utils import video_folder

            video_folder.take_over_recorded(config_path)

        from video_grouper.utils import service_access

        service_access.warn_if_unlimited()

        logger.info(f"Loading config from {config_path}")
        try:
            from video_grouper.utils.config_migrations import migrate_config_file

            with FileLock(config_path):
                # Same one-shot schema migration the console entry point runs.
                # The service is how Windows installs actually boot, so it has
                # to be here too or an upgraded service would read a config
                # still in the old shape.
                migrate_config_file(config_path)
                config = load_config(config_path)
                # The installer's privacy-page answer (update check on/off).
                from video_grouper.update.install_choice import (
                    apply_installer_choice,
                )

                apply_installer_choice(config, config_path)
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            return

        # Set CWD to configured storage path so relative paths resolve
        # correctly. Windows services default to C:\WINDOWS\system32 which
        # breaks state.json lock files, video paths, and everything else.
        # NOTE: must use config.storage.path, not config_path.parent --
        # the config typically lives under %ProgramData%\SoccerCam but
        # the storage tree is usually on a separate drive.
        def now_configured() -> Path | None:
            try:
                return _resolve_storage_cwd(load_config(config_path))
            except Exception as exc:  # being written: read again next time
                logger.debug("Could not read %s: %s", config_path, exc)
                return None

        configured = _resolve_storage_cwd(config)
        storage_dir = self._wait_for_storage(
            configured, logger, config_path, config.ttt, now_configured
        )
        if storage_dir is None:
            return
        if storage_dir != configured:
            config = load_config(config_path)
        service_access.make_folder(storage_dir)
        from video_grouper.utils import storage_move

        storage_move.follow(storage_dir, config)
        os.chdir(storage_dir)
        logger.info(f"Set working directory to {storage_dir}")

        app = SoccerCamApp(config, config_path=config_path)

        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)

        try:
            self.loop.run_until_complete(app.run())
        except Exception as e:
            logger.error(f"Service error: {e}")
        finally:
            try:
                self.loop.run_until_complete(app.shutdown())
            except Exception:
                pass
            self.loop.close()


class SoccerCamUpdater(win32serviceutil.ServiceFramework):
    """Installs updates, as SYSTEM; see update/updater.py. Started by the service
    above, it takes one step and ends. What it is started with is ignored."""

    _svc_name_ = "SoccerCamUpdater"
    _svc_display_name_ = "Soccer-Cam Updater"

    def SvcDoRun(self):
        self.ReportServiceStatus(win32service.SERVICE_RUNNING)
        from video_grouper.update import updater
        from video_grouper.version import get_version

        updater.set_up_logging()
        updater.run(get_version())


def main():
    if sys.argv[1:] == ["--updater"]:
        # What Windows starts for the updater service (installer.nsi).
        servicemanager.Initialize()
        servicemanager.PrepareToHostSingle(SoccerCamUpdater)
        servicemanager.StartServiceCtrlDispatcher()
        return
    if sys.argv[1:2] == ["--processing-worker"]:
        # The child process this service runs its video processing in.
        from video_grouper.pipeline import step_process

        sys.exit(step_process.command(sys.argv[1:]))
    if sys.argv[1:2] in (["--probe-cuda-runtime"], ["--runtime-report"]):
        # Child-process and diagnostic modes, before any service handling.
        from video_grouper.inference import runtime_select

        sys.exit(runtime_select.command(sys.argv[1:]))
    if sys.argv[1:2] == ["--tracking-check"]:
        from video_grouper.pipeline import self_check

        sys.exit(self_check.command(sys.argv[1:]))
    if sys.argv[1:2] == ["--protect-files"]:
        from video_grouper.utils import private_files

        sys.exit(private_files.command())
    if sys.argv[1:2] == ["--allow-service-account"]:
        from video_grouper.utils import service_access

        sys.exit(service_access.command())
    if sys.argv[1:2] in (
        ["--allow-folder"],
        ["--allow-folder-inside"],
        ["--allow-new-folders"],
    ):
        from video_grouper.utils import video_folder

        sys.exit(video_folder.command(sys.argv[1:]))
    if sys.argv[1:2] == ["--forget-service-account"]:
        from video_grouper.utils import service_access

        sys.exit(service_access.forget_account())
    if len(sys.argv) == 1:
        servicemanager.Initialize()
        servicemanager.PrepareToHostSingle(SoccerCamService)
        servicemanager.StartServiceCtrlDispatcher()
    else:
        win32serviceutil.HandleCommandLine(SoccerCamService)


if __name__ == "__main__":
    main()
