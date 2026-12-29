import asyncio
import atexit
import os
import subprocess
import sys
import threading
import time
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtCore import (
    QEvent,
    QObject,
    QRunnable,
    QThreadPool,
    QTimer,
)
from PyQt6.QtCore import (
    pyqtSignal as Signal,
)
from PyQt6.QtCore import (
    pyqtSlot as Slot,
)
from PyQt6.QtGui import QAction, QIcon
from PyQt6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from video_grouper.task_processors.register_tasks import register_tray_tasks
from video_grouper.tray import recording
from video_grouper.tray.first_page import open_when_ready
from video_grouper.tray.video_folder import VideoFolderPoller
from video_grouper.tray.waiting_games import WaitingGamesPoller
from video_grouper.tray.waiting_games import message as waiting_message
from video_grouper.utils.config import Config, config_needs_onboarding, load_config
from video_grouper.utils.logger import get_logger, setup_logging
from video_grouper.utils.paths import get_shared_data_path
from video_grouper.utils.private_files import can_read as can_read_config
from video_grouper.utils.tray_presence import TRAY_LOCK_FILENAME, tray_runs_pipeline
from video_grouper.utils.youtube_upload import authenticate_youtube
from video_grouper.version import get_full_version, get_version

if sys.platform == "darwin":
    from video_grouper.mac.service import log_folder, restart_service
else:
    from video_grouper.tray.service_control import restart_service


if TYPE_CHECKING:
    from video_grouper.mac.service import Service


def _bootstrap_log_dir() -> Path:
    """Per-user-writable log dir for tray BOOTSTRAP logging only.

    The first ~30 log lines (before ``load_config`` returns the user's
    storage path) need somewhere writable; this function returns a
    user-owned path that always exists. After config loads,
    :class:`SystemTrayIcon` calls :func:`setup_logging_from_config`
    which moves the file handler to
    ``<storage>/logs/video_grouper_tray.log`` so the tray and service
    co-locate their logs at a path the dashboard can find without
    per-user-profile guesswork.
    """
    if sys.platform == "darwin":
        return log_folder()
    base = os.environ.get("LOCALAPPDATA")
    if base:
        return Path(base) / "SoccerCam" / "logs"
    return Path.home() / ".soccer-cam" / "logs"


setup_logging(
    level="DEBUG", log_dir=_bootstrap_log_dir(), app_name="video_grouper_tray"
)
logger = get_logger(__name__)

# How often the tray looks whether the settings were saved again.
SETTINGS_CHECK_SECONDS = 5


class UpdateStatusPoller(threading.Thread):
    """Polls the service's ``GET /api/update/status`` endpoint and
    bridges state changes onto the tray's Qt signals.

    Replaces the legacy ``UpdateChecker`` which drove the buggy
    in-tray check + exe-swap install path. The actual GitHub poll
    and (in Phase 2) the installer spawn both live in the service
    now; the tray is just the UI surface that surfaces what the
    service has staged.

    Two transitions matter:

    - ``pending_version`` appears (or changes value): emit
      ``update_pending`` so the tray surfaces a notification. The
      service will install automatically when ``auto_update=true``;
      otherwise the user clicks Install Update.
    - ``pending_version`` clears (install completed): emit
      ``update_cleared`` so the tray can hide the menu item / clear
      the persistent banner.
    """

    POLL_INTERVAL_SECONDS = 60
    REQUEST_TIMEOUT_SECONDS = 10

    def __init__(
        self,
        status_url: str,
        on_pending,
        on_cleared,
    ):
        super().__init__()
        self.status_url = status_url
        self.on_pending = on_pending
        self.on_cleared = on_cleared
        self.daemon = True
        self._stop = threading.Event()
        self._last_pending: str | None = None

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        # httpx is heavier than we need for a single localhost poll;
        # stdlib urllib is fine and keeps the tray's import budget
        # lean (every dep pulled in here ships in _internal/).
        import json
        import urllib.error
        import urllib.request

        while not self._stop.is_set():
            try:
                with urllib.request.urlopen(
                    self.status_url, timeout=self.REQUEST_TIMEOUT_SECONDS
                ) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                self._handle_status(body)
            except urllib.error.URLError as exc:
                # Service may be restarting; quiet logging at debug
                logger.debug("update status poll failed: %s", exc)
            except Exception as exc:
                logger.warning("update status poll unexpected error: %s", exc)
            self._stop.wait(self.POLL_INTERVAL_SECONDS)

    def _handle_status(self, body: dict) -> None:
        pending = body.get("pending_version")
        if pending and pending != self._last_pending:
            self._last_pending = pending
            try:
                self.on_pending(pending, bool(body.get("auto_update", True)))
            except Exception as exc:
                logger.warning("on_pending callback raised: %s", exc)
        elif not pending and self._last_pending:
            self._last_pending = None
            try:
                self.on_cleared()
            except Exception as exc:
                logger.warning("on_cleared callback raised: %s", exc)


class YouTubeAuthRunner(QRunnable):
    class Signals(QObject):
        finished = Signal(bool, str)

    def __init__(self, credentials_file: str, token_file: str):
        super().__init__()
        self.credentials_file = credentials_file
        self.token_file = token_file
        self.signals = self.Signals()

    @Slot()
    def run(self):
        try:
            success, message = authenticate_youtube(
                self.credentials_file, self.token_file
            )
            self.signals.finished.emit(success, message)
        except Exception as e:
            logger.error(f"Error during YouTube authentication: {e}")
            self.signals.finished.emit(False, f"Authentication error: {str(e)}")


class TrayAgentLock:
    """OS-managed file lock to ensure only one tray agent runs at a time.

    Uses msvcrt.locking (Windows) / fcntl.flock (POSIX) on an open file
    handle. The handle is held for the lifetime of the process, so the
    OS releases the lock automatically on exit — even if the process is
    killed forcefully. This avoids the stale-lock-file problems where a
    killed tray leaves behind a lock file that the next tray can't
    delete because Windows hasn't fully closed the dead process's
    handle yet.
    """

    def __init__(self, lock_file_path: str):
        self.lock_file_path = Path(lock_file_path)
        self.lock_acquired = False
        self._fh = None  # Held for life of process; closed in release()

    def acquire(self, timeout_seconds: int = 30) -> bool:
        """Acquire the lock, waiting up to timeout_seconds."""
        import sys

        start_time = time.time()

        while time.time() - start_time < timeout_seconds:
            try:
                # Open (or create) the lock file and try to take an
                # OS-level exclusive lock. If another tray holds it,
                # msvcrt raises OSError; we retry until timeout.
                fh = open(self.lock_file_path, "a+")
                try:
                    if sys.platform == "win32":
                        import msvcrt

                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    fh.close()
                    logger.info("Tray agent already running, waiting...")
                    time.sleep(1)
                    continue

                # Got the lock — record PID for diagnostics and keep the
                # handle open so the OS keeps the lock.
                fh.seek(0)
                fh.truncate()
                fh.write(f"{os.getpid()}\n")
                fh.flush()
                self._fh = fh
                self.lock_acquired = True
                logger.info(f"Tray agent lock acquired: {self.lock_file_path}")
                return True
            except Exception as e:
                logger.error(f"Error acquiring lock: {e}")
                time.sleep(1)
                continue

        logger.error(
            f"Could not acquire tray agent lock after {timeout_seconds} seconds"
        )
        return False

    def release(self):
        """Release the lock."""
        if self.lock_acquired and self._fh is not None:
            try:
                self._fh.close()  # OS releases the lock
            except Exception as e:
                logger.warning(f"Error closing lock handle: {e}")
            # Best-effort unlink; harmless if it fails (next acquire
            # will just reuse the file)
            try:
                self.lock_file_path.unlink()
            except Exception:
                pass
            logger.info(f"Tray agent lock released: {self.lock_file_path}")
            self._fh = None
            self.lock_acquired = False


class SystemTrayIcon(QSystemTrayIcon):
    # Two parameter signal: (version, auto_update_enabled). Qt strict
    # typing means we pass the auto_update flag through rather than
    # re-reading config from the slot (the slot runs on the GUI
    # thread; config reads do disk I/O).
    update_pending_signal = Signal(str, bool)
    update_cleared_signal = Signal()
    # The error for the user; empty when the service restarted.
    service_restarted_signal = Signal(str)
    # What the service can't save to, for the user; empty when it can again.
    video_folder_signal = Signal(str)
    # The recordings that wait for their game details.
    waiting_games_signal = Signal(list)
    # What was asked of the camera, its recording state, and what to tell the user.
    recording_signal = Signal(object, str, str)

    def __init__(self, config_path=None):
        super().__init__()
        # Ensure task types are registered for deserialization (safety net)
        register_tray_tasks()
        self.version = get_version()
        self.full_version = get_full_version()

        # Load configuration
        if config_path:
            self.config_path = Path(config_path)
        else:
            self.config_path = get_shared_data_path() / "config.ini"

        # On a Mac the service runs under this app (``mac/service.py``).
        self.stop_service: Callable[[], None] | None = None
        # Set by Exit; main() then ends the program.
        self.exited = False
        self._message_action: Callable[[], None] | None = None
        self._settings_mtime = 0.0
        # Saved settings the tray has not taken over yet.
        self._new_config: Config | None = None
        self.config: Config | None = None
        if not can_read_config(self.config_path):
            # Its passwords are for the person who installed Soccer-Cam. This
            # user still gets the dashboard and Restart Service.
            logger.warning("%s belongs to another Windows user", self.config_path)
        elif self.config_path.exists():
            # The tray shares the service's config.ini and can start first, so
            # it migrates too. Idempotent and lock-guarded, so whichever
            # process gets there first does the work and the other no-ops.
            from video_grouper.utils.config_migrations import migrate_config_file
            from video_grouper.utils.locking import FileLock

            try:
                with FileLock(self.config_path):
                    migrate_config_file(self.config_path)
            except Exception as exc:  # noqa: BLE001 — never block the tray
                logger.warning("TRAY: config migration skipped: %s", exc)
            self._settings_mtime = self._mtime()
            self.config = load_config(self.config_path)
            self._log_to_storage()

        # No more in-tray GitHub poll -- the service owns that loop.
        # See ``UpdateStatusPoller`` below for the new client surface.

        # Ensure storage path is configured in the config model
        # Use the typed StorageConfig from the Pydantic model
        if self.config and getattr(self.config.storage, "path", None) is None:
            self.config.storage.path = str(get_shared_data_path())

        self.init_ui()
        self.start_update_checker()

        self.threadpool = QThreadPool()
        logger.info(
            f"Using a thread pool with {self.threadpool.maxThreadCount()} threads."
        )

        # The tray's only processor responsibility is interactive-desktop work
        # (Once Sport's commercial GUI app needs Session 1+, which the service
        # can't provide). All Session-0-safe compute and the rest of the
        # pipeline (upload, video, ntfy, etc.) live in the service. When the
        # tray finishes its portion it flips state.json (pipeline_complete, or
        # the legacy ball_tracking_complete for in-flight groups) and the
        # service picks it up for the YouTube upload.
        #
        # When [PIPELINE] is active AND it contains a tray-runtime step (e.g.
        # autocam), the tray runs the PipelineProcessor(runtime=tray) +
        # discovery. Otherwise it runs nothing. Import discipline: we never
        # import the ONNX/cv2/av chain here — get_step_meta only reads cheap
        # registry metadata, and the tray bundle's register_steps drops the
        # heavy steps that fail to import.
        self._create_processors()

    def _create_processors(self) -> None:
        """The processors the current settings need, not started yet."""
        self.pipeline_processor = None
        self.pipeline_discovery_processor = None
        self.community_plugin_loader = None

        if self.config and self.config.pipeline.is_active():
            # Register built-in steps, then community (unsigned, local, opt-in)
            # plugins, so community steps are available in the tray runtime too
            # (matching the service). Load order: built-in -> community -> TTT.
            # community_loader is stdlib-only, so this stays import-light.
            if self.config.pipeline.community_plugins_enabled:
                try:
                    import video_grouper.pipeline.register_steps  # noqa: F401
                    from video_grouper.plugins.community_loader import (
                        CommunityPluginLoader,
                    )

                    self.community_plugin_loader = CommunityPluginLoader(
                        Path(self.config.storage.path) / "plugins" / "community"
                    )
                    self.community_plugin_loader.load_plugins()
                    logger.info(
                        "Tray: community plugins enabled, %d loaded",
                        len(self.community_plugin_loader.get_loaded()),
                    )
                except Exception:
                    logger.warning(
                        "Tray: failed to load community plugins", exc_info=True
                    )

            if self._pipeline_has_tray_step():
                from video_grouper.task_processors.pipeline_discovery_processor import (
                    PipelineDiscoveryProcessor,
                )
                from video_grouper.task_processors.pipeline_processor import (
                    PipelineProcessor,
                )

                self.pipeline_processor = PipelineProcessor(
                    storage_path=self.config.storage.path,
                    config=self.config,
                    upload_processor=None,
                    runtime="tray",
                )
                self.pipeline_processor.hold_new_items = lambda: (
                    self._new_config is not None
                )
                self.pipeline_discovery_processor = PipelineDiscoveryProcessor(
                    storage_path=self.config.storage.path,
                    config=self.config,
                    pipeline_processor=self.pipeline_processor,
                    poll_interval=30,
                )
            else:
                logger.info(
                    "Tray: [PIPELINE] active but no tray-runtime step configured; "
                    "nothing to run here (the service runs the compute steps)."
                )
        elif not self.config:
            logger.warning("No config loaded, skipping processor initialization")

    def _pipeline_has_tray_step(self) -> bool:
        """True if this tray must run a pipeline processor (see ``tray_runs_pipeline``)."""
        return tray_runs_pipeline(self.config)

    def _log_to_storage(self) -> None:
        # Switch logging from the bootstrap LOCALAPPDATA path to
        # the configured storage path (<storage>/logs/...) so the
        # tray's log lands alongside the service's, where the
        # dashboard expects it. We call ``setup_logging`` directly
        # (not ``setup_logging_from_config``) so we can pin
        # ``app_name="video_grouper_tray"`` — otherwise we'd
        # collide with the service's open handle on
        # ``video_grouper.log`` and Windows would fail us with
        # PermissionError. ``setup_logging`` removes existing
        # handlers FIRST, so on failure we re-establish the
        # bootstrap path so the tray never silently goes log-less.
        storage_path = self.config and getattr(self.config.storage, "path", None)
        if storage_path:
            try:
                setup_logging(
                    level="DEBUG",
                    log_dir=Path(storage_path) / "logs",
                    app_name="video_grouper_tray",
                )
                logger.info(
                    "Tray logging re-routed to %s",
                    Path(storage_path) / "logs" / "video_grouper_tray.log",
                )
            except (PermissionError, OSError) as exc:
                setup_logging(
                    level="DEBUG",
                    log_dir=_bootstrap_log_dir(),
                    app_name="video_grouper_tray",
                )
                logger.warning(
                    "Could not switch tray log to storage path "
                    "(%s); falling back to %s",
                    exc,
                    _bootstrap_log_dir(),
                )

    def _mtime(self) -> float:
        try:
            return self.config_path.stat().st_mtime
        except OSError:
            return 0.0

    async def follow_settings(self) -> None:
        """Take over settings saved while the tray runs: setup saves the storage
        folder, the port and the steps after the tray has started. A job that is
        running is finished first, with the settings it started with."""
        mtime = self._mtime()
        if mtime != self._settings_mtime and can_read_config(self.config_path):
            try:
                config = load_config(self.config_path)
            except Exception as exc:  # being written: read again next time
                logger.debug("Could not read the new settings: %s", exc)
                return
            self._settings_mtime = mtime
            self._new_config = config if config != self.config else None
        if self._new_config is None:
            return
        processor = self.pipeline_processor
        if processor is not None and processor._in_progress_item is not None:
            return

        logger.info("The settings changed; taking them over")
        await self._stop_processors()
        old_storage = self.config.storage.path if self.config else None
        self.config, self._new_config = self._new_config, None
        if self.config.storage.path != old_storage:
            self._log_to_storage()
        self.update_poller.status_url = self._web_url("/api/update/status")
        self._create_processors()
        await self._start_processors()

    async def _start_processors(self) -> None:
        if self.pipeline_processor:
            await self.pipeline_processor.start()
        if self.pipeline_discovery_processor:
            await self.pipeline_discovery_processor.start()

    async def _stop_processors(self) -> None:
        if self.pipeline_discovery_processor:
            await self.pipeline_discovery_processor.stop()
        if self.pipeline_processor:
            await self.pipeline_processor.stop()

    async def initialize(self):
        """Initialize the tray app asynchronously."""
        logger.info("Initializing SystemTrayIcon...")
        self.look_at_recording()
        await self._start_processors()
        logger.info("SystemTrayIcon initialization complete")

    async def shutdown(self):
        """Shutdown the tray app asynchronously."""
        logger.info("Shutting down SystemTrayIcon...")
        await self._stop_processors()
        logger.info("SystemTrayIcon shutdown complete")

    def init_ui(self):
        # The .ico holds only a 16-point picture, too small for a Mac.
        name = "icon.png" if sys.platform == "darwin" else "icon.ico"
        # Create tray icon - search multiple locations for PyInstaller compatibility
        icon_path = None
        candidates = []

        # 1. PyInstaller bundled data (via --add-data)
        if getattr(sys, "_MEIPASS", None):
            candidates.append(os.path.join(sys._MEIPASS, "video_grouper", name))

        # 2. Next to the executable (installed location)
        candidates.append(os.path.join(os.path.dirname(sys.executable), name))

        # 3. Relative to source file (development)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidates.append(os.path.join(script_dir, "..", name))

        for candidate in candidates:
            if os.path.exists(candidate):
                icon_path = candidate
                break

        if icon_path:
            self.setIcon(QIcon(icon_path))
            logger.info(f"Loaded tray icon from: {icon_path}")
        else:
            logger.warning(f"Icon not found in any location: {candidates}")
            # Set a default system icon so the tray is at least visible
            self.setIcon(
                self.style().standardIcon(self.style().StandardPixmap.SP_ComputerIcon)
            )
        self._icon = self.icon()
        self._folder_problem = ""
        # "on", "paused" ... as the camera last said; None before its first answer.
        self._recording: str | None = None
        self._recording_job: object | None = None
        self._show_tooltip()

        # Create context menu. Plan target: ≤ 4 items. The dashboard is
        # the entry point for everything else (config editor, setup
        # wizard, queue/camera/game state) — both nav links are on it.
        menu = QMenu()

        dashboard_action = QAction("Open Dashboard", self)
        dashboard_action.triggered.connect(self.open_dashboard)
        menu.addAction(dashboard_action)

        games_action = QAction("Open video folder", self)
        games_action.triggered.connect(self.open_games)
        menu.addAction(games_action)

        folder_action = QAction("Change video folder...", self)
        folder_action.triggered.connect(self.open_video_folder)
        menu.addAction(folder_action)

        self.restart_action = QAction("Restart Service", self)
        self.restart_action.triggered.connect(self.restart_service)
        menu.addAction(self.restart_action)

        # Pause/resume recording. Only cameras that support it (Reolink)
        # have it, and the camera is usually added after the tray starts,
        # so whether to show it is decided each time the menu opens.
        self.recording_action = QAction("Pause Recording", self)
        self.recording_action.triggered.connect(self.toggle_recording)
        menu.addAction(self.recording_action)
        self._show_recording()
        self._show_recording_action()
        # The person may have switched it in the camera's own app.
        menu.aboutToShow.connect(self.look_at_recording)

        menu.addSeparator()

        # Install Update -- hidden by default. Surfaced when the
        # service reports a pending_version AND auto_update=false.
        # In auto_update=true mode the service installs on its own
        # once the pipeline quiesces; the tray shows a notification
        # but no clickable menu item.
        self.install_update_action = QAction("Install Update", self)
        self.install_update_action.triggered.connect(self.apply_pending_update)
        self.install_update_action.setVisible(False)
        menu.addAction(self.install_update_action)

        # Configuration action
        config_action = QAction("Configuration", self)
        config_action.triggered.connect(self.open_dashboard)
        menu.addAction(config_action)

        exit_action = QAction("Exit", self)
        exit_action.triggered.connect(self.exit_app)
        if sys.platform == "darwin":
            exit_action.setText("Quit Soccer-Cam")
            self._add_open_at_login(menu)
        menu.addAction(exit_action)

        self.setContextMenu(menu)

        # Connect signals
        self.activated.connect(self.icon_activated)
        self.update_pending_signal.connect(self.on_update_pending)
        self.update_cleared_signal.connect(self.on_update_cleared)
        self.service_restarted_signal.connect(self.on_service_restarted)
        self.video_folder_signal.connect(self.on_video_folder_problem)
        self.waiting_games_signal.connect(self.on_waiting_games)
        self.recording_signal.connect(self.on_recording)
        self.messageClicked.connect(self._message_clicked)

    def _add_open_at_login(self, menu: QMenu) -> None:
        from video_grouper.mac import main as mac

        if mac.app_path() is None:  # from source there is no app to open
            return
        action = menu.addAction("Open at login")
        action.setCheckable(True)
        action.setChecked(mac.opens_at_login())
        action.toggled.connect(self._open_at_login)

    def _open_at_login(self, wanted: bool) -> None:
        from video_grouper.mac import main as mac

        try:
            mac.open_at_login(wanted)
        except OSError as exc:
            logger.warning("Could not change opening at login: %s", exc)
            self.showMessage(
                "Soccer-Cam",
                f"Could not change opening at login. {exc}",
                QSystemTrayIcon.MessageIcon.Warning,
            )

    def start_update_checker(self):
        """Start the background poller that mirrors the service's
        update state into the tray UI."""
        self.update_poller = UpdateStatusPoller(
            status_url=self._web_url("/api/update/status"),
            on_pending=lambda v, auto: self.update_pending_signal.emit(v, auto),
            on_cleared=lambda: self.update_cleared_signal.emit(),
        )
        self.update_poller.start()
        self.folder_poller = VideoFolderPoller(
            lambda: self._web_url("/api/video-folder"),
            self.video_folder_signal.emit,
        )
        self.folder_poller.start()
        self.waiting_poller = WaitingGamesPoller(
            lambda: self._web_url("/api/waiting-games"),
            self.waiting_games_signal.emit,
        )
        self.waiting_poller.start()

    def icon_activated(self, reason):
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self.open_dashboard()

    def _web_url(self, path: str = "/") -> str:
        """Build the local web app URL using configured port (default 8765)."""
        port = 8765
        if self.config is not None:
            port = getattr(self.config.ttt, "auth_server_port", 8765) or 8765
        return f"http://localhost:{port}{path}"

    def showMessage(self, *args) -> None:  # noqa: N802 -- Qt's name
        self._message_action = None
        super().showMessage(*args)

    def on_video_folder_problem(self, problem: str) -> None:
        """A game would be lost: say so at once. Clicking it opens Settings."""
        self._folder_problem = problem
        self._show_tooltip()
        if problem:
            self.showMessage(
                "Soccer-Cam can't save games",
                problem,
                QSystemTrayIcon.MessageIcon.Critical,
            )
            self._message_action = self.open_video_folder

    def _show_tooltip(self) -> None:
        paused = recording.TOOLTIP if self._recording == "paused" else ""
        self.setToolTip(
            self._folder_problem or paused or f"Soccer-Cam v{self.full_version}"
        )

    def on_waiting_games(self, names: list[str]) -> None:
        title, text, page = waiting_message(names)
        self.showMessage(title, text, QSystemTrayIcon.MessageIcon.Information)
        self._message_action = lambda: self._open_page(page)

    def _open_page(self, path: str) -> None:
        webbrowser.open(self._web_url(path))

    def _message_clicked(self) -> None:
        if self._message_action:
            self._message_action()

    def open_games(self) -> None:
        """The folder with the games, in File Explorer or the Finder."""
        if self.config is None:  # another Windows user's
            self.open_video_folder()
            return
        folder = os.path.abspath(self.config.storage.path)
        if os.path.isdir(folder):
            if sys.platform == "darwin":
                subprocess.run(["/usr/bin/open", folder], check=False)
            else:
                os.startfile(folder)
            return
        self.showMessage(
            "Can't open the video folder",
            f"{folder} isn't there. If it's on a drive you plug in, plug it in. Or "
            "click here to choose another folder.",
            QSystemTrayIcon.MessageIcon.Warning,
        )
        self._message_action = self.open_video_folder

    def open_video_folder(self) -> None:
        """The folders in Settings, or the step about them while setup goes on."""
        setup = config_needs_onboarding(self.config_path)
        self._open_page("/setup/storage" if setup else "/config#sec-video-folders")

    def open_dashboard(self):
        """Open the dashboard / status page in the default browser."""
        try:
            webbrowser.open(self._web_url("/"))
        except Exception as e:
            logger.error(f"Could not launch browser: {e}", exc_info=True)
            self.showMessage(
                "Dashboard",
                f"Could not open browser: {e}",
                QSystemTrayIcon.MessageIcon.Critical,
            )

    def on_config_saved(self):
        """Hook for any post-save reloads. The web config editor saves
        directly so this is currently a no-op kept for legacy callers."""
        self.config = load_config(self.config_path)
        logger.info("Configuration saved.")

    @staticmethod
    def _reolink_camera(config: Config):
        """The camera Pause Recording is for; None without one."""
        return next((c for c in config.cameras if c.type == "reolink"), None)

    def _show_recording_action(self) -> None:
        try:
            camera = self._reolink_camera(load_config(self.config_path))
        except Exception as e:  # being written, or another user's
            logger.debug("Could not read the cameras for the menu: %s", e)
            return
        self.recording_action.setVisible(camera is not None)
        if camera is None:
            self._recording = self._recording_job = None
            self._show_recording()

    def _show_recording(self) -> None:
        """The menu item, and a pause where it is seen without opening the menu."""
        self.recording_action.setText(recording.LABELS[self._recording])
        self.recording_action.setEnabled(self._recording in ("on", "paused"))
        paused = self._recording == "paused"
        self.setIcon(recording.paused_icon(self._icon) if paused else self._icon)
        self._show_tooltip()

    def look_at_recording(self) -> None:
        """Show what the camera says now."""
        self._show_recording_action()
        if self.recording_action.isVisible() and self._recording_job is None:
            self._ask_camera(None)

    def toggle_recording(self) -> None:
        """Pause or resume recording: what the menu item said."""
        self.recording_action.setEnabled(False)
        self._ask_camera(self._recording == "paused")

    def _ask_camera(self, enable: bool | None) -> None:
        """Switch the camera's recording, or only read it (None), on a thread: the
        camera can take seconds, and the tray's own event loop is running here."""
        # A click replaces a reading that still goes on; its answer is then ignored.
        job = self._recording_job = object()

        def work():
            state = "unknown" if enable is None else ""
            message = ""
            try:
                config = load_config(self.config_path)
                camera = self._reolink_camera(config)
                if camera is None:
                    raise ValueError("No Reolink camera configured")
                state, message = asyncio.run(
                    recording.ask_camera(camera, config.storage.path, enable)
                )
            except Exception as e:
                logger.error("Error asking the camera about recording: %s", e)
                if enable is not None:
                    message = f"Error: {e}"
            self.recording_signal.emit(job, state, message)

        threading.Thread(target=work, name="camera-recording", daemon=True).start()

    def on_recording(self, job: object, state: str, message: str) -> None:
        """``state`` is empty when a click changed nothing."""
        if job is not self._recording_job:
            return
        self._recording_job = None
        was_paused = self._recording == "paused"
        # A camera that is off stays paused; the menu alone says it doesn't answer.
        out_of_reach = state == "unknown" and was_paused
        if state and not out_of_reach:
            self._recording = state
        self._show_recording()
        if out_of_reach:
            self.recording_action.setText(recording.LABELS["unknown"])
            self.recording_action.setEnabled(False)
        if message:
            icon = QSystemTrayIcon.MessageIcon
            self.showMessage(
                "Recording", message, icon.Information if state else icon.Critical
            )
        elif state == "paused" and not was_paused:
            self.showMessage(*recording.PAUSED, QSystemTrayIcon.MessageIcon.Warning)

    def restart_service(self):
        """Restart the service on a thread: stopping it can take a minute."""
        self.restart_action.setEnabled(False)
        self.showMessage("Service", "Restarting the service...")

        def work():
            try:
                restart_service()
                error = ""
            except Exception as e:
                logger.error("Error restarting service: %s", e, exc_info=True)
                error = str(e) or type(e).__name__
            self.service_restarted_signal.emit(error)

        threading.Thread(target=work, name="restart-service", daemon=True).start()

    def on_service_restarted(self, error: str) -> None:
        self.restart_action.setEnabled(True)
        if error:
            self.showMessage(
                "Service",
                f"Could not restart the service. {error}",
                QSystemTrayIcon.MessageIcon.Critical,
            )
        else:
            self.showMessage("Service", "Service restarted successfully")

    def on_update_pending(self, version: str, auto_update: bool) -> None:
        """Surface a notification when the service stages a new version.

        Two flavours per the plan's Chrome-style UX:

        - ``auto_update=true``: brief informational toast. The service
          will install on its own once the pipeline goes idle. No menu
          item to click.
        - ``auto_update=false``: persistent notification + reveal the
          ``Install Update`` menu item so the user can drive the apply.

        On a Mac nothing is installed: the person is told where to get it.
        """
        if sys.platform == "darwin":
            from video_grouper.task_processors.update_check_processor import (
                UPDATE_ELSEWHERE_HINT,
            )

            self.showMessage(
                "Soccer-Cam",
                f"Version {version} is available. {UPDATE_ELSEWHERE_HINT}",
                QSystemTrayIcon.MessageIcon.Information,
            )
        elif auto_update:
            self.showMessage(
                "Soccer-Cam",
                f"Update v{version} ready. Will install automatically when idle.",
                QSystemTrayIcon.MessageIcon.Information,
            )
            self.install_update_action.setVisible(False)
        else:
            self.showMessage(
                "Soccer-Cam",
                f"Update v{version} ready -- choose Install Update from the tray menu.",
                QSystemTrayIcon.MessageIcon.Information,
            )
            self.install_update_action.setText(f"Install Update v{version}")
            self.install_update_action.setVisible(True)

    def on_update_cleared(self) -> None:
        """Hide the Install Update menu item once the service confirms
        the staged update is no longer pending (installed or aborted)."""
        self.install_update_action.setVisible(False)
        self.install_update_action.setText("Install Update")

    def apply_pending_update(self) -> None:
        """POST /api/update/apply when the user clicks Install Update.

        The service answers 202 on a successful installer spawn, 409
        when nothing is staged, and 503 while the pipeline is busy. We
        surface the returned reason verbatim so the user can tell
        "nothing to install" apart from "still rendering".
        """
        import json
        import urllib.error
        import urllib.request

        url = self._web_url("/api/update/apply")
        try:
            # The service's CSRF guard (auth_server.host_and_origin_check)
            # rejects every state-changing request that arrives without an
            # Origin/Referer -- browsers always send one, urllib never does.
            # Without this header the tray's own Install Update click came
            # back 403 "Missing Origin/Referer on state-changing request",
            # so the manual upgrade path was dead on arrival. Send our own
            # base URL as the Origin: it is same-origin by construction and
            # keeps the rebinding/CSRF defense intact for real browsers
            # (which cannot forge this header).
            req = urllib.request.Request(
                url,
                method="POST",
                data=b"",
                headers={"Origin": self._web_url("")},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            self.showMessage(
                "Update",
                f"Update scheduled: {body.get('status', '?')}",
                QSystemTrayIcon.MessageIcon.Information,
            )
        except urllib.error.HTTPError as exc:
            try:
                body = json.loads(exc.read().decode("utf-8"))
                reason = body.get("reason") or body.get("status") or str(exc)
            except Exception:
                reason = str(exc)
            self.showMessage(
                "Update",
                reason,
                QSystemTrayIcon.MessageIcon.Warning,
            )
        except Exception as exc:
            logger.error("Could not POST /api/update/apply: %s", exc, exc_info=True)
            self.showMessage(
                "Update",
                f"Could not request install: {exc}",
                QSystemTrayIcon.MessageIcon.Critical,
            )

    def exit_app(self):
        """Exit the application."""
        if hasattr(self, "config_window") and self.config_window:
            self.config_window.close()

        # Kept in an attribute: asyncio itself holds a task only weakly.
        self._exit_task = asyncio.create_task(self._exit())

    async def _exit(self) -> None:
        try:
            await self.shutdown()
        finally:
            self.hide()
            if self.stop_service is not None:
                await asyncio.to_thread(self.stop_service)
            self.exited = True


def _configured_port(config_path: Path) -> int:
    try:
        return load_config(config_path).ttt.auth_server_port or 8765
    except Exception:  # no config yet: the service is about to write one
        return 8765


# A Mac app is also "activated" while it starts, and when one of its messages is
# clicked, which has a page of its own.
MAC_START_SECONDS = 5
MAC_CLICK_SECONDS = 1.0


class _MacEvents(QObject):
    """What macOS asks of the app: to open it again when it already runs, and to quit
    it (at logout, or from the Activity Monitor)."""

    def __init__(self, tray_app: SystemTrayIcon):
        super().__init__()
        self._tray_app = tray_app
        self._quitting = False
        self._started = time.monotonic()
        self._clicked = -MAC_CLICK_SECONDS * 2
        tray_app.messageClicked.connect(self._message_clicked)

    def _message_clicked(self) -> None:
        self._clicked = time.monotonic()

    def _open_dashboard(self) -> None:
        if time.monotonic() - self._clicked > MAC_CLICK_SECONDS * 2:
            self._tray_app.open_dashboard()

    def eventFilter(self, _app, event) -> bool:  # noqa: N802 -- Qt's name
        if event.type() == QEvent.Type.ApplicationActivate:
            # Not as it starts, nor when one of its own windows was opened.
            started = time.monotonic() - self._started > MAC_START_SECONDS
            if started and not any(
                w.isVisible() for w in QApplication.topLevelWidgets()
            ):
                # The click can be told after it.
                QTimer.singleShot(int(MAC_CLICK_SECONDS * 1000), self._open_dashboard)
        elif event.type() == QEvent.Type.Quit and not self._quitting:
            self._quitting = True
            self._tray_app.exit_app()
        return False


async def main(
    start_service: "Callable[[], Service] | None" = None, open_page: bool = False
):
    """Main entry point for the tray application.

    On a Mac, *start_service* starts the service, which runs under this app, and
    *open_page* opens the dashboard: the person has just opened the app."""
    # Config path: use CLI arg if provided, otherwise default
    if len(sys.argv) >= 2:
        config_path = Path(sys.argv[1])
    else:
        config_path = get_shared_data_path() / "config.ini"

    # Create lock file path in the same directory as the config
    config_dir = config_path.parent
    config_dir.mkdir(parents=True, exist_ok=True)
    lock_file_path = config_dir / TRAY_LOCK_FILENAME

    # Create and acquire lock
    lock = TrayAgentLock(str(lock_file_path))
    if not lock.acquire():
        logger.error("Another tray agent is already running. Exiting.")
        sys.exit(1)

    # Register cleanup function
    atexit.register(lock.release)

    service = None
    try:
        app = QApplication(sys.argv)
        app.setQuitOnLastWindowClosed(False)
        onboarding = config_needs_onboarding(config_path)
        if start_service is not None:
            service = start_service()

        # First-run detection: open the browser to the web wizard if needed.
        # The web wizard is hosted by the service (or Docker container) at
        # localhost:8765/setup. The tray no longer ships its own wizard.
        if onboarding or open_page:
            page = "/setup/welcome" if onboarding else "/"
            logger.info("Opening %s when the service answers", page)
            threading.Thread(
                target=open_when_ready,
                args=(
                    f"http://localhost:{_configured_port(config_path)}{page}",
                    _bootstrap_log_dir().parent / "starting.html",
                ),
                name="open-setup",
                daemon=True,
            ).start()

        # Initialize the tray application. SystemTrayIcon's __init__
        # re-routes the log file from %LOCALAPPDATA%\SoccerCam\logs
        # (the bootstrap path) to <storage>/logs/video_grouper_tray.log
        # once load_config has returned the user's configured storage
        # path, so the dashboard can find the tray log at a stable
        # well-known location without needing per-user-session
        # discovery.
        tray_app = SystemTrayIcon(config_path)
        if service is not None:
            tray_app.stop_service = service.stop
        await tray_app.initialize()
        tray_app.show()
        if sys.platform == "darwin":
            mac_events = _MacEvents(tray_app)
            app.installEventFilter(mac_events)

        # Keep the event loop running until Exit
        next_look = 0.0
        while not tray_app.exited:
            await asyncio.sleep(0.1)
            app.processEvents()
            if time.monotonic() >= next_look:
                try:
                    await tray_app.follow_settings()
                except Exception as exc:  # the icon stays, whatever happens
                    logger.error("Could not take over the settings: %s", exc)
                next_look = time.monotonic() + SETTINGS_CHECK_SECONDS

    except Exception as e:
        logger.error(f"Error in tray application: {e}")
        sys.exit(1)
    finally:
        # Ensure lock is released
        lock.release()


if __name__ == "__main__":
    asyncio.run(main())
