"""The Mac app's program: the menu-bar icon, and the processes it starts.

Without arguments it is the icon in the menu bar. The other roles are the same
program started again with an argument, as in the Windows service.
"""

import asyncio
import logging
import plistlib
import subprocess
import sys
from pathlib import Path

from video_grouper.mac.service import SERVICE_ARG

logger = logging.getLogger(__name__)

BUNDLE_ID = "io.github.mblakley.soccer-cam"
# macOS starts the app with this when the person logs in: no page is opened then.
AT_LOGIN_ARG = "--at-login"


def app_path() -> Path | None:
    """Soccer-Cam.app, when this runs from it."""
    if not getattr(sys, "frozen", False):
        return None
    return next((p for p in Path(sys.executable).parents if p.suffix == ".app"), None)


def in_a_lasting_place(app: Path) -> bool:
    """Whether the app is where it can stay: not in the disk image it came in, nor
    in the hidden copy macOS runs a downloaded app from until it is moved."""
    return app.parts[1:2] != ("Volumes",) and "AppTranslocation" not in app.parts


# ---- Open at login ------------------------------------------------------------


def _login_file() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{BUNDLE_ID}.plist"


def opens_at_login() -> bool:
    return _login_file().exists()


def open_at_login(wanted: bool) -> None:
    file = _login_file()
    if not wanted:
        file.unlink(missing_ok=True)
        return
    app = app_path()
    if app is None:
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    command = ["/usr/bin/open", "-g", str(app), "--args", AT_LOGIN_ARG]
    agent = {"Label": BUNDLE_ID, "ProgramArguments": command, "RunAtLoad": True}
    file.write_bytes(plistlib.dumps(agent))


def _login_as_wanted() -> None:
    """On at the first start. After that as the person left it, with the app's place
    kept up to date."""
    from video_grouper.utils.paths import get_shared_data_path

    asked = get_shared_data_path() / "open-at-login-asked"
    try:
        if opens_at_login() or not asked.exists():
            open_at_login(True)
            asked.touch()
    except OSError as exc:  # it works without
        logger.warning("Could not set Soccer-Cam to open at login: %s", exc)


# ---- Roles --------------------------------------------------------------------


def _menu_bar() -> None:
    from video_grouper.mac import service

    app = app_path()
    if app is not None and not in_a_lasting_place(app):
        text = "Move Soccer-Cam to the Applications folder first, and open it there."
        script = f'display alert "Soccer-Cam" message "{text}"'
        subprocess.run(["/usr/bin/osascript", "-e", script], check=False)
        return
    from video_grouper.tray import main as tray

    if app is not None:
        _login_as_wanted()
    at_login = AT_LOGIN_ARG in sys.argv
    sys.argv[1:] = [a for a in sys.argv[1:] if a != AT_LOGIN_ARG]
    asyncio.run(tray.main(service.start, open_page=not at_login))


def main() -> int:
    role = sys.argv[1] if len(sys.argv) > 1 else ""
    if role == SERVICE_ARG:
        from video_grouper.mac import service

        return service.run()
    if role == "--processing-worker":
        from video_grouper.pipeline import step_process

        return step_process.command(sys.argv[1:])
    if role == "--runtime-report":
        from video_grouper.inference import runtime_select

        return runtime_select.command(sys.argv[1:])
    if role == "--tracking-check":
        from video_grouper.pipeline import self_check

        return self_check.command(sys.argv[1:])
    _menu_bar()
    return 0


if __name__ == "__main__":
    sys.exit(main())
