"""Restart the Soccer-Cam service from the tray, as an ordinary Windows user.

The installer lets signed-in users start, stop and query this one service
(installer.nsi). ``win32serviceutil.RestartService`` asks Windows for full control
and is refused, so the service is opened here with exactly those rights.
"""

import time

import pywintypes
import win32service
import winerror

SERVICE_NAME = "SoccerCamService"
RIGHTS = (
    win32service.SERVICE_START
    | win32service.SERVICE_STOP
    | win32service.SERVICE_QUERY_STATUS
)


class ServiceControlError(Exception):
    """The service was not restarted; the text is for the user."""


_REASONS = {
    winerror.ERROR_ACCESS_DENIED: (
        "Windows did not allow it. Run the Soccer-Cam installer again to let "
        "signed-in users restart the service, or restart the computer."
    ),
    winerror.ERROR_SERVICE_DOES_NOT_EXIST: (
        "The Soccer-Cam service is not installed on this computer."
    ),
    winerror.ERROR_SERVICE_DISABLED: "The Soccer-Cam service is turned off in Windows.",
}


def restart_service(wait_seconds: float = 90, poll_seconds: float = 0.5) -> None:
    """Stop the service, wait until it has ended, and start it again. Blocks."""
    try:
        _restart(wait_seconds, poll_seconds)
    except pywintypes.error as exc:
        raise ServiceControlError(_REASONS.get(exc.winerror, exc.strerror)) from exc


def _restart(wait_seconds: float, poll_seconds: float) -> None:
    def wait_for(state: int, problem: str) -> None:
        deadline = time.monotonic() + wait_seconds
        while win32service.QueryServiceStatus(service)[1] != state:
            if time.monotonic() > deadline:
                raise ServiceControlError(problem)
            time.sleep(poll_seconds)

    manager = win32service.OpenSCManager(None, None, win32service.SC_MANAGER_CONNECT)
    try:
        service = win32service.OpenService(manager, SERVICE_NAME, RIGHTS)
        try:
            state = win32service.QueryServiceStatus(service)[1]
            if state == win32service.SERVICE_START_PENDING:
                # Windows refuses to stop a service that is still starting.
                wait_for(
                    win32service.SERVICE_RUNNING,
                    "It is still starting. Try again in a minute.",
                )
                state = win32service.SERVICE_RUNNING
            if state == win32service.SERVICE_RUNNING:
                try:
                    win32service.ControlService(
                        service, win32service.SERVICE_CONTROL_STOP
                    )
                except pywintypes.error as exc:
                    if exc.winerror != winerror.ERROR_SERVICE_NOT_ACTIVE:
                        raise
            wait_for(
                win32service.SERVICE_STOPPED,
                "It has not finished stopping. Try again in a minute.",
            )
            win32service.StartService(service, None)
            wait_for(win32service.SERVICE_RUNNING, "It did not start again.")
        finally:
            win32service.CloseServiceHandle(service)
    finally:
        win32service.CloseServiceHandle(manager)
