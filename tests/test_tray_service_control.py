"""Restarting the service from the tray, against a pretend Windows service."""

import sys

import pytest

if sys.platform != "win32":
    pytest.skip("the tray is Windows-only", allow_module_level=True)

import pywintypes
import win32service
import winerror

from video_grouper.tray import service_control


class PretendService:
    def __init__(self, state=win32service.SERVICE_RUNNING):
        self.state = state
        self.next = []
        self.calls = []
        self.fail = {}

    def _call(self, name, *args):
        self.calls.append((name, *args))
        if name in self.fail:
            raise pywintypes.error(self.fail[name], name, "Windows says no")

    def OpenSCManager(self, machine, database, access):
        self._call("manager", access)
        return "manager"

    def OpenService(self, manager, name, access):
        self._call("open", name, access)
        return "service"

    def QueryServiceStatus(self, service):
        if self.next:
            self.state = self.next.pop(0)
        return (0, self.state, 0, 0, 0, 0, 0)

    def ControlService(self, service, control):
        self._call("stop")
        self.next = [win32service.SERVICE_STOP_PENDING, win32service.SERVICE_STOPPED]

    def StartService(self, service, args):
        assert self.state == win32service.SERVICE_STOPPED
        self._call("start")
        self.next = [win32service.SERVICE_START_PENDING, win32service.SERVICE_RUNNING]

    def CloseServiceHandle(self, handle):
        self._call("close", handle)


@pytest.fixture
def service(monkeypatch):
    pretend = PretendService()
    for name in (
        "OpenSCManager",
        "OpenService",
        "QueryServiceStatus",
        "ControlService",
        "StartService",
        "CloseServiceHandle",
    ):
        monkeypatch.setattr(win32service, name, getattr(pretend, name))
    return pretend


def _names(service):
    return [call[0] for call in service.calls]


def test_it_stops_waits_and_starts_with_only_the_rights_users_have(service):
    service_control.restart_service(5, 0)
    assert _names(service) == ["manager", "open", "stop", "start", "close", "close"]
    assert service.calls[0][1] == win32service.SC_MANAGER_CONNECT
    assert service.calls[1][1:] == (
        "SoccerCamService",
        win32service.SERVICE_START
        | win32service.SERVICE_STOP
        | win32service.SERVICE_QUERY_STATUS,
    )
    assert service.state == win32service.SERVICE_RUNNING


def test_a_stopped_service_is_only_started(service):
    service.state = win32service.SERVICE_STOPPED
    service_control.restart_service(5, 0)
    assert "stop" not in _names(service) and "start" in _names(service)


def test_a_starting_service_is_waited_for_first(service):
    service.next = [win32service.SERVICE_START_PENDING, win32service.SERVICE_RUNNING]
    service_control.restart_service(5, 0)
    assert _names(service)[2:4] == ["stop", "start"]


def test_a_refusal_is_explained(service):
    service.fail["open"] = winerror.ERROR_ACCESS_DENIED
    with pytest.raises(service_control.ServiceControlError, match="did not allow it"):
        service_control.restart_service(5, 0)
    assert _names(service)[-1] == "close"


def test_a_service_that_does_not_stop_is_not_started(service):
    service.next = [win32service.SERVICE_STOP_PENDING]
    with pytest.raises(service_control.ServiceControlError, match="finished stopping"):
        service_control.restart_service(0, 0)
    assert "start" not in _names(service)
