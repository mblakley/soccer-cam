"""TTTDeviceLink on its own: each verb maps onto the right TTT client calls
with the right arguments and gates (the check-in is one call, only signed in,
with a machine id and an address to check in at; an unregistered install
registers and checks in again), and every call fails on its own without
raising."""

import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from video_grouper.api_integrations.ttt_api import TTTApiClient, TTTApiError
from video_grouper.integrations.device_link import (
    CameraContact,
    CheckInReply,
    DeviceCamera,
    DeviceHealth,
)
from video_grouper.integrations.device_link.sources.ttt import TTTDeviceLink
from video_grouper.integrations.registry import IntegrationContext

CAPS = {"ffmpeg": True, "pipeline": False, "camera_type": "dahua", "camera_ip": "ip"}


def _client(signed_in=True):
    c = MagicMock(spec=TTTApiClient)
    c.ensure_signed_in.return_value = signed_in
    c.register_service.return_value = {"id": "svc-1"}
    c.has_session.return_value = True
    c.has_sync.return_value = True
    c.check_in.return_value = dict(REPLY)
    return c


def _cfg(camera_id="cam-1", machine_name="box"):
    return SimpleNamespace(camera_id=camera_id, machine_name=machine_name)


def _link(client=None, *, machine_id=None, **cfg):
    client = client or _client()
    return TTTDeviceLink(client, _cfg(**cfg), machine_id=machine_id), client


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def test_serves_only_when_ttt_is_enabled_and_shares_the_client():
    client = object()
    on = IntegrationContext(
        SimpleNamespace(ttt=SimpleNamespace(enabled=True)),
        ".",
        {"ttt": client},
    )
    link = TTTDeviceLink.from_context(on)
    assert isinstance(link, TTTDeviceLink)
    assert link._client is client

    off = IntegrationContext(SimpleNamespace(ttt=SimpleNamespace(enabled=False)), ".")
    assert TTTDeviceLink.from_context(off) is None


# ---------------------------------------------------------------------------
# register -> register_service, once
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_register_announces_the_service_once():
    link, client = _link()
    await link.register(CAPS)
    await link.register(CAPS)
    client.register_service.assert_called_once_with("box", CAPS)


@pytest.mark.asyncio
async def test_register_falls_back_to_the_host_name():
    link, client = _link(machine_name="")
    with patch(
        "video_grouper.integrations.device_link.sources.ttt.platform.node",
        return_value="host-7",
    ):
        await link.register(CAPS)
    client.register_service.assert_called_once_with("host-7", CAPS)


@pytest.mark.asyncio
async def test_register_waits_for_sign_in():
    client = _client(signed_in=False)
    link, _ = _link(client)
    await link.register(CAPS)
    client.register_service.assert_not_called()
    client.ensure_signed_in.return_value = True
    await link.register(CAPS)
    client.register_service.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", [None, {}, RuntimeError("down")])
async def test_register_retries_until_it_gets_an_id(outcome, caplog):
    client = _client()
    client.register_service.side_effect = [outcome, {"id": "svc-1"}]
    link, _ = _link(client)
    with caplog.at_level(logging.ERROR):
        await link.register(CAPS)  # never raises
    await link.register(CAPS)
    await link.register(CAPS)
    assert client.register_service.call_count == 2
    if isinstance(outcome, Exception):
        assert "failed to register service" in caplog.text


# ---------------------------------------------------------------------------
# check_in -> one check-in call
# ---------------------------------------------------------------------------

REACHABLE = CameraContact(reachable=True)
AWAY = CameraContact(reachable=False)

REPLY = {
    "registered": True,
    "throttled": False,
    "server_time": "2026-12-04T18:00:00Z",
    "next_report_due_at": "2026-12-04T18:02:00Z",
    "work_version": 7,
    "schedule_version": 3,
    "commands": [],
    "cameras": [],
}


def _body(client):
    (body,), _ = client.check_in.call_args
    return body


@pytest.mark.asyncio
async def test_check_in_is_one_call_with_the_announced_interval_and_health():
    client = _client()
    link, _ = _link(client, machine_id="me", camera_id="cam-typed")
    await link.register(CAPS)
    reply = await link.check_in(
        120,
        DeviceHealth(cpu_usage_percent=12.5, version="1.2.3"),
        {"": REACHABLE},
    )
    client.check_in.assert_called_once()
    assert _body(client) == {
        "p_machine_id": "me",
        "p_service_id": "svc-1",
        "p_next_check_in_seconds": 120,
        "p_health": {"cpu_usage_percent": 12.5, "version": "1.2.3"},
        "p_cameras": [{"camera_id": "cam-typed", "reachable": True}],
    }
    assert reply.reached is True
    assert (reply.work_version, reply.schedule_version) == (7, 3)
    assert reply.commands == [] and reply.camera_enabled == {}
    # Nothing else goes to TTT's API.
    client.register_device.assert_not_called()
    client.get_camera_config.assert_not_called()


@pytest.mark.asyncio
async def test_no_service_id_until_registered_and_no_health_sends_an_empty_object():
    link, client = _link(machine_id="me")
    await link.check_in(60)
    body = _body(client)
    assert "p_service_id" not in body
    assert body["p_health"] == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(("contact", "reachable"), [(REACHABLE, True), (AWAY, False)])
async def test_reports_what_the_poller_found(contact, reachable):
    link, client = _link(machine_id="me", camera_id="cam-9")
    await link.check_in(60, contacts={"front": contact})
    # The unnamed configured id is this install's only camera.
    assert _body(client)["p_cameras"] == [
        {"camera_id": "cam-9", "reachable": reachable}
    ]


@pytest.mark.asyncio
async def test_a_camera_with_no_contact_is_reported_without_a_claim():
    link, client = _link(machine_id="me", camera_id="cam-9")
    await link.check_in(60)
    # Reported (so its commands and enablement come back), but no contact claim.
    assert _body(client)["p_cameras"] == [{"camera_id": "cam-9"}]


@pytest.mark.asyncio
async def test_unnamed_camera_id_is_not_guessed_among_several_cameras():
    link, client = _link(machine_id="me", camera_id="cam-9")
    await link.check_in(60, contacts={"front": REACHABLE, "back": AWAY})
    assert _body(client)["p_cameras"] == [{"camera_id": "cam-9"}]


@pytest.mark.asyncio
async def test_each_camera_is_reported_once_and_at_most_64():
    client = _client()
    client.register_device.return_value = {
        "cameras": [
            {"name": "front", "camera_id": "c-1"},
            {"name": "alias", "camera_id": "c-1"},
        ]
        + [{"name": f"n{i}", "camera_id": f"x-{i}"} for i in range(70)]
    }
    link, _ = _link(client, machine_id="me", camera_id="")
    await link.register_cameras(CAMS)
    await link.check_in(60, contacts={"front": AWAY, "alias": REACHABLE})
    reported = _body(client)["p_cameras"]
    assert len(reported) == 64
    assert len({r["camera_id"] for r in reported}) == 64
    # One camera under two local names: reached if either name reached it.
    assert reported[0] == {"camera_id": "c-1", "reachable": True}


@pytest.mark.asyncio
async def test_no_camera_id_reports_no_cameras():
    link, client = _link(machine_id="me", camera_id="")
    await link.check_in(60, contacts={"front": REACHABLE})
    assert _body(client)["p_cameras"] == []


@pytest.mark.asyncio
async def test_commands_and_enablement_come_back_by_this_installs_camera_names():
    client = _client()
    client.register_device.return_value = {
        "cameras": [
            {"name": "front", "camera_id": "c-1"},
            {"name": "back", "camera_id": "c-2"},
        ]
    }
    client.check_in.return_value = {
        **REPLY,
        "commands": [
            {
                "id": "k-1",
                "camera_id": "c-1",
                "command_type": "skip_download",
                "parameters": {"group_dir": "g"},
                "created_at": "2026-12-04T17:59:00Z",
            },
            {"id": None, "command_type": "x"},  # malformed: dropped
        ],
        "cameras": [
            {"camera_id": "c-1", "camera_name": "Front field", "enabled": True},
            {"camera_id": "c-2", "camera_name": "Back field", "enabled": False},
        ],
    }
    link, _ = _link(client, machine_id="me")
    await link.register_cameras(
        [DeviceCamera("front", "S1", "reolink"), DeviceCamera("back", "S2", "dahua")]
    )
    reply = await link.check_in(60, contacts={"front": REACHABLE})
    assert _body(client)["p_cameras"] == [
        {"camera_id": "c-1", "reachable": True},
        {"camera_id": "c-2"},
    ]
    assert reply.camera_enabled == {"front": True, "back": False}
    (command,) = reply.commands
    assert (command.id, command.type, command.camera) == (
        "k-1",
        "skip_download",
        "front",
    )
    assert command.parameters == {"group_dir": "g"}


@pytest.mark.asyncio
async def test_the_unnamed_configured_camera_goes_by_ttts_name():
    client = _client()
    client.check_in.return_value = {
        **REPLY,
        "cameras": [{"camera_id": "cam-9", "camera_name": "default", "enabled": False}],
    }
    link, _ = _link(client, machine_id="me", camera_id="cam-9")
    assert (await link.check_in(60)).camera_enabled == {"default": False}


@pytest.mark.asyncio
async def test_an_unregistered_install_registers_and_checks_in_again(caplog):
    """TTT doesn't know this machine: register it (with no cameras when none
    were described), then check in again within the same call."""
    client = _client()
    client.check_in.side_effect = [{"registered": False, "server_time": "t"}, REPLY]
    client.register_device.return_value = {"machine_id": "me", "cameras": []}
    link, _ = _link(client, machine_id="me", machine_name="box", camera_id="")
    with caplog.at_level(logging.INFO):
        reply = await link.check_in(120)
    client.register_device.assert_called_once_with("me", "box", [])
    assert client.check_in.call_count == 2
    assert reply.reached and reply.work_version == 7
    assert "not registered" in caplog.text


@pytest.mark.asyncio
async def test_an_unregistered_install_registers_with_the_cameras_last_described():
    client = _client()
    client.register_device.return_value = {
        "cameras": [{"name": "front", "camera_id": "c-1"}]
    }
    link, _ = _link(client, machine_id="me", camera_id="")
    await link.register_cameras(CAMS)
    client.check_in.side_effect = [{"registered": False}, REPLY]
    await link.check_in(60)
    assert client.register_device.call_count == 2
    (_, _, cameras), _ = client.register_device.call_args
    assert [c["serial"] for c in cameras] == ["SER-1"]
    # The second check-in reports the camera the registration named.
    assert _body(client)["p_cameras"] == [{"camera_id": "c-1"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("registration", [RuntimeError("down"), "still unknown"])
async def test_an_unregistered_install_that_cannot_register_gets_no_news(
    registration,
):
    client = _client()
    if isinstance(registration, Exception):
        client.register_device.side_effect = registration
        client.check_in.return_value = {"registered": False}
    else:
        client.register_device.return_value = {"cameras": []}
        client.check_in.return_value = {"registered": False}
    link, _ = _link(client, machine_id="me")
    reply = await link.check_in(60)
    assert reply.reached is False and reply.camera_enabled is None


@pytest.mark.asyncio
async def test_a_throttled_check_in_says_how_long_to_wait():
    client = _client()
    client.check_in.return_value = {
        "registered": True,
        "throttled": True,
        "retry_after_seconds": 9,
    }
    link, _ = _link(client, machine_id="me")
    reply = await link.check_in(60)
    assert reply.retry_after == 9
    assert reply.reached is False and reply.camera_enabled is None
    assert reply.work_version is None


@pytest.mark.asyncio
async def test_a_failed_check_in_is_no_news_and_logged_once(caplog):
    client = _client()
    client.check_in.side_effect = RuntimeError("offline")
    link, _ = _link(client, machine_id="me")
    with caplog.at_level(logging.WARNING):
        assert (await link.check_in(60)).reached is False
        assert (await link.check_in(60)).reached is False
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1 and "offline" in warnings[0].getMessage()


@pytest.mark.asyncio
async def test_signed_out_check_in_sends_nothing_and_reports_no_news():
    link, client = _link(_client(signed_in=False), machine_id="me")
    assert await link.check_in(60, contacts={"front": REACHABLE}) == CheckInReply()
    client.check_in.assert_not_called()


@pytest.mark.asyncio
async def test_no_sync_addresses_no_check_in():
    client = _client()
    client.has_sync.return_value = False
    link, _ = _link(client, machine_id="me")
    assert link.can_check_in is False
    assert await link.check_in(60) == CheckInReply()
    client.check_in.assert_not_called()
    client.ensure_signed_in.assert_not_called()  # not even a renewal


@pytest.mark.asyncio
async def test_no_machine_id_no_check_in():
    link, client = _link(machine_id=None)
    assert link.can_check_in is False
    assert await link.check_in(60) == CheckInReply()
    client.check_in.assert_not_called()


@pytest.mark.asyncio
async def test_machine_id_is_looked_up_once_from_storage(tmp_path):
    client = _client()
    link = TTTDeviceLink(client, _cfg(), storage_path=str(tmp_path))
    with patch(
        "video_grouper.utils.machine_id.get_or_create_machine_id",
        return_value="m-1",
    ) as lookup:
        await link.check_in(60)
        await link.check_in(60)
    lookup.assert_called_once_with(str(tmp_path))
    assert _body(client)["p_machine_id"] == "m-1"


# ---------------------------------------------------------------------------
# register_cameras
# ---------------------------------------------------------------------------

CAMS = [
    DeviceCamera("front", "SER-1", "reolink", "RLC-81MA", "AA:BB:CC:00:11:22"),
    DeviceCamera("no-serial", "", "dahua"),
]


@pytest.mark.asyncio
async def test_registers_machine_and_cameras_and_checks_in_with_their_ids():
    client = _client()
    client.register_device.return_value = {
        "machine_id": "me",
        "cameras": [{"name": "front", "serial": "SER-1", "camera_id": "c-1"}],
    }
    link, _ = _link(client, machine_id="me", camera_id="cam-typed", machine_name="box")
    assert await link.register_cameras(CAMS) == {"front": "c-1"}
    machine_id, machine_name, cameras = client.register_device.call_args.args
    assert (machine_id, machine_name) == ("me", "box")
    assert cameras == [  # serial-less cameras are not sent
        {
            "name": "front",
            "serial": "SER-1",
            "camera_type": "reolink",
            "model": "RLC-81MA",
            "mac_address": "AA:BB:CC:00:11:22",
        }
    ]
    await link.check_in(60, contacts={"front": REACHABLE, "no-serial": AWAY})
    # The registered id replaces the hand-typed one.
    assert _body(client)["p_cameras"] == [{"camera_id": "c-1", "reachable": True}]


@pytest.mark.asyncio
async def test_registration_needs_a_session_and_a_machine_id():
    signed_out = _client(signed_in=False)
    link, _ = _link(signed_out, machine_id="me")
    assert await link.register_cameras(CAMS) == {}
    no_machine, client = _link(machine_id=None)
    assert await no_machine.register_cameras(CAMS) == {}
    signed_out.register_device.assert_not_called()
    client.register_device.assert_not_called()


@pytest.mark.asyncio
async def test_registration_errors_are_swallowed():
    client = _client()
    client.register_device.side_effect = RuntimeError("404")
    link, _ = _link(client, machine_id="me")
    assert await link.register_cameras(CAMS) == {}


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_acknowledge_and_complete_map_to_the_client():
    link, client = _link()
    await link.acknowledge_command("c1")
    await link.complete_command("c1", {"success": True, "message": "ok"})
    client.acknowledge_command.assert_called_once_with("c1")
    client.complete_command.assert_called_once_with(
        "c1", {"success": True, "message": "ok"}
    )


@pytest.mark.asyncio
async def test_delivered_command_reports_say_so():
    link, _ = _link()
    assert await link.acknowledge_command("c1") == "delivered"
    assert await link.complete_command("c1", {"success": True}) == "delivered"


@pytest.mark.asyncio
async def test_a_command_report_that_fails_never_raises_and_says_retry(caplog):
    client = _client()
    client.acknowledge_command.side_effect = RuntimeError("down")
    client.complete_command.side_effect = RuntimeError("down")
    link, _ = _link(client)
    with caplog.at_level(logging.WARNING):
        assert await link.acknowledge_command("c1") == "retry"
        assert (
            await link.complete_command("c1", {"success": False, "message": "x"})
            == "retry"
        )
    assert "could not acknowledge command c1, will try again" in caplog.text
    assert "could not complete command c1, will try again" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "outcome"),
    [
        (400, "refused"),
        (404, "refused"),
        (409, "refused"),
        (410, "refused"),
        (422, "refused"),
        (401, "retry"),
        (429, "retry"),
        (500, "retry"),
        (503, "retry"),
    ],
)
async def test_a_command_report_the_server_answers_with_an_error(status, outcome):
    client = _client()
    error = TTTApiError(f"HTTP {status}", status_code=status)
    client.acknowledge_command.side_effect = error
    client.complete_command.side_effect = error
    link, _ = _link(client)
    assert await link.acknowledge_command("c1") == outcome
    assert await link.complete_command("c1", {"success": True}) == outcome


@pytest.mark.asyncio
async def test_stitch_profiles_come_from_each_cameras_config():
    client = _client()
    client.register_device.return_value = {
        "cameras": [{"name": "front", "camera_id": "c-1"}]
    }
    client.get_camera_config.return_value = {"stitch_profile": {"seam_x": 1}}
    link, _ = _link(client, machine_id="me")
    await link.register_cameras(CAMS)
    assert await link.stitch_profiles() == {"front": {"seam_x": 1}}
    client.get_camera_config.assert_called_with("c-1")


@pytest.mark.asyncio
async def test_stitch_profiles_cant_say_while_signed_out_or_on_error():
    """None (can't say), not {} (none saved): the caller must not take a
    failed lookup as "no profile" and mark the change seen."""
    link, client = _link(_client(signed_in=False))
    assert await link.stitch_profiles() is None
    client.get_camera_config.assert_not_called()
    failing = _client()
    failing.get_camera_config.side_effect = RuntimeError("down")
    link, _ = _link(failing)
    assert await link.stitch_profiles() is None


@pytest.mark.asyncio
async def test_one_failed_camera_config_makes_the_profiles_unknown():
    client = _client()
    client.register_device.return_value = {
        "cameras": [
            {"name": "front", "camera_id": "c-1"},
            {"name": "back", "camera_id": "c-2"},
        ]
    }
    client.get_camera_config.side_effect = [
        {"stitch_profile": {"seam_x": 1}},
        RuntimeError("timed out"),
    ]
    link, _ = _link(client, machine_id="me")
    await link.register_cameras(
        [DeviceCamera("front", "S1", "reolink"), DeviceCamera("back", "S2", "reolink")]
    )
    assert await link.stitch_profiles() is None


@pytest.mark.asyncio
async def test_a_camera_ttt_refuses_gets_no_id(caplog):
    client = _client()
    client.register_device.return_value = {
        "cameras": [
            {
                "name": "front",
                "serial": "SER-1",
                "camera_id": "c-1",
                "error": "MAC does not match the registered camera",
            }
        ]
    }
    link, _ = _link(client, machine_id="me", camera_id="")
    with caplog.at_level(logging.WARNING):
        assert await link.register_cameras(CAMS) == {}
    assert "MAC does not match" in caplog.text


# ---------------------------------------------------------------------------
# An expired access token is refreshed, not read as signed out
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_expired_token_is_refreshed_and_the_service_registers(expired_ttt):
    expired_ttt.routes[("POST", "/api/internal/device-link/register-service")] = {
        "id": "svc-1"
    }
    link = TTTDeviceLink(expired_ttt.client, _cfg(camera_id=""), machine_id=None)
    await link.register(CAPS)
    assert link._service_id == "svc-1"
    assert expired_ttt.refreshes == 1


@pytest.mark.asyncio
async def test_an_expired_token_is_renewed_before_the_check_in(expired_ttt):
    """The check-in goes to the session's own address, renewed first; nothing
    goes to TTT's API."""
    link = TTTDeviceLink(expired_ttt.client, _cfg(camera_id="c-1"), machine_id="me")
    assert link.can_check_in is True
    reply = await link.check_in(120)
    assert expired_ttt.refreshes == 1
    (check_in,) = [r for r in expired_ttt.requests if r.url.path == "/check-in"]
    assert check_in.headers["apikey"] == "public-key"
    assert check_in.headers["Authorization"] == expired_ttt.bearer(check_in)
    assert check_in.headers["Authorization"].startswith("Bearer ")
    assert json.loads(check_in.content)["p_next_check_in_seconds"] == 120
    assert not [r for r in expired_ttt.requests if r.url.host == "ttt.example"]
    assert reply.reached is False  # the stub answers 404: no news


def test_registers_cameras_only_with_a_machine_id_and_a_session():
    link, client = _link(machine_id="me")
    client.has_session.return_value = True
    assert link.registers_cameras is True
    client.has_session.return_value = False
    assert link.registers_cameras is False
    no_machine, client = _link(machine_id=None)
    client.has_session.return_value = True
    assert no_machine.registers_cameras is False


# ---------------------------------------------------------------------------
# report_stuck_downloads -> report_stuck_downloads(machine_id, rows)
# ---------------------------------------------------------------------------


def _stuck(camera="front", **kw):
    from video_grouper.integrations.device_link import StuckDownload

    fields = {
        "camera": camera,
        "group": "2026.07.01-10.00.00",
        "file_name": "a.mp4",
        "recorded_at": "2026-07-01T10:00:00",
        "failed_attempts": 2,
        "error": "timed out",
        "last_failed_at": "2026-07-01T12:00:00",
    }
    fields.update(kw)
    return StuckDownload(**fields)


def _stuck_link(client=None, *, machine_id="me", ids=None):
    from video_grouper.integrations.ttt_cameras import TTTCameraIds

    cameras = TTTCameraIds(None)
    cameras.update(ids if ids is not None else {"front": "c-1", "back": "c-2"})
    client = client or _client()
    link = TTTDeviceLink(
        client,
        _cfg(),
        machine_id=machine_id,
        camera_ids=cameras,
        timezone="America/New_York",
    )
    return link, client


@pytest.mark.asyncio
async def test_stuck_downloads_go_out_under_ttt_camera_ids():
    link, client = _stuck_link()
    assert await link.report_stuck_downloads([_stuck(), _stuck("back", error=None)])
    client.report_stuck_downloads.assert_called_once_with(
        "me",
        [
            {
                "camera_id": "c-1",
                "group_dir": "2026.07.01-10.00.00",
                "file_name": "a.mp4",
                "recorded_at": "2026-07-01T10:00:00-04:00",
                "failed_attempts": 2,
                "error_message": "timed out",
                "last_failed_at": "2026-07-01T12:00:00",
            },
            {
                "camera_id": "c-2",
                "group_dir": "2026.07.01-10.00.00",
                "file_name": "a.mp4",
                "recorded_at": "2026-07-01T10:00:00-04:00",
                "failed_attempts": 2,
                "error_message": None,
                "last_failed_at": "2026-07-01T12:00:00",
            },
        ],
    )


@pytest.mark.asyncio
async def test_stuck_downloads_without_a_ttt_camera_are_left_out():
    link, client = _stuck_link()
    await link.report_stuck_downloads(
        [_stuck("unregistered"), _stuck(None), _stuck("front")]
    )
    (_, rows), _ = client.report_stuck_downloads.call_args
    assert [r["camera_id"] for r in rows] == ["c-1"]


@pytest.mark.asyncio
async def test_an_empty_list_is_sent_to_clear_ttts():
    link, client = _stuck_link()
    assert await link.report_stuck_downloads([]) is True
    client.report_stuck_downloads.assert_called_once_with("me", [])


@pytest.mark.asyncio
async def test_stuck_download_fields_fit_ttts_limits():
    link, client = _stuck_link()
    await link.report_stuck_downloads(
        [
            _stuck(
                error="x" * 900,
                recorded_at="not a time",
                last_failed_at=None,
                failed_attempts=-1,
            ),
            _stuck(file_name="f" * 256),  # longer than TTT takes: left out
            _stuck(group=""),
        ]
    )
    ((_, rows), _) = client.report_stuck_downloads.call_args
    (row,) = rows
    assert row["error_message"] == "x" * 500
    assert row["recorded_at"] is None and row["last_failed_at"] is None
    assert row["failed_attempts"] == 0


@pytest.mark.asyncio
async def test_at_most_500_stuck_downloads_are_sent():
    link, client = _stuck_link()
    await link.report_stuck_downloads(
        [_stuck(file_name=f"{i:04}.mp4") for i in range(600)]
    )
    ((_, rows), _) = client.report_stuck_downloads.call_args
    assert len(rows) == 500
    assert rows[0]["file_name"] == "0000.mp4"  # oldest first, as listed


@pytest.mark.asyncio
async def test_stuck_downloads_need_a_session_and_a_machine_id():
    signed_out, client = _stuck_link(_client(signed_in=False))
    assert await signed_out.report_stuck_downloads([_stuck()]) is False
    client.report_stuck_downloads.assert_not_called()
    no_machine, client = _stuck_link(machine_id=None)
    assert await no_machine.report_stuck_downloads([_stuck()]) is False
    client.report_stuck_downloads.assert_not_called()


@pytest.mark.asyncio
async def test_a_failing_stuck_report_is_swallowed_and_logged_once(caplog):
    client = _client()
    client.report_stuck_downloads.side_effect = RuntimeError("404 machine")
    link, _ = _stuck_link(client)
    with caplog.at_level(logging.WARNING):
        assert await link.report_stuck_downloads([_stuck()]) is False
        assert await link.report_stuck_downloads([_stuck()]) is False
    warnings = [r for r in caplog.records if "stuck downloads" in r.getMessage()]
    assert len(warnings) == 1 and warnings[0].levelno == logging.WARNING
    assert "404 machine" in warnings[0].getMessage()

    client.report_stuck_downloads.side_effect = None
    caplog.clear()
    assert await link.report_stuck_downloads([_stuck()]) is True
    client.report_stuck_downloads.side_effect = RuntimeError("down again")
    with caplog.at_level(logging.WARNING):
        await link.report_stuck_downloads([_stuck()])
    assert "down again" in caplog.text  # a new failure after a success is news


@pytest.mark.asyncio
async def test_an_unnamed_stuck_download_goes_under_the_only_camera():
    """Old state.json entries carry no camera name; with one camera it can only be that one."""
    link, client = _stuck_link(ids={"front": "c-1"})
    await link.report_stuck_downloads([_stuck(None)])
    (_, rows), _ = client.report_stuck_downloads.call_args
    assert [r["camera_id"] for r in rows] == ["c-1"]


@pytest.mark.asyncio
async def test_a_check_in_reply_carries_the_account_it_was_sent_as():
    client = _client()
    client.check_in.return_value = {
        **REPLY,
        TTTApiClient.CHECK_IN_ACCOUNT_KEY: "user-a",
    }
    link, _ = _link(client, machine_id="me")
    reply = await link.check_in(120)
    assert reply.reached and reply.account == "user-a"
    client.check_in.return_value = dict(REPLY)  # a token naming no account
    assert (await link.check_in(120)).account is None


# ---------------------------------------------------------------------------
# report_quota_project -> set_youtube_quota_project(project_id)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_quota_project_id_is_sent_while_signed_in():
    link, client = _link()
    assert await link.report_quota_project("soccer-cam-abc12345") == "delivered"
    client.set_youtube_quota_project.assert_called_once_with("soccer-cam-abc12345")

    link, client = _link(_client(signed_in=False))
    assert await link.report_quota_project("soccer-cam-abc12345") == "retry"
    client.set_youtube_quota_project.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "outcome"),
    [
        (404, "retry"),
        (403, "retry"),
        (502, "retry"),
        (None, "retry"),
        (422, "refused"),
        (400, "refused"),
    ],
)
async def test_quota_project_id_not_taken(status, outcome, caplog):
    link, client = _link()
    client.set_youtube_quota_project.side_effect = TTTApiError("no", status_code=status)
    assert await link.report_quota_project("soccer-cam-abc12345") == outcome
    if status == 404:  # TTT doesn't offer it: not worth a warning
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
