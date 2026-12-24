"""soccer-cam finds a camera again when its router gives it a new address.

The camera is matched by serial number, never guessed; the poller searches
only after several missed polls and at most every few minutes.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from video_grouper.cameras import relocate
from video_grouper.cameras.discovery import DiscoveredCamera, DiscoveredDevice
from video_grouper.task_processors.camera_poller import CameraPoller
from video_grouper.utils.config import (
    CameraConfig,
    Config,
    StorageConfig,
    load_config,
    save_config,
)


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004 - overrides conftest's: real temp files
    yield None


def _cam_config(ip="192.168.1.20", serial="SN-1"):
    return CameraConfig(
        name="field",
        type="reolink",
        device_ip=ip,
        username="admin",
        password="pw",
        serial=serial,
    )


def _found(serial):
    return DiscoveredCamera(
        ip="",
        name="",
        model="Duo 3",
        mac="",
        firmware="",
        serial=serial,
        manufacturer="Reolink",
    )


def _network(*devices, serials):
    """A fake LAN: ``devices`` answer the sweep; ``serials`` is what each
    address reports when logged into (None: the login fails)."""
    probed: list[str] = []

    async def discover(timeout):
        return list(devices)

    async def identify(ip, user, password):
        probed.append(ip)
        serial = serials.get(ip)
        if serial is None:
            return None
        make = "dahua" if serial.startswith("DH") else "reolink"
        return make, _found(serial)

    return discover, identify, probed


# ── find_camera ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_camera_is_found_by_its_serial_among_others():
    discover, identify, probed = _network(
        DiscoveredDevice(ip="192.168.1.30", vendor="Reolink"),  # another Reolink
        DiscoveredDevice(ip="192.168.1.40", vendor="Dahua"),  # another make: not probed
        DiscoveredDevice(ip="192.168.1.55", vendor="Reolink"),  # ours, new address
        serials={
            "192.168.1.30": "SN-OTHER",
            "192.168.1.40": "DH-1",
            "192.168.1.55": "SN-1",
        },
    )
    ip = await relocate.find_camera(
        _cam_config(), "SN-1", discover=discover, identify=identify
    )
    assert ip == "192.168.1.55"
    assert "192.168.1.40" not in probed


@pytest.mark.asyncio
async def test_no_match_means_no_move():
    discover, identify, _ = _network(
        DiscoveredDevice(ip="192.168.1.30", vendor="Reolink"),
        serials={"192.168.1.30": "SN-OTHER"},
    )
    assert (
        await relocate.find_camera(
            _cam_config(), "SN-1", discover=discover, identify=identify
        )
        is None
    )


@pytest.mark.asyncio
async def test_the_stored_address_and_unknown_makes_are_handled():
    discover, identify, probed = _network(
        DiscoveredDevice(ip="192.168.1.20", vendor="Reolink"),  # the stored address
        DiscoveredDevice(ip="192.168.1.77", vendor=""),  # make unknown: probed
        serials={"192.168.1.77": "SN-1"},
    )
    ip = await relocate.find_camera(
        _cam_config(), "SN-1", discover=discover, identify=identify
    )
    assert ip == "192.168.1.77"
    assert probed == ["192.168.1.77"]


# ── identity ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_camera_set_up_without_a_serial_has_it_learned(tmp_path):
    camera = SimpleNamespace(
        name="field",
        config=_cam_config(serial=""),
        get_device_info=AsyncMock(
            return_value={"serial_number": "SN-1", "mac_address": "ec:71:db:00:00:01"}
        ),
    )
    assert relocate.known_serial(camera.config, str(tmp_path)) == ""
    assert await relocate.check_identity(camera, str(tmp_path)) == "ok"
    assert relocate.known_serial(camera.config, str(tmp_path)) == "SN-1"
    stored = json.loads((tmp_path / relocate.IDENTITY_FILE).read_text())
    assert stored == {"field": {"serial": "SN-1", "mac": "ec:71:db:00:00:01"}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answering", "verdict"),
    [("SN-1", "ok"), ("SN-OTHER", "wrong"), ("", "unknown")],
)
async def test_what_answers_at_the_address_is_checked_against_the_known_serial(
    tmp_path, answering, verdict
):
    camera = SimpleNamespace(
        name="field",
        config=_cam_config(),
        get_device_info=AsyncMock(return_value={"serial_number": answering}),
    )
    assert await relocate.check_identity(camera, str(tmp_path)) == verdict


def test_moving_a_camera_changes_its_address_and_drops_its_session():
    cfg = _cam_config()
    camera = SimpleNamespace(
        device_ip="192.168.1.20", config=cfg, _token="old", _token_expiry=9e18
    )
    relocate.move_camera(camera, "192.168.1.55")
    assert camera.device_ip == cfg.device_ip == "192.168.1.55"
    assert camera._token is None and camera._token_expiry == 0


def test_the_new_address_is_saved_in_the_config(tmp_path):
    path = tmp_path / "config.ini"
    save_config(
        Config(storage=StorageConfig(path=str(tmp_path)), cameras=[_cam_config()]), path
    )
    assert relocate.save_camera_address(path, "field", "192.168.1.55") is True
    assert load_config(path).cameras[0].device_ip == "192.168.1.55"
    assert (
        relocate.save_camera_address(path, "field", "192.168.1.55") is False
    )  # unchanged


# ── the poller ───────────────────────────────────────────────────────


def _poller(tmp_path, serial="SN-1"):
    camera = Mock()
    camera.name = "field"
    camera.config = _cam_config(serial=serial)
    camera.device_ip = camera.config.device_ip
    camera.check_availability = AsyncMock(return_value=False)
    camera.record_poll = Mock()
    config = Mock()
    config.cameras = [camera.config]
    poller = CameraPoller(str(tmp_path), config, camera, Mock(), poll_interval=60)
    path = tmp_path / "config.ini"
    save_config(
        Config(
            storage=StorageConfig(path=str(tmp_path)),
            cameras=[camera.config.model_copy()],
        ),
        path,
    )
    poller.config_path = path
    return poller, camera, path


@pytest.mark.asyncio
async def test_the_poller_looks_for_the_camera_after_three_missed_polls(
    tmp_path, monkeypatch
):
    poller, camera, path = _poller(tmp_path)
    find = AsyncMock(return_value="192.168.1.55")
    monkeypatch.setattr(relocate, "find_camera", find)

    await poller.discover_work()
    await poller.discover_work()
    find.assert_not_awaited()  # one or two misses are not a moved camera
    await poller.discover_work()

    find.assert_awaited_once()
    assert camera.config.device_ip == "192.168.1.55"
    assert load_config(path).cameras[0].device_ip == "192.168.1.55"


@pytest.mark.asyncio
async def test_a_search_is_not_repeated_every_poll(tmp_path, monkeypatch):
    poller, _, _ = _poller(tmp_path)
    find = AsyncMock(return_value=None)
    monkeypatch.setattr(relocate, "find_camera", find)
    for _ in range(6):
        await poller.discover_work()
    find.assert_awaited_once()  # then waits SEARCH_INTERVAL_SECONDS


@pytest.mark.asyncio
async def test_without_a_known_serial_there_is_no_search(tmp_path, monkeypatch, caplog):
    poller, camera, path = _poller(tmp_path, serial="")
    find = AsyncMock()
    monkeypatch.setattr(relocate, "find_camera", find)
    with caplog.at_level("INFO"):
        for _ in range(3):
            await poller.discover_work()
    find.assert_not_awaited()
    assert "serial number is not known yet" in caplog.text
    assert load_config(path).cameras[0].device_ip == "192.168.1.20"


@pytest.mark.asyncio
async def test_reaching_the_camera_resets_the_count_and_learns_its_identity(
    tmp_path, monkeypatch
):
    poller, camera, _ = _poller(tmp_path, serial="")
    find = AsyncMock()
    monkeypatch.setattr(relocate, "find_camera", find)
    learn = AsyncMock(return_value="ok")
    monkeypatch.setattr(relocate, "check_identity", learn)
    monkeypatch.setattr(poller, "_sync_files_from_camera", AsyncMock())
    monkeypatch.setattr(poller, "_should_reconcile", lambda: False)
    monkeypatch.setattr(poller, "_check_downloads_complete", AsyncMock())

    await poller.discover_work()
    await poller.discover_work()
    camera.check_availability.return_value = True
    await poller.discover_work()
    learn.assert_awaited_once()
    camera.check_availability.return_value = False
    await poller.discover_work()
    await poller.discover_work()
    find.assert_not_awaited()  # the count started again after the good poll


# ── narrowing before any login ───────────────────────────────────────


@pytest.mark.asyncio
async def test_a_known_mac_means_exactly_one_login():
    discover, identify, probed = _network(
        DiscoveredDevice(ip="192.168.1.30", vendor="Reolink"),
        DiscoveredDevice(ip="192.168.1.55", vendor="Reolink"),
        serials={"192.168.1.30": "SN-OTHER", "192.168.1.55": "SN-1"},
    )
    table = {"192.168.1.30": "aa:aa:aa:aa:aa:aa", "192.168.1.55": "ec:71:db:00:00:01"}
    ip = await relocate.find_camera(
        _cam_config(),
        "SN-1",
        "EC-71-DB-00-00-01",  # as Windows writes it
        discover=discover,
        identify=identify,
        neighbours=lambda: table,
    )
    assert ip == "192.168.1.55"
    assert probed == ["192.168.1.55"]  # the other Reolink never saw the login


@pytest.mark.asyncio
async def test_a_known_mac_not_on_the_network_means_no_login_at_all():
    discover, identify, probed = _network(
        DiscoveredDevice(ip="192.168.1.30", vendor="Reolink"),
        serials={"192.168.1.30": "SN-1"},
    )
    ip = await relocate.find_camera(
        _cam_config(),
        "SN-1",
        "ec:71:db:00:00:01",
        discover=discover,
        identify=identify,
        neighbours=lambda: {"192.168.1.30": "aa:aa:aa:aa:aa:aa"},
    )
    assert ip is None and probed == []


@pytest.mark.asyncio
async def test_without_a_mac_two_same_make_candidates_are_tried(caplog):
    discover, identify, probed = _network(
        DiscoveredDevice(ip="192.168.1.30", vendor="Reolink"),
        DiscoveredDevice(ip="192.168.1.55", vendor="Reolink"),
        serials={"192.168.1.30": "SN-OTHER", "192.168.1.55": "SN-1"},
    )
    with caplog.at_level("INFO"):
        ip = await relocate.find_camera(
            _cam_config(), "SN-1", discover=discover, identify=identify
        )
    assert ip == "192.168.1.55"
    assert probed == ["192.168.1.30", "192.168.1.55"]
    assert "trying 192.168.1.30, 192.168.1.55" in caplog.text
    assert "pw" not in caplog.text  # addresses are logged, never the login


@pytest.mark.asyncio
async def test_without_a_mac_the_logins_per_search_are_capped():
    devices = [
        DiscoveredDevice(ip=f"192.168.1.{i}", vendor="Reolink") for i in range(30, 36)
    ]
    discover, identify, probed = _network(*devices, serials={})
    assert (
        await relocate.find_camera(
            _cam_config(), "SN-1", discover=discover, identify=identify
        )
        is None
    )
    assert len(probed) == relocate.MAX_LOGIN_CANDIDATES


@pytest.mark.asyncio
async def test_a_camera_whose_serial_does_not_match_is_logged_out_and_left_alone(
    monkeypatch,
):
    """Through the real probe: login, GetDevInfo, Logout, and no move."""
    from unittest.mock import MagicMock, patch

    def reply(cmd, value):
        r = MagicMock()
        r.status_code = 200
        r.json.return_value = [{"cmd": cmd, "code": 0, "value": value}]
        return r

    client = AsyncMock()
    client.post.side_effect = [
        reply("Login", {"Token": {"name": "tok", "leaseTime": 3600}}),
        reply("GetDevInfo", {"DevInfo": {"serial": "SN-OTHER", "model": "Duo 3"}}),
        reply("Logout", {"rspCode": 200}),
    ]

    async def discover(timeout):
        return [DiscoveredDevice(ip="192.168.1.30", vendor="Reolink")]

    with patch("video_grouper.cameras.discovery.httpx.AsyncClient") as cls:
        cls.return_value.__aenter__.return_value = client
        ip = await relocate.find_camera(_cam_config(), "SN-1", discover=discover)
    assert ip is None
    urls = [c.args[0] for c in client.post.call_args_list]
    assert any("cmd=Logout&token=tok" in u for u in urls)
    assert not any("Set" in u for u in urls)  # nothing written to it


def test_neighbour_tables_are_read_in_windows_and_linux_formats():
    windows = """
Interface: 192.168.86.50 --- 0x5
  Internet Address      Physical Address      Type
  192.168.86.1          a4-91-b1-00-00-01     dynamic
  192.168.86.22         ec-71-db-00-00-01     dynamic
  192.168.86.255        ff-ff-ff-ff-ff-ff     static
"""
    linux = """IP address       HW type     Flags       HW address            Mask     Device
192.168.86.22    0x1         0x2         ec:71:db:00:00:01     *        eth0
192.168.86.9     0x1         0x0         00:00:00:00:00:00     *        eth0
"""
    assert relocate.parse_neighbours(windows) == {
        "192.168.86.1": "a4:91:b1:00:00:01",
        "192.168.86.22": "ec:71:db:00:00:01",
    }
    assert relocate.parse_neighbours(linux) == {"192.168.86.22": "ec:71:db:00:00:01"}


# ── review fixes ─────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_device_whose_mac_contradicts_the_setup_mac_is_not_recorded(tmp_path):
    cfg = _cam_config(serial="").model_copy(update={"mac": "ec:71:db:00:00:01"})
    camera = SimpleNamespace(
        name="field",
        config=cfg,
        get_device_info=AsyncMock(
            return_value={"serial_number": "SN-B", "mac_address": "aa:aa:aa:aa:aa:aa"}
        ),
    )
    assert await relocate.check_identity(camera, str(tmp_path)) == "wrong"
    assert not (tmp_path / relocate.IDENTITY_FILE).exists()


@pytest.mark.asyncio
async def test_an_identity_that_cannot_be_saved_does_not_stop_anything(
    tmp_path, monkeypatch
):
    camera = SimpleNamespace(
        name="field",
        config=_cam_config(serial=""),
        get_device_info=AsyncMock(return_value={"serial_number": "SN-1"}),
    )

    def broken(*a, **k):
        raise PermissionError("read-only")

    monkeypatch.setattr(relocate, "update_json", broken)
    assert await relocate.check_identity(camera, str(tmp_path)) == "ok"


@pytest.mark.asyncio
async def test_a_camera_that_gives_no_serial_is_not_asked_every_poll(
    tmp_path, monkeypatch
):
    poller, camera, _ = _poller(tmp_path, serial="")
    camera.check_availability.return_value = True
    camera.get_device_info = AsyncMock(return_value={"serial_number": ""})
    monkeypatch.setattr(poller, "_sync_files_from_camera", AsyncMock())
    monkeypatch.setattr(poller, "_should_reconcile", lambda: False)
    monkeypatch.setattr(poller, "_check_downloads_complete", AsyncMock())
    for _ in range(5):
        await poller.discover_work()
    camera.get_device_info.assert_awaited_once()  # then hourly


@pytest.mark.asyncio
async def test_searches_back_off_while_the_camera_stays_away(tmp_path, monkeypatch):
    import video_grouper.task_processors.camera_poller as cp

    poller, _, _ = _poller(tmp_path)
    find = AsyncMock(return_value=None)
    monkeypatch.setattr(relocate, "find_camera", find)
    clock = [1000.0]
    monkeypatch.setattr(cp.time, "monotonic", lambda: clock[0])

    starts = []
    for _ in range(3 * 60 * 24):  # three days of one-minute polls
        before = find.await_count
        await poller.discover_work()
        if find.await_count > before:
            starts.append(clock[0])
        clock[0] += 60
    gaps = [round((b - a) / 60) for a, b in zip(starts, starts[1:], strict=False)]
    assert gaps[:4] == [10, 20, 40, 60]
    assert set(gaps[3:]) == {60}  # never more often than hourly after that


@pytest.mark.asyncio
async def test_without_a_mac_later_searches_try_the_rest_and_known_makes_go_first():
    devices = [DiscoveredDevice(ip=f"192.168.1.{i}", vendor="") for i in (10, 11)] + [
        DiscoveredDevice(ip=f"192.168.1.{i}", vendor="Reolink")
        for i in (30, 31, 32, 33)
    ]
    tried = []
    for attempt in range(2):
        discover, identify, probed = _network(*devices, serials={})
        await relocate.find_camera(
            _cam_config(), "SN-1", discover=discover, identify=identify, attempt=attempt
        )
        tried.append(probed)
    assert tried[0] == ["192.168.1.30", "192.168.1.31", "192.168.1.32"]
    assert tried[1] == ["192.168.1.33", "192.168.1.10", "192.168.1.11"]


@pytest.mark.asyncio
async def test_an_unreadable_neighbour_table_falls_back_to_the_capped_probe():
    discover, identify, probed = _network(
        DiscoveredDevice(ip="192.168.1.55", vendor="Reolink"),
        serials={"192.168.1.55": "SN-1"},
    )
    ip = await relocate.find_camera(
        _cam_config(),
        "SN-1",
        "ec:71:db:00:00:01",
        discover=discover,
        identify=identify,
        neighbours=dict,  # nothing could be read
    )
    assert ip == "192.168.1.55" and probed == ["192.168.1.55"]


def test_a_stored_port_is_kept_when_the_camera_moves(tmp_path):
    cfg = _cam_config(ip="192.168.1.20:8080")
    camera = SimpleNamespace(device_ip=cfg.device_ip, config=cfg)
    relocate.move_camera(camera, "192.168.1.55")
    assert camera.device_ip == cfg.device_ip == "192.168.1.55:8080"
    path = tmp_path / "config.ini"
    save_config(
        Config(
            storage=StorageConfig(path=str(tmp_path)),
            cameras=[_cam_config(ip="192.168.1.20:8080")],
        ),
        path,
    )
    relocate.save_camera_address(path, "field", "192.168.1.55")
    assert load_config(path).cameras[0].device_ip == "192.168.1.55:8080"


def test_the_config_is_written_whole_and_atomically(tmp_path, monkeypatch):
    import os as _os

    path = tmp_path / "config.ini"
    save_config(
        Config(storage=StorageConfig(path=str(tmp_path)), cameras=[_cam_config()]), path
    )
    replaced = []
    real = _os.replace
    monkeypatch.setattr(
        "video_grouper.utils.private_files.os.replace",
        lambda a, b: (replaced.append((str(a), str(b))), real(a, b)),
    )
    relocate.save_camera_address(path, "field", "192.168.1.55")
    ((written, target),) = replaced
    assert written.startswith(str(path)) and written.endswith(".tmp")
    assert target == str(path)
    assert not list(tmp_path.glob("*.tmp"))


def test_a_config_restart_waits_for_an_upload_too():
    from video_grouper.video_grouper_app import SoccerCamApp as _App

    app = _App.__new__(_App)
    app.download_processors = {"field": SimpleNamespace(_in_progress_item=None)}
    app.upload_processor = SimpleNamespace(_in_progress_item=None)
    assert app._has_active_transfer() is False
    app.upload_processor._in_progress_item = object()
    assert app._has_active_transfer() is True


@pytest.mark.asyncio
async def test_another_camera_at_the_address_is_never_synced_from(
    tmp_path, monkeypatch
):
    """Two cameras swapped addresses: the poller refuses the wrong one and
    goes looking for this one by serial."""
    poller, camera, _ = _poller(tmp_path)
    camera.check_availability.return_value = True
    camera.get_device_info = AsyncMock(return_value={"serial_number": "SN-OTHER"})
    sync = AsyncMock()
    monkeypatch.setattr(poller, "_sync_files_from_camera", sync)
    find = AsyncMock(return_value=None)
    monkeypatch.setattr(relocate, "find_camera", find)
    for _ in range(3):
        await poller.discover_work()
    sync.assert_not_awaited()
    camera.record_poll.assert_called_with(False)
    find.assert_awaited_once()


@pytest.mark.asyncio
async def test_identity_is_checked_again_after_every_outage(tmp_path, monkeypatch):
    poller, camera, _ = _poller(tmp_path)
    camera.get_device_info = AsyncMock(return_value={"serial_number": "SN-1"})
    monkeypatch.setattr(poller, "_sync_files_from_camera", AsyncMock())
    monkeypatch.setattr(poller, "_should_reconcile", lambda: False)
    monkeypatch.setattr(poller, "_check_downloads_complete", AsyncMock())
    camera.check_availability.return_value = True
    await poller.discover_work()
    await poller.discover_work()
    assert camera.get_device_info.await_count == 1  # confirmed once
    camera.check_availability.return_value = False
    await poller.discover_work()
    camera.check_availability.return_value = True
    await poller.discover_work()
    assert camera.get_device_info.await_count == 2  # and again after the outage


def test_a_config_held_open_elsewhere_is_still_saved(tmp_path, monkeypatch):
    path = tmp_path / "config.ini"
    save_config(
        Config(storage=StorageConfig(path=str(tmp_path)), cameras=[_cam_config()]), path
    )

    def refuse(a, b):
        raise PermissionError("held open")

    monkeypatch.setattr("video_grouper.utils.private_files.os.replace", refuse)
    monkeypatch.setattr("video_grouper.utils.private_files.time.sleep", lambda s: None)
    relocate.save_camera_address(path, "field", "192.168.1.55")
    assert load_config(path).cameras[0].device_ip == "192.168.1.55"
    assert not list(tmp_path.glob("*.tmp"))
