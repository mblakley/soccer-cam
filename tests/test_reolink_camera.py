import logging
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from video_grouper.cameras.reolink import ReolinkCamera
from video_grouper.utils.config import CameraConfig

logging.basicConfig(level=logging.INFO)


# ── Helpers ───────────────────────────────────────────────────────────


def _make_config():
    return CameraConfig(
        name="default",
        type="reolink",
        device_ip="192.168.1.200",
        username="admin",
        password="admin",
        channel=0,
    )


def _login_response():
    """Successful login JSON response."""
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = [
        {
            "cmd": "Login",
            "code": 0,
            "value": {
                "Token": {"name": "abc123", "leaseTime": 3600},
            },
        }
    ]
    return resp


def _success_response(cmd, value):
    """Generic successful API JSON response."""
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = [{"cmd": cmd, "code": 0, "value": value}]
    resp.text = str(resp.json.return_value)
    return resp


def _error_response(cmd, code=1, detail="some error"):
    """Generic error API JSON response."""
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = [{"cmd": cmd, "code": code, "error": {"detail": detail}}]
    resp.text = str(resp.json.return_value)
    return resp


def _file_dict(name, start_tuple, end_tuple, size):
    """Build a Reolink SearchResult.File entry from (Y,M,D,h,m,s) tuples."""
    sy, sm, sd, sh, smin, ss = start_tuple
    ey, em, ed, eh, emin, es = end_tuple
    return {
        "name": name,
        "StartTime": {
            "year": sy,
            "mon": sm,
            "day": sd,
            "hour": sh,
            "min": smin,
            "sec": ss,
        },
        "EndTime": {
            "year": ey,
            "mon": em,
            "day": ed,
            "hour": eh,
            "min": emin,
            "sec": es,
        },
        "size": size,
    }


def _month_bitmap(year, month, active_days):
    """31-char bitmap (1 per day, day 1 at index 0) marking the given days."""
    bits = ["0"] * 31
    for d in active_days:
        bits[d - 1] = "1"
    return {"year": year, "mon": month, "table": "".join(bits)}


# ── Initialization ────────────────────────────────────────────────────


class TestReolinkCameraInitialization:
    def test_init_with_config(self, tmp_path):
        config = _make_config()
        camera = ReolinkCamera(config=config, storage_path=str(tmp_path))
        assert camera.device_ip == "192.168.1.200"
        assert camera.username == "admin"
        assert camera.password == "admin"
        assert camera.channel == 0
        assert camera._token is None

    def test_properties(self, tmp_path):
        camera = ReolinkCamera(config=_make_config(), storage_path=str(tmp_path))
        assert isinstance(camera.connection_events, list)
        assert isinstance(camera.is_connected, bool)


# ── Token management ──────────────────────────────────────────────────


class TestReolinkTokenManagement:
    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_login_success(self, mock_log):
        mock_client = AsyncMock()
        mock_client.post.return_value = _login_response()

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )

        result = await camera._login(mock_client)
        assert result is True
        assert camera._token == "abc123"
        assert camera._token_expiry > 0

    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_login_failure(self, mock_log):
        mock_client = AsyncMock()
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = [
            {"cmd": "Login", "code": 1, "error": {"detail": "bad credentials"}}
        ]
        mock_client.post.return_value = resp

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )

        result = await camera._login(mock_client)
        assert result is False
        assert camera._token is None

    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_login_http_error(self, mock_log):
        mock_client = AsyncMock()
        resp = MagicMock()
        resp.status_code = 500
        mock_client.post.return_value = resp

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )

        result = await camera._login(mock_client)
        assert result is False


# ── Availability ──────────────────────────────────────────────────────


class TestReolinkCameraAvailability:
    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_check_availability_success(self, mock_log):
        mock_client = AsyncMock()
        mock_client.post.side_effect = [
            _login_response(),
            _success_response(
                "GetDevInfo",
                {"DevInfo": {"name": "Reolink", "model": "RLC-810A"}},
            ),
        ]

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )
        camera._is_connected = False
        camera._connection_events = []

        result = await camera.check_availability()
        assert result is True
        assert camera._is_connected is True
        assert len(camera._connection_events) == 1
        assert camera._connection_events[0]["event_type"] == "connected"

    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_check_availability_connection_error(self, mock_log):
        mock_client = AsyncMock()
        mock_client.post.side_effect = httpx.ConnectError("Connection refused")

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )
        camera._is_connected = True
        camera._connection_events = []

        result = await camera.check_availability()
        assert result is False
        assert camera._is_connected is False
        assert len(camera._connection_events) == 1
        assert camera._connection_events[0]["event_type"] == "disconnected"

    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_check_availability_no_state_change(self, mock_log):
        mock_client = AsyncMock()
        mock_client.post.side_effect = [
            _login_response(),
            _success_response(
                "GetDevInfo",
                {"DevInfo": {"name": "Reolink"}},
            ),
        ]

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )
        camera._is_connected = True
        camera._connection_events = []

        result = await camera.check_availability()
        assert result is True
        assert camera._is_connected is True
        assert len(camera._connection_events) == 0


# ── File operations ───────────────────────────────────────────────────


class TestReolinkCameraFileOperations:
    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_get_file_list_success(self, mock_log):
        mock_client = AsyncMock()
        search_value = {
            "SearchResult": {
                "Status": 0,
                "File": [
                    {
                        "name": "Rec/20240101/Rec_00_20240101120000.mp4",
                        "StartTime": {
                            "year": 2024,
                            "mon": 1,
                            "day": 1,
                            "hour": 12,
                            "min": 0,
                            "sec": 0,
                        },
                        "EndTime": {
                            "year": 2024,
                            "mon": 1,
                            "day": 1,
                            "hour": 12,
                            "min": 30,
                            "sec": 0,
                        },
                        "size": 320256446,
                    },
                ],
            }
        }
        mock_client.post.side_effect = [
            _login_response(),
            _success_response("Search", search_value),
        ]

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )

        start = datetime(2024, 1, 1, 12, 0, 0)
        end = datetime(2024, 1, 1, 13, 0, 0)
        files = await camera.get_file_list(start, end)

        assert len(files) == 1
        assert files[0]["path"] == "Rec/20240101/Rec_00_20240101120000.mp4"
        assert files[0]["startTime"] == "2024-01-01 12:00:00"
        assert files[0]["endTime"] == "2024-01-01 12:30:00"
        assert files[0]["size"] == 320256446

    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_get_file_list_empty(self, mock_log):
        mock_client = AsyncMock()
        mock_client.post.side_effect = [
            _login_response(),
            _success_response("Search", {"SearchResult": {"Status": 0}}),
        ]

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )

        files = await camera.get_file_list(datetime(2024, 1, 1), datetime(2024, 1, 2))
        assert files == []

    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_get_file_list_login_failure(self, mock_log):
        mock_client = AsyncMock()
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = [{"cmd": "Login", "code": 1, "error": {}}]
        mock_client.post.return_value = resp

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )

        files = await camera.get_file_list(datetime(2024, 1, 1), datetime(2024, 1, 2))
        assert files == []

    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_get_file_list_cross_month_uses_per_day_search(self, mock_log):
        """A cross-month range surfaces the camera's partial-File quirk:
        Search returns a multi-month Status bitmap *and* a single 'teaser'
        File from the start day, dropping every later day. The code must
        detect the multi-day query + bitmap and re-issue per-day Searches.

        Regression: HWM stuck at 2026-05-31 17:32:57 caused every poll on
        2026-06-01 to receive just that one stale file, so the 20 game
        segments recorded after the rollover were invisible to the poller.
        """
        teaser = _file_dict(
            "/mnt/sda/Mp4Record/2026-05-31/teaser.mp4",
            (2026, 5, 31, 17, 32, 22),
            (2026, 5, 31, 17, 32, 57),
            21023848,
        )
        cross_month_initial = {
            "SearchResult": {
                "channel": 0,
                "Status": [
                    _month_bitmap(2026, 5, [31]),
                    _month_bitmap(2026, 6, [1]),
                ],
                "File": [teaser],
            }
        }
        may_31_per_day = {"SearchResult": {"channel": 0, "File": [teaser]}}
        jun_1_per_day = {
            "SearchResult": {
                "channel": 0,
                "File": [
                    _file_dict(
                        "/mnt/sda/Mp4Record/2026-06-01/seg1.mp4",
                        (2026, 6, 1, 18, 25, 38),
                        (2026, 6, 1, 18, 30, 37),
                        768916546,
                    ),
                    _file_dict(
                        "/mnt/sda/Mp4Record/2026-06-01/seg2.mp4",
                        (2026, 6, 1, 18, 30, 38),
                        (2026, 6, 1, 18, 35, 38),
                        771701914,
                    ),
                    _file_dict(
                        "/mnt/sda/Mp4Record/2026-06-01/seg_last.mp4",
                        (2026, 6, 1, 19, 55, 39),
                        (2026, 6, 1, 20, 0, 39),
                        776953087,
                    ),
                ],
            }
        }

        mock_client = AsyncMock()
        mock_client.post.side_effect = [
            _login_response(),
            _success_response("Search", cross_month_initial),
            _success_response("Search", may_31_per_day),
            _success_response("Search", jun_1_per_day),
        ]

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )

        files = await camera.get_file_list(
            datetime(2026, 5, 31, 17, 31, 57),
            datetime(2026, 6, 1, 21, 30, 0),
        )

        paths = [f["path"] for f in files]
        assert len(files) == 4, (
            "Expected 4 files (1 from May 31 + 3 from Jun 1) after per-day "
            f"re-search, but got {len(files)}: {paths}"
        )
        assert any("seg1" in p for p in paths)
        assert any("seg_last" in p for p in paths)
        # Verify the per-day Searches were issued (login + 3 Searches)
        assert mock_client.post.call_count == 4

    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_get_file_list_cross_day_same_month_uses_per_day_search(
        self, mock_log
    ):
        """Cross-day within a single month: camera returns one-month bitmap
        and an empty File array. Must route to per-day search."""
        bitmap_initial = {
            "SearchResult": {
                "channel": 0,
                "Status": [_month_bitmap(2026, 5, [30, 31])],
                "File": [],
            }
        }
        may_30 = {
            "SearchResult": {
                "channel": 0,
                "File": [
                    _file_dict(
                        "/mnt/sda/Mp4Record/2026-05-30/a.mp4",
                        (2026, 5, 30, 12, 9, 22),
                        (2026, 5, 30, 12, 14, 21),
                        768596555,
                    ),
                ],
            }
        }
        may_31 = {
            "SearchResult": {
                "channel": 0,
                "File": [
                    _file_dict(
                        "/mnt/sda/Mp4Record/2026-05-31/b.mp4",
                        (2026, 5, 31, 9, 42, 44),
                        (2026, 5, 31, 9, 47, 43),
                        768906876,
                    ),
                ],
            }
        }

        mock_client = AsyncMock()
        mock_client.post.side_effect = [
            _login_response(),
            _success_response("Search", bitmap_initial),
            _success_response("Search", may_30),
            _success_response("Search", may_31),
        ]

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )

        files = await camera.get_file_list(
            datetime(2026, 5, 30, 0, 0, 0),
            datetime(2026, 5, 31, 23, 59, 59),
        )

        assert len(files) == 2
        paths = [f["path"] for f in files]
        assert any("2026-05-30" in p for p in paths)
        assert any("2026-05-31" in p for p in paths)

    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_get_file_size_success(self, mock_log):
        mock_client = AsyncMock()

        # Login response
        mock_client.post.return_value = _login_response()

        # HEAD response for file size
        head_resp = MagicMock()
        head_resp.status_code = 200
        head_resp.headers = {"content-length": "1048576"}
        mock_client.head.return_value = head_resp

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )

        size = await camera.get_file_size("Rec/test.mp4")
        assert size == 1048576


# ── Recording control ─────────────────────────────────────────────────


class TestReolinkCameraRecording:
    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_stop_recording_disables_enable(self, mock_log):
        """stop_recording sends SetRecV20 with enable=0."""
        mock_client = AsyncMock()
        mock_client.post.side_effect = [
            _login_response(),
            _success_response("SetRecV20", {}),
        ]

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )

        result = await camera.stop_recording()
        assert result is True
        # Verify the payload sent has enable=0
        call_args = mock_client.post.call_args_list[-1]
        payload = call_args[1]["json"][0]["param"]
        assert payload["Rec"]["enable"] == 0

    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_start_recording_enables(self, mock_log):
        """start_recording sends SetRecV20 with enable=1."""
        mock_client = AsyncMock()
        mock_client.post.side_effect = [
            _login_response(),
            _success_response("SetRecV20", {}),
        ]

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )

        result = await camera.start_recording()
        assert result is True
        call_args = mock_client.post.call_args_list[-1]
        payload = call_args[1]["json"][0]["param"]
        assert payload["Rec"]["enable"] == 1

    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_get_recording_status_timing_active(self, mock_log):
        """Returns True when TIMING schedule has active slots."""
        mock_client = AsyncMock()
        mock_client.post.side_effect = [
            _login_response(),
            _success_response(
                "GetRecV20",
                {
                    "Rec": {
                        "channel": 0,
                        "enable": 1,
                        "schedule": {"table": {"TIMING": "1" * 168}},
                    }
                },
            ),
        ]

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )

        assert await camera.get_recording_status() is True

    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_get_recording_status_disabled(self, mock_log):
        """Returns False when enable=0."""
        mock_client = AsyncMock()
        mock_client.post.side_effect = [
            _login_response(),
            _success_response(
                "GetRecV20",
                {
                    "Rec": {
                        "channel": 0,
                        "enable": 0,
                    }
                },
            ),
        ]

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )

        assert await camera.get_recording_status() is False


# ── File deletion ────────────────────────────────────────────────────


class TestReolinkCameraDeleteFiles:
    def test_supports_file_deletion_is_false(self, tmp_path):
        """Reolink cameras do not support programmatic file deletion."""
        camera = ReolinkCamera(config=_make_config(), storage_path=str(tmp_path))
        assert camera.supports_file_deletion is False

    @pytest.mark.asyncio
    async def test_delete_files_returns_zero(self):
        """delete_files always returns 0 (unsupported by Reolink API)."""
        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=AsyncMock()
        )
        result = await camera.delete_files(["Rec/file1.mp4", "Rec/file2.mp4"])
        assert result == 0

    @pytest.mark.asyncio
    async def test_delete_files_empty_list(self):
        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=AsyncMock()
        )
        result = await camera.delete_files([])
        assert result == 0


# ── Device info ───────────────────────────────────────────────────────


class TestReolinkCameraDeviceInfo:
    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_get_device_info_success(self, mock_log):
        mock_client = AsyncMock()
        mock_client.post.side_effect = [
            _login_response(),
            _success_response(
                "GetDevInfo",
                {
                    "DevInfo": {
                        "name": "Front Camera",
                        "type": "IPC",
                        "firmVer": "v3.1.0",
                        "serial": "SN12345",
                        "mac": "AA:BB:CC:DD:EE:FF",
                        "model": "RLC-810A",
                    }
                },
            ),
        ]

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )

        info = await camera.get_device_info()
        assert info["device_name"] == "Front Camera"
        assert info["device_type"] == "IPC"
        assert info["firmware_version"] == "v3.1.0"
        assert info["serial_number"] == "SN12345"
        assert info["mac_address"] == "AA:BB:CC:DD:EE:FF"
        assert info["model"] == "RLC-810A"
        assert info["manufacturer"] == "Reolink"
        assert info["ip_address"] == "192.168.1.200"

    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_mac_comes_from_local_link_when_dev_info_has_none(self, mock_log):
        """A Duo 3 PoE's GetDevInfo carries no ``mac`` (read on the camera,
        2026-11-28); its MAC is in GetLocalLink. Device registration sends the
        MAC as evidence of possession, so it must not come back empty."""
        mock_client = AsyncMock()
        mock_client.post.side_effect = [
            _login_response(),
            _success_response(
                "GetDevInfo",
                {"DevInfo": {"serial": "SN12345", "model": "Reolink Duo 3 PoE"}},
            ),
            _success_response(
                "GetLocalLink",
                {"LocalLink": {"type": "DHCP", "mac": "ec:71:db:00:11:22"}},
            ),
        ]

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )

        info = await camera.get_device_info()
        assert info["serial_number"] == "SN12345"
        assert info["mac_address"] == "ec:71:db:00:11:22"
        assert "cmd=GetLocalLink&" in str(mock_client.post.call_args_list[2])

    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    @pytest.mark.parametrize(
        "local_link",
        [
            "error",
            "timeout",
            "value_null",
            "dict_body",
            "list_of_str",
            "mac_not_a_string",
        ],
    )
    async def test_an_unreadable_local_link_leaves_the_mac_empty(
        self, mock_log, local_link
    ):
        """The serial still identifies the camera when the MAC can't be read,
        whatever GetLocalLink does."""

        def body(payload):
            r = MagicMock()
            r.status_code = 200
            r.json.return_value = payload
            r.text = str(payload)
            return r

        third = {
            "error": _error_response("GetLocalLink"),
            "timeout": httpx.ReadTimeout("slow camera"),
            "value_null": body([{"cmd": "GetLocalLink", "code": 0, "value": None}]),
            "dict_body": body({"cmd": "GetLocalLink", "code": 0}),
            "list_of_str": body(["oops"]),
            "mac_not_a_string": body(
                [{"cmd": "GetLocalLink", "code": 0, "value": {"LocalLink": {"mac": 7}}}]
            ),
        }[local_link]
        mock_client = AsyncMock()
        mock_client.post.side_effect = [
            _login_response(),
            _success_response("GetDevInfo", {"DevInfo": {"serial": "SN12345"}}),
            third,
        ]

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )

        info = await camera.get_device_info()
        assert info["serial_number"] == "SN12345"
        assert info["mac_address"] == ""

    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_get_device_info_failure(self, mock_log):
        mock_client = AsyncMock()
        mock_client.post.side_effect = [
            _login_response(),
            _error_response("GetDevInfo"),
        ]

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )

        info = await camera.get_device_info()
        assert info["device_name"] == ""
        assert info["ip_address"] == "192.168.1.200"
        assert info["manufacturer"] == "Reolink"


# ── Connection state ──────────────────────────────────────────────────


class TestReolinkConnectionState:
    def test_get_connected_timeframes_empty(self, tmp_path):
        camera = ReolinkCamera(config=_make_config(), storage_path=str(tmp_path))
        assert camera.get_connected_timeframes() == []

    def test_get_connected_timeframes_with_events(self, tmp_path):
        camera = ReolinkCamera(config=_make_config(), storage_path=str(tmp_path))
        camera._connection_events = [
            {
                "event_datetime": "2024-01-01T12:00:00-05:00",
                "event_type": "connected",
                "message": "Connected",
            },
            {
                "event_datetime": "2024-01-01T14:00:00-05:00",
                "event_type": "disconnected",
                "message": "Disconnected",
            },
        ]
        timeframes = camera.get_connected_timeframes()
        assert len(timeframes) == 1
        assert timeframes[0][0].hour == 12
        assert timeframes[0][1].hour == 14


# ── Contact as the poller observes it (Camera base) ───────────────────


class TestCameraContact:
    def test_not_polled_since_start_up_claims_nothing(self, tmp_path):
        """Even with a connection history (restored as is_connected), nothing
        is claimed about reaching the camera until a poll has checked it."""
        camera = ReolinkCamera(config=_make_config(), storage_path=str(tmp_path))
        camera._is_connected = True
        assert camera.reachable is None

    def test_polls_record_reachability(self, tmp_path):
        camera = ReolinkCamera(config=_make_config(), storage_path=str(tmp_path))
        camera.record_poll(True)
        assert camera.reachable is True
        camera.record_poll(False)
        assert camera.reachable is False
        camera.forget_poll()
        assert camera.reachable is None


# ── Datetime conversion helpers ───────────────────────────────────────


class TestReolinkHelpers:
    def test_datetime_to_reolink(self):
        dt = datetime(2024, 3, 15, 14, 30, 45)
        result = ReolinkCamera._datetime_to_reolink(dt)
        assert result == {
            "year": 2024,
            "mon": 3,
            "day": 15,
            "hour": 14,
            "min": 30,
            "sec": 45,
        }

    def test_reolink_to_datetime_str(self):
        t = {"year": 2024, "mon": 1, "day": 5, "hour": 8, "min": 3, "sec": 7}
        result = ReolinkCamera._reolink_to_datetime_str(t)
        assert result == "2024-01-05 08:03:07"


# ── File size from search metadata ───────────────────────────────────


class TestReolinkFileSizeCache:
    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_get_file_size_from_cache(self, mock_log):
        """get_file_size returns cached size from search results."""
        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=AsyncMock()
        )
        camera._file_sizes = {"Rec/test.mp4": 450_000_000}
        size = await camera.get_file_size("Rec/test.mp4")
        assert size == 450_000_000

    @pytest.mark.asyncio
    @patch(
        "video_grouper.cameras.reolink.ReolinkCamera._log_http_call",
        new_callable=AsyncMock,
    )
    async def test_file_sizes_populated_by_search(self, mock_log):
        """get_file_list populates the file size cache."""
        mock_client = AsyncMock()
        search_value = {
            "SearchResult": {
                "Status": 0,
                "File": [
                    {
                        "name": "Rec/20240101/clip.mp4",
                        "StartTime": {
                            "year": 2024,
                            "mon": 1,
                            "day": 1,
                            "hour": 12,
                            "min": 0,
                            "sec": 0,
                        },
                        "EndTime": {
                            "year": 2024,
                            "mon": 1,
                            "day": 1,
                            "hour": 12,
                            "min": 30,
                            "sec": 0,
                        },
                        "size": 320_256_446,
                    },
                ],
            }
        }
        mock_client.post.side_effect = [
            _login_response(),
            _success_response("Search", search_value),
        ]

        camera = ReolinkCamera(
            config=_make_config(), storage_path="test_path", client=mock_client
        )
        await camera.get_file_list(datetime(2024, 1, 1), datetime(2024, 1, 2))

        assert camera._file_sizes["Rec/20240101/clip.mp4"] == 320_256_446


# ── Download via Baichuan ────────────────────────────────────────────


class TestReolinkCameraDownload:
    @pytest.mark.asyncio
    @patch("video_grouper.cameras.reolink.download_and_mux", new_callable=AsyncMock)
    async def test_download_file_success(self, mock_download, tmp_path):
        mock_download.return_value = True

        camera = ReolinkCamera(
            config=_make_config(), storage_path=str(tmp_path), client=AsyncMock()
        )
        local_path = str(tmp_path / "video" / "file.mp4")

        result = await camera.download_file("Rec/test.mp4", local_path)

        assert result is True
        mock_download.assert_awaited_once()
        call_kwargs = mock_download.call_args[1]
        assert call_kwargs["host"] == "192.168.1.200"
        assert call_kwargs["port"] == 9000
        assert call_kwargs["username"] == "admin"
        assert call_kwargs["password"] == "admin"
        assert call_kwargs["file_path"] == "Rec/test.mp4"
        assert call_kwargs["output_mp4"] == local_path
        assert call_kwargs["channel"] == 0

    @pytest.mark.asyncio
    @patch("video_grouper.cameras.reolink.download_and_mux", new_callable=AsyncMock)
    async def test_download_file_failure(self, mock_download, tmp_path):
        mock_download.return_value = False

        camera = ReolinkCamera(
            config=_make_config(), storage_path=str(tmp_path), client=AsyncMock()
        )
        local_path = str(tmp_path / "video" / "file.mp4")

        result = await camera.download_file("Rec/test.mp4", local_path)
        assert result is False

    @pytest.mark.asyncio
    @patch("video_grouper.cameras.reolink.download_and_mux", new_callable=AsyncMock)
    async def test_download_file_exception(self, mock_download, tmp_path):
        mock_download.side_effect = Exception("network error")

        camera = ReolinkCamera(
            config=_make_config(), storage_path=str(tmp_path), client=AsyncMock()
        )
        local_path = str(tmp_path / "video" / "file.mp4")

        result = await camera.download_file("Rec/test.mp4", local_path)
        assert result is False

    @pytest.mark.asyncio
    @patch("video_grouper.cameras.reolink.download_and_mux", new_callable=AsyncMock)
    async def test_download_uses_baichuan_port(self, mock_download, tmp_path):
        """Verify the configured baichuan_port is used."""
        mock_download.return_value = True
        config = CameraConfig(
            name="default",
            type="reolink",
            device_ip="10.0.0.1",
            username="user",
            password="pass",
            channel=1,
            baichuan_port=9001,
        )

        camera = ReolinkCamera(
            config=config, storage_path=str(tmp_path), client=AsyncMock()
        )
        await camera.download_file("Rec/test.mp4", str(tmp_path / "out.mp4"))

        call_kwargs = mock_download.call_args[1]
        assert call_kwargs["port"] == 9001
        assert call_kwargs["channel"] == 1


class TestReolinkDownloadFailureReason:
    """ReolinkCamera.download_file reports the collected notes as
    last_download_error, and clears it on the next success."""

    @pytest.mark.asyncio
    async def test_reason_set_on_failure_and_cleared_on_success(self, tmp_path):
        from video_grouper.cameras.reolink_download import _note_failure

        outcomes = [False, True]

        async def fake_download(**kwargs):
            ok = outcomes.pop(0)
            if not ok:
                _note_failure("HTTP 500 from the camera")
            return ok

        camera = ReolinkCamera(
            config=_make_config(), storage_path=str(tmp_path), client=AsyncMock()
        )
        local = str(tmp_path / "video" / "file.mp4")
        with patch(
            "video_grouper.cameras.reolink.download_and_mux", side_effect=fake_download
        ):
            assert await camera.download_file("Rec/test.mp4", local) is False
            assert camera.last_download_error == "HTTP 500 from the camera"

            assert await camera.download_file("Rec/test.mp4", local) is True
            assert camera.last_download_error is None

    @pytest.mark.asyncio
    async def test_failure_without_a_note_leaves_no_reason(self, tmp_path):
        camera = ReolinkCamera(
            config=_make_config(), storage_path=str(tmp_path), client=AsyncMock()
        )
        with patch(
            "video_grouper.cameras.reolink.download_and_mux",
            AsyncMock(return_value=False),
        ):
            assert await camera.download_file("Rec/x.mp4", str(tmp_path / "x")) is False
        assert camera.last_download_error is None

    @pytest.mark.asyncio
    async def test_exception_is_described(self, tmp_path):
        camera = ReolinkCamera(
            config=_make_config(), storage_path=str(tmp_path), client=AsyncMock()
        )
        with patch(
            "video_grouper.cameras.reolink.download_and_mux",
            AsyncMock(side_effect=ConnectionResetError()),
        ):
            assert await camera.download_file("Rec/x.mp4", str(tmp_path / "x")) is False
        assert camera.last_download_error == "ConnectionResetError"


# ── Sessions, debug-log redaction, firmware detection ────────────────


def _camera_with(client, tmp_path):
    return ReolinkCamera(_make_config(), str(tmp_path), client=client)


def _get(status, text=""):
    resp = MagicMock()
    resp.status_code = status
    resp.text = text
    return resp


# What build_soccercam.sh writes to /etc/soccercam_build (served as build.txt).
_CUSTOM_MANIFEST = """variant=soccercam
pak=IPC_566SD664M16MP.4928_roiqp_fieldhook_lan.pak
base=v3.0.0.4867_2505072124
kbps=20480
netstate=v3
rootshell=lan(0.0.0.0:2323)
roiqp=S37+kflow_videoenc_setroi_fix+multiwin
commit=a7f0d3f
"""


def _get_enc_with_rates(rates):
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = [
        {
            "cmd": "GetEnc",
            "code": 0,
            "value": {"Enc": {"mainStream": {"bitRate": rates[-1]}}},
            "range": {"Enc": [{"mainStream": {"bitRate": rates}}]},
        }
    ]
    return resp


class TestReolinkSessions:
    @pytest.mark.asyncio
    async def test_close_logs_out_a_held_session(self, tmp_path):
        client = AsyncMock()
        client.post.return_value = _success_response("Logout", {"rspCode": 200})
        cam = _camera_with(client, tmp_path)
        cam._token, cam._token_expiry = "abc123", 9e18
        await cam.close()
        url = client.post.call_args.args[0]
        assert "cmd=Logout&token=abc123" in url
        assert cam._token is None

    @pytest.mark.asyncio
    async def test_close_without_a_session_sends_nothing(self, tmp_path):
        client = AsyncMock()
        await _camera_with(client, tmp_path).close()
        client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_token_the_camera_rejects_is_replaced_once(self, tmp_path):
        rejected = MagicMock()
        rejected.status_code = 200
        rejected.json.return_value = [
            {
                "cmd": "GetEnc",
                "code": 1,
                "error": {"detail": "please login first", "rspCode": -6},
            }
        ]
        client = AsyncMock()
        client.post.side_effect = [
            rejected,
            _login_response(),
            _success_response("GetEnc", {"Enc": {}}),
        ]
        cam = _camera_with(client, tmp_path)
        cam._token, cam._token_expiry = "stale", 9e18
        data = await cam._api_call(client, "GetEnc", {"channel": 0})
        assert data[0]["code"] == 0
        assert "cmd=Login" in client.post.call_args_list[1].args[0]

    @pytest.mark.asyncio
    async def test_a_second_rejection_is_returned_not_retried_forever(self, tmp_path):
        rejected = MagicMock()
        rejected.status_code = 200
        rejected.json.return_value = [
            {"cmd": "GetEnc", "code": 1, "error": {"rspCode": -6}}
        ]
        client = AsyncMock()
        client.post.side_effect = [rejected, _login_response(), rejected]
        cam = _camera_with(client, tmp_path)
        cam._token, cam._token_expiry = "stale", 9e18
        data = await cam._api_call(client, "GetEnc", {"channel": 0})
        assert data[0]["error"]["rspCode"] == -6
        assert client.post.await_count == 3


class TestDebugLogRedaction:
    def test_passwords_are_redacted(self):
        from video_grouper.cameras.reolink import redact_passwords

        body = '[{"cmd": "Login", "param": {"User": {"userName": "admin", "password": "s3cr\\"et"}}}]'
        out = redact_passwords(body)
        assert "s3cr" not in out
        assert '"password": "***"' in out
        assert '"userName": "admin"' in out

    @pytest.mark.asyncio
    async def test_the_login_request_log_holds_no_password(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LOG_LEVEL", "debug")
        # conftest's autouse mock_file_system stubs os.makedirs
        (tmp_path / "camera_http_logs").mkdir()
        cam = ReolinkCamera(_make_config(), str(tmp_path))
        cam.password = "topsecret"
        request = httpx.Request(
            "POST",
            "http://192.168.1.200/cgi-bin/api.cgi?cmd=Login&token=null",
            json=[
                {
                    "cmd": "Login",
                    "param": {"User": {"userName": "admin", "password": "topsecret"}},
                }
            ],
        )
        response = httpx.Response(200, json=[{"code": 0}], request=request)
        await cam._log_http_call("login", request, response)
        logged = "".join(
            p.read_text() for p in (tmp_path / "camera_http_logs").iterdir()
        )
        assert "topsecret" not in logged
        assert '"password": "***"' in logged or '"password":"***"' in logged


class TestReolinkFirmwareDetection:
    def test_manifest_lines_are_parsed(self):
        from video_grouper.cameras.reolink import parse_build_manifest

        m = parse_build_manifest(_CUSTOM_MANIFEST)
        assert m["variant"] == "soccercam"
        assert m["netstate"] == "v3"
        assert m["rootshell"] == "lan(0.0.0.0:2323)"
        # older builds wrote "key: value"
        assert (
            parse_build_manifest("build: fps_demo\ncapture_fps: 20")["build"]
            == "fps_demo"
        )

    @pytest.mark.parametrize(
        ("rates", "kind"),
        [
            ([3072, 10240, 20480], "custom"),
            ([1024, 8192, 12288], "stock"),
            ([1024, 16384], "unknown"),
            ([], "unknown"),
        ],
    )
    def test_kind_from_the_bitrate_list(self, rates, kind):
        from video_grouper.cameras.reolink import firmware_from_bitrates

        assert firmware_from_bitrates(rates) == kind

    @pytest.mark.asyncio
    async def test_a_manifest_means_custom_firmware_with_no_login(self, tmp_path):
        client = AsyncMock()
        client.get.return_value = _get(200, _CUSTOM_MANIFEST)
        fw = await _camera_with(client, tmp_path).detect_firmware()
        assert fw.kind == "custom" and fw.source == "manifest"
        assert fw.manages_recording is True  # netstate= present
        assert "soccercam/build.txt" in client.get.call_args.args[0]
        client.post.assert_not_called()  # no login needed

    @pytest.mark.asyncio
    async def test_a_custom_manifest_without_netstate_does_not_manage_recording(
        self, tmp_path
    ):
        client = AsyncMock()
        client.get.return_value = _get(200, "variant=comprehensive\npak=x.pak\n")
        fw = await _camera_with(client, tmp_path).detect_firmware()
        assert fw.kind == "custom" and fw.manages_recording is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("rates", "kind"),
        [([3072, 10240, 20480], "custom"), ([1024, 8192, 12288], "stock")],
    )
    async def test_without_a_manifest_the_bitrate_list_decides(
        self, tmp_path, rates, kind
    ):
        client = AsyncMock()
        client.get.return_value = _get(404)
        client.post.side_effect = [_login_response(), _get_enc_with_rates(rates)]
        fw = await _camera_with(client, tmp_path).detect_firmware()
        assert (fw.kind, fw.source) == (kind, "bitrate list")
        assert fw.manages_recording is False

    @pytest.mark.asyncio
    async def test_a_camera_that_cannot_be_asked_is_unknown(self, tmp_path):
        client = AsyncMock()
        client.get.side_effect = httpx.ConnectError("no route")
        client.post.side_effect = httpx.ConnectError("no route")
        fw = await _camera_with(client, tmp_path).detect_firmware()
        assert fw.kind == "unknown"
        assert "not reachable" in fw.source
