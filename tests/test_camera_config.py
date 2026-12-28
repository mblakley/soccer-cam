"""Tests for camera configuration push methods (get/apply settings, password change)."""

import httpx
import pytest

from video_grouper.utils.config import CameraConfig

# ── Helpers ────────────────────────────────────────────────────────


def _dahua_camera(tmp_path, responses=None):
    """Create a DahuaCamera with a mock httpx client."""
    from video_grouper.cameras.dahua import DahuaCamera

    config = CameraConfig(
        name="test-dahua",
        type="dahua",
        device_ip="192.168.1.100",
        username="admin",
        password="admin",
    )
    client = MockHttpxClient(responses or {})
    return DahuaCamera(config, str(tmp_path), client=client)


def _reolink_camera(tmp_path, responses=None):
    """Create a ReolinkCamera with a mock httpx client."""
    from video_grouper.cameras.reolink import ReolinkCamera

    config = CameraConfig(
        name="test-reolink",
        type="reolink",
        device_ip="192.168.1.101",
        username="admin",
        password="admin",
    )
    client = MockHttpxClient(responses or {})
    cam = ReolinkCamera(config, str(tmp_path), client=client)
    # Pre-set a valid token to skip login
    cam._token = "mock_token"
    cam._token_expiry = 99999999999
    return cam


class MockResponse:
    """Minimal mock for httpx.Response."""

    def __init__(self, status_code=200, text="", json_data=None):
        self.status_code = status_code
        self._text = text
        self._json_data = json_data
        self.request = type("Req", (), {"method": "GET", "url": "", "headers": {}})()

    @property
    def text(self):
        return self._text

    def json(self):
        return self._json_data


class MockHttpxClient:
    """Mock httpx.AsyncClient that returns canned responses based on URL patterns."""

    def __init__(self, responses: dict):
        self._responses = responses
        self._calls: list[tuple[str, str]] = []  # (method, url)
        self.posted: list = []  # every POST json body, in order

    async def get(self, url, **kwargs):
        self._calls.append(("GET", url))
        for pattern, response in self._responses.items():
            if pattern in url:
                return response
        return MockResponse(status_code=404, text="Not found")

    async def post(self, url, **kwargs):
        self._calls.append(("POST", url))
        json_body = kwargs.get("json", [])
        self.posted.append(json_body)
        cmd = ""
        if json_body and isinstance(json_body, list):
            cmd = json_body[0].get("cmd", "")
        for pattern, response in self._responses.items():
            if pattern in url or pattern == cmd:
                return response
        return MockResponse(status_code=404, text="Not found")

    async def aclose(self):
        pass

    async def stream(self, *args, **kwargs):
        raise NotImplementedError


# ── Dahua Tests ────────────────────────────────────────────────────


class TestDahuaGetSettings:
    @pytest.mark.asyncio
    async def test_reads_all_settings(self, tmp_path):
        cam = _dahua_camera(
            tmp_path,
            {
                "name=RecordMode": MockResponse(text="table.RecordMode[0].Mode=1\n"),
                "name=NTP": MockResponse(
                    text=(
                        "table.NTP.Enable=true\n"
                        "table.NTP.Address=pool.ntp.org\n"
                        "table.NTP.TimeZoneDesc=Easterntime\n"
                    )
                ),
                "name=Encode": MockResponse(
                    text=(
                        "table.Encode[0].MainFormat[0].Video.Compression=H.264\n"
                        "table.Encode[0].MainFormat[0].Video.BitRate=8192\n"
                        "table.Encode[0].MainFormat[0].Video.FPS=25\n"
                        "table.Encode[0].MainFormat[0].Video.resolution=4096x1800\n"
                    )
                ),
                "name=Locales": MockResponse(text="table.Locales.DSTEnable=true\n"),
                "name=Network": MockResponse(
                    text=(
                        "table.Network.eth0.DhcpEnable=false\n"
                        "table.Network.eth0.IPAddress=192.168.1.100\n"
                    )
                ),
            },
        )
        results = await cam.get_current_settings()
        assert len(results) == 5

        rec = next(r for r in results if r["setting"] == "recording")
        assert rec["success"] is True
        assert "Always on" in rec["current_value"]

        ntp = next(r for r in results if r["setting"] == "ntp")
        assert ntp["success"] is True
        assert "Enabled" in ntp["current_value"]
        assert "pool.ntp.org" in ntp["current_value"]

        enc = next(r for r in results if r["setting"] == "encoding")
        assert enc["success"] is True
        assert "H.264" in enc["current_value"]

        dst = next(r for r in results if r["setting"] == "dst")
        assert dst["success"] is True
        assert "Enabled" in dst["current_value"]

        net = next(r for r in results if r["setting"] == "network")
        assert net["success"] is True
        assert "Static" in net["current_value"]

    @pytest.mark.asyncio
    async def test_handles_failure(self, tmp_path):
        cam = _dahua_camera(tmp_path, {})  # No responses -> 404
        results = await cam.get_current_settings()
        assert len(results) == 5
        assert all(not r["success"] for r in results)


class TestDahuaSound:
    @pytest.mark.asyncio
    async def test_only_the_sound_is_changed_and_it_is_read_back(self, tmp_path):
        key = "Encode[0].MainFormat[0].AudioEnable"
        state = {"audio": "false", "takes": True}
        written = []

        class Fake(MockHttpxClient):
            async def get(self, url, **kwargs):
                if "setConfig&" in url:
                    written.append(url.split("setConfig&")[1])
                    if state["takes"]:
                        state["audio"] = url.rsplit("=", 1)[1]
                    return MockResponse(text="OK")
                return MockResponse(text=f"table.{key}={state['audio']}\n")

        cam = _dahua_camera(tmp_path)
        cam._client = Fake({})
        assert await cam.match_sound() == "done"
        assert await cam.match_sound() == "done"
        assert written == [f"{key}=true"]
        state.update(audio="false", takes=False)
        assert await cam.match_sound() == "failed"
        cam.config.record_sound = False  # and it is off already
        assert await cam.match_sound() == "done"


class TestDahuaReadSettings:
    @pytest.mark.asyncio
    async def test_keeps_the_recorded_stream_and_what_else_there_is(self, tmp_path):
        main = "Encode[0].MainFormat[0]"
        cam = _dahua_camera(
            tmp_path,
            {
                "name=Encode": MockResponse(
                    text=(
                        f"table.{main}.Video.FPS=25\n"
                        f"table.{main}.AudioEnable=true\n"
                        "table.Encode[0].ExtraFormat[0].Video.FPS=10\n"
                    )
                ),
                "name=VideoColor": MockResponse(
                    text="table.VideoColor[0][0].Brightness=50\n"
                ),
            },
        )
        assert await cam.read_settings() == {
            "Encode": {f"{main}.Video.FPS": "25", f"{main}.AudioEnable": "true"},
            "VideoColor": {"VideoColor[0][0].Brightness": "50"},
        }

    @pytest.mark.asyncio
    async def test_no_answer_is_an_error(self, tmp_path):
        with pytest.raises(ConnectionError):
            await _dahua_camera(tmp_path).read_settings()


class TestDahuaApplySettings:
    @pytest.mark.asyncio
    async def test_applies_all_settings(self, tmp_path):
        cam = _dahua_camera(
            tmp_path,
            {
                "setConfig": MockResponse(text="OK\n"),
                "name=Encode": MockResponse(
                    text=(
                        "table.Encode[0].MainFormat[0].Video.FPS=15\n"
                        "table.Encode[0].MainFormat[0].Video.BitRate=4096\n"
                    )
                ),
                "name=Network": MockResponse(
                    text="table.Network.eth0.DhcpEnable=true\n"
                ),
            },
        )
        results = await cam.apply_optimal_settings(timezone="America/New_York")
        assert len(results) == 5

        rec = next(r for r in results if r["setting"] == "recording")
        assert rec["success"] is True
        assert "Always on" in rec["applied_value"]

        ntp = next(r for r in results if r["setting"] == "ntp")
        assert ntp["success"] is True
        assert "pool.ntp.org" in ntp["applied_value"]

        enc = next(r for r in results if r["setting"] == "encoding")
        assert enc["success"] is True
        assert "FPS" in enc["applied_value"]
        assert "bitrate" in enc["applied_value"]

    @pytest.mark.asyncio
    async def test_encoding_no_changes_needed(self, tmp_path):
        cam = _dahua_camera(
            tmp_path,
            {
                "setConfig": MockResponse(text="OK\n"),
                "name=Encode": MockResponse(
                    text=(
                        "table.Encode[0].MainFormat[0].Video.FPS=25\n"
                        "table.Encode[0].MainFormat[0].Video.BitRate=8192\n"
                        "table.Encode[0].MainFormat[0].Video.GOP=50\n"
                        "table.Encode[0].MainFormat[0].Video.BitRateControl=CBR\n"
                        "table.Encode[0].MainFormat[0].Video.Profile=High\n"
                        "table.Encode[0].MainFormat[0].Video.Compression=H.264\n"
                    )
                ),
            },
        )
        results = await cam.apply_optimal_settings()
        enc = next(r for r in results if r["setting"] == "encoding")
        assert enc["success"] is True
        assert "No changes needed" in enc["applied_value"]


class TestDahuaPasswordChange:
    @pytest.mark.asyncio
    async def test_success(self, tmp_path):
        cam = _dahua_camera(
            tmp_path,
            {"modifyPassword": MockResponse(text="OK\n")},
        )
        assert await cam.change_camera_password("admin", "newpass123") is True
        assert cam.password == "newpass123"

    @pytest.mark.asyncio
    async def test_failure(self, tmp_path):
        cam = _dahua_camera(
            tmp_path,
            {"modifyPassword": MockResponse(text="Error: bad password\n")},
        )
        assert await cam.change_camera_password("wrong", "newpass") is False
        assert cam.password == "admin"  # unchanged


# ── Reolink Tests ──────────────────────────────────────────────────


def _reolink_ok(cmd, value=None):
    """Build a standard Reolink success response."""
    return MockResponse(json_data=[{"cmd": cmd, "code": 0, "value": value or {}}])


def _reolink_error(cmd):
    """Build a standard Reolink error response."""
    return MockResponse(json_data=[{"cmd": cmd, "code": 1}])


# Main-stream bitrate lists as GetEnc (action=1) gives them in ``range``.
# Stock firmware: the list ends at 12288. Custom firmware: the Duo 3's own
# reply on 2026-11-29, where the list ends at 20480 and has no 12288.
CUSTOM_FIRMWARE_RATES = [3072, 4096, 5120, 6144, 7168, 8192, 9216, 10240, 20480]
STOCK_FIRMWARE_RATES = [1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192, 10240, 12288]


def _get_enc(main_stream, rates=None):
    """A GetEnc action=1 reply: the current Enc plus, when ``rates`` is given,
    the range block that lists the allowed main-stream bitrates."""
    entry = {"cmd": "GetEnc", "code": 0, "value": {"Enc": {"mainStream": main_stream}}}
    if rates is not None:
        entry["range"] = {
            "Enc": [{"mainStream": {"bitRate": rates, "gop": {"min": 1, "max": 2}}}]
        }
    return MockResponse(json_data=[entry])


class TestReolinkGetSettings:
    @pytest.mark.asyncio
    async def test_reads_all_settings(self, tmp_path):
        cam = _reolink_camera(
            tmp_path,
            {
                "GetRecV20": _reolink_ok(
                    "GetRecV20",
                    {
                        "Rec": {
                            "enable": 1,
                            "schedule": {"table": {"TIMING": "1" * 168}},
                        }
                    },
                ),
                "GetNtp": _reolink_ok(
                    "GetNtp",
                    {"Ntp": {"enable": 1, "server": "pool.ntp.org"}},
                ),
                "GetEnc": _reolink_ok(
                    "GetEnc",
                    {
                        "Enc": {
                            "mainStream": {
                                "vType": "h265",
                                "bitRate": 6144,
                                "frameRate": 20,
                                "size": "7680*2160",
                            }
                        }
                    },
                ),
                "GetTime": _reolink_ok(
                    "GetTime",
                    {"Dst": {"enable": 1}, "Time": {"timeZone": 18000}},
                ),
                "GetLocalLink": _reolink_ok(
                    "GetLocalLink",
                    {
                        "LocalLink": {
                            "type": "Static",
                            "static": {"ip": "192.168.1.101"},
                        }
                    },
                ),
                "GetIsp": _reolink_ok(
                    "GetIsp",
                    {"Isp": {"backLight": "DynamicRangeControl", "nr3d": 1}},
                ),
                "GetImage": _reolink_ok(
                    "GetImage",
                    {"Image": {"saturation": 60, "contrast": 62, "bright": 60}},
                ),
            },
        )
        results = await cam.get_current_settings()
        assert len(results) == 6

        rec = next(r for r in results if r["setting"] == "recording")
        assert rec["success"] is True
        assert "Always on" in rec["current_value"]

        ntp = next(r for r in results if r["setting"] == "ntp")
        assert ntp["success"] is True
        assert "Enabled" in ntp["current_value"]

        enc = next(r for r in results if r["setting"] == "encoding")
        assert enc["success"] is True
        assert "h265" in enc["current_value"]

        dst = next(r for r in results if r["setting"] == "dst")
        assert dst["success"] is True
        assert "Enabled" in dst["current_value"]

        net = next(r for r in results if r["setting"] == "network")
        assert net["success"] is True
        assert "Static" in net["current_value"]

        img = next(r for r in results if r["setting"] == "image")
        assert img["success"] is True
        assert "WDR on" in img["current_value"]

    @pytest.mark.asyncio
    async def test_partial_schedule(self, tmp_path):
        cam = _reolink_camera(
            tmp_path,
            {
                "GetRecV20": _reolink_ok(
                    "GetRecV20",
                    {
                        "Rec": {
                            "enable": 1,
                            "schedule": {"table": {"TIMING": "1" * 100 + "0" * 68}},
                        }
                    },
                ),
                "GetNtp": _reolink_ok("GetNtp", {"Ntp": {"enable": 0}}),
                "GetEnc": _reolink_ok(
                    "GetEnc",
                    {
                        "Enc": {
                            "mainStream": {
                                "vType": "h264",
                                "bitRate": 4096,
                                "frameRate": 15,
                                "size": "3840*2160",
                            }
                        }
                    },
                ),
            },
        )
        results = await cam.get_current_settings()
        rec = next(r for r in results if r["setting"] == "recording")
        assert "partial" in rec["current_value"].lower()


class TestReolinkApplySettings:
    @pytest.mark.asyncio
    async def test_applies_all_settings(self, tmp_path):
        cam = _reolink_camera(
            tmp_path,
            {
                "SetRecV20": _reolink_ok("SetRecV20"),
                "SetNtp": _reolink_ok("SetNtp"),
                "SetTime": _reolink_ok("SetTime"),
                "GetEnc": _get_enc(
                    {"vType": "h265", "bitRate": 4096, "frameRate": 15},
                    STOCK_FIRMWARE_RATES,
                ),
                "SetEnc": _reolink_ok("SetEnc"),
                "GetTime": _reolink_ok(
                    "GetTime",
                    {"Dst": {"enable": 0}, "Time": {"timeZone": 18000}},
                ),
                "GetLocalLink": _reolink_ok(
                    "GetLocalLink",
                    {
                        "LocalLink": {
                            "type": "DHCP",
                            "mac": "AA:BB:CC:DD:EE:FF",
                            "static": {
                                "ip": "",
                                "mask": "255.255.255.0",
                                "gateway": "192.168.1.1",
                            },
                            "dns": {"auto": 1, "dns1": "", "dns2": ""},
                        }
                    },
                ),
                "SetLocalLink": _reolink_ok("SetLocalLink"),
                "GetIsp": _reolink_ok(
                    "GetIsp", {"Isp": {"backLight": "Off", "nr3d": 0}}
                ),
                "SetIsp": _reolink_ok("SetIsp"),
                "GetImage": _reolink_ok(
                    "GetImage",
                    {"Image": {"saturation": 50, "contrast": 50, "bright": 50}},
                ),
                "SetImage": _reolink_ok("SetImage"),
            },
        )
        results = await cam.apply_optimal_settings()
        assert len(results) == 6
        assert all(r["success"] for r in results)

        enc = next(r for r in results if r["setting"] == "encoding")
        assert "FPS" in enc["applied_value"]
        assert "bitrate 4096->12288kbps" in enc["applied_value"]

        dst = next(r for r in results if r["setting"] == "dst")
        assert dst["success"] is True
        assert "Daylight saving" in dst["applied_value"]

        net = next(r for r in results if r["setting"] == "network")
        assert net["success"] is True
        assert "Static" in net["applied_value"]

    @pytest.mark.asyncio
    async def test_encoding_no_changes_needed(self, tmp_path):
        cam = _reolink_camera(
            tmp_path,
            {
                "SetRecV20": _reolink_ok("SetRecV20"),
                "SetNtp": _reolink_ok("SetNtp"),
                "GetEnc": _get_enc(
                    {
                        "vType": "h265",
                        "bitRate": 12288,
                        "frameRate": 20,
                        "gop": 2,
                        "profile": "High",
                    },
                    STOCK_FIRMWARE_RATES,
                ),
            },
        )
        results = await cam.apply_optimal_settings()
        enc = next(r for r in results if r["setting"] == "encoding")
        assert enc["applied_value"] == "No changes needed"

    @staticmethod
    def _enc_responses(set_enc_response, rates=CUSTOM_FIRMWARE_RATES, bit_rate=6144):
        return {
            "GetEnc": _get_enc(
                {"bitRate": bit_rate, "frameRate": 20, "gop": 1, "profile": "High"},
                rates,
            ),
            "SetEnc": set_enc_response,
        }

    @staticmethod
    def _sent_main(cam):
        set_enc = [b for b in cam._client.posted if b[0]["cmd"] == "SetEnc"]
        assert len(set_enc) == 1
        return set_enc[0][0]["param"]["Enc"]["mainStream"]

    @pytest.mark.asyncio
    async def test_sends_gop_inside_the_cameras_1_to_2_range(self, tmp_path):
        """gop is seconds (1 or 2); 40 makes the camera refuse the whole SetEnc."""
        from video_grouper.cameras.reolink import OPTIMAL_MAIN_GOP

        cam = _reolink_camera(tmp_path, self._enc_responses(_reolink_ok("SetEnc")))
        results = await cam.apply_optimal_settings()

        set_enc = [b for b in cam._client.posted if b[0]["cmd"] == "SetEnc"]
        assert len(set_enc) == 1
        main = set_enc[0][0]["param"]["Enc"]["mainStream"]
        assert main["gop"] == OPTIMAL_MAIN_GOP == 2
        assert 1 <= main["gop"] <= 2
        # The bitrate rides in the same call, so it is only applied if gop is valid.
        assert main["bitRate"] == 20480  # this camera's highest listed value
        enc = next(r for r in results if r["setting"] == "encoding")
        assert enc["success"] is True
        assert "GOP 1->2s" in enc["applied_value"]

    @pytest.mark.asyncio
    async def test_refused_set_enc_is_reported_with_the_cameras_reason(self, tmp_path):
        refused = MockResponse(
            json_data=[
                {
                    "cmd": "SetEnc",
                    "code": 1,
                    "error": {"detail": "set config failed", "rspCode": -13},
                }
            ]
        )
        cam = _reolink_camera(tmp_path, self._enc_responses(refused))
        results = await cam.apply_optimal_settings()

        enc = next(r for r in results if r["setting"] == "encoding")
        assert enc["success"] is False
        assert enc["applied_value"] == ""  # nothing was applied
        assert "rspCode -13" in enc["error"]
        assert "set config failed" in enc["error"]
        assert "nothing changed" in enc["error"]
        assert "bitrate 6144->20480kbps" in enc["error"]  # what was attempted

    @pytest.mark.asyncio
    async def test_bitrate_is_the_highest_the_firmware_lists(self, tmp_path):
        """Stock firmware lists up to 12288; custom firmware on the Duo 3 lists
        3072-10240 and 20480 and refuses 12288 with rspCode -4. The largest
        listed value is used either way."""
        cases = ((STOCK_FIRMWARE_RATES, 12288), (CUSTOM_FIRMWARE_RATES, 20480))
        for rates, want in cases:
            cam = _reolink_camera(
                tmp_path, self._enc_responses(_reolink_ok("SetEnc"), rates)
            )
            await cam.apply_optimal_settings()
            assert self._sent_main(cam)["bitRate"] == want

    @pytest.mark.asyncio
    async def test_already_at_the_highest_listed_bitrate_is_left_alone(self, tmp_path):
        cam = _reolink_camera(
            tmp_path, self._enc_responses(_reolink_ok("SetEnc"), bit_rate=20480)
        )
        results = await cam.apply_optimal_settings()
        assert self._sent_main(cam)["bitRate"] == 20480  # only gop changes
        enc = next(r for r in results if r["setting"] == "encoding")
        assert "bitrate" not in enc["applied_value"]

    @pytest.mark.asyncio
    async def test_a_short_list_uses_its_top_and_notes_it_is_low(self, tmp_path):
        cam = _reolink_camera(
            tmp_path,
            self._enc_responses(_reolink_ok("SetEnc"), [2048, 4096, 8192], 2048),
        )
        results = await cam.apply_optimal_settings()
        assert self._sent_main(cam)["bitRate"] == 8192
        enc = next(r for r in results if r["setting"] == "encoding")
        assert enc["success"] is True
        assert "highest bitrate 8192kbps is below 12288kbps" in enc["applied_value"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rates", [None, []])
    async def test_no_listed_bitrates_leaves_the_bitrate_alone(self, tmp_path, rates):
        cam = _reolink_camera(
            tmp_path, self._enc_responses(_reolink_ok("SetEnc"), rates)
        )
        results = await cam.apply_optimal_settings()
        assert self._sent_main(cam)["bitRate"] == 6144  # unchanged
        enc = next(r for r in results if r["setting"] == "encoding")
        assert (
            "camera lists no bitrates; bitrate left unchanged" in (enc["applied_value"])
        )

    @pytest.mark.asyncio
    async def test_an_unlisted_bitrate_refusal_is_reported(self, tmp_path):
        # The camera's own reply to bitRate=12288, recorded 2026-11-29.
        refused = MockResponse(
            json_data=[
                {
                    "cmd": "SetEnc",
                    "code": 1,
                    "error": {"detail": "param error", "rspCode": -4},
                }
            ]
        )
        cam = _reolink_camera(tmp_path, self._enc_responses(refused))
        results = await cam.apply_optimal_settings()
        enc = next(r for r in results if r["setting"] == "encoding")
        assert enc["success"] is False
        assert 'rspCode -4, "param error"' in enc["error"]

    @pytest.mark.asyncio
    async def test_refusal_carried_in_value_with_code_zero_is_not_success(
        self, tmp_path
    ):
        refused = _reolink_ok("SetEnc", {"rspCode": -13})
        cam = _reolink_camera(tmp_path, self._enc_responses(refused))
        results = await cam.apply_optimal_settings()

        enc = next(r for r in results if r["setting"] == "encoding")
        assert enc["success"] is False
        assert "rspCode -13" in enc["error"]


@pytest.mark.parametrize(
    ("data", "refused"),
    [
        ([{"cmd": "SetEnc", "code": 0, "value": {"rspCode": 200}}], False),
        ([{"cmd": "SetEnc", "code": 0, "value": {}}], False),
        ([{"cmd": "SetEnc", "code": 0}], False),
        ([{"cmd": "SetEnc", "code": 0, "value": {"rspCode": -13}}], True),
        (
            [{"cmd": "SetEnc", "code": 1, "error": {"rspCode": -13, "detail": "x"}}],
            True,
        ),
        ([{"cmd": "SetEnc", "code": 1}], True),
        (None, True),
        ([], True),
    ],
)
def test_reolink_rejection_reads_every_refusal_shape(data, refused):
    from video_grouper.cameras.reolink import reolink_rejection

    assert bool(reolink_rejection(data)) is refused


class TestReolinkPasswordChange:
    @pytest.mark.asyncio
    async def test_success(self, tmp_path):
        cam = _reolink_camera(
            tmp_path,
            {"ModifyUser": _reolink_ok("ModifyUser", {"rspCode": 200})},
        )
        assert await cam.change_camera_password("admin", "newpass123") is True
        assert cam.password == "newpass123"
        assert cam._token is None  # token invalidated

    @pytest.mark.asyncio
    async def test_failure(self, tmp_path):
        cam = _reolink_camera(
            tmp_path,
            {"ModifyUser": _reolink_error("ModifyUser")},
        )
        assert await cam.change_camera_password("admin", "newpass") is False
        assert cam.password == "admin"


# ── Partial Failure Tests ──────────────────────────────────────────


class TestPartialFailure:
    @pytest.mark.asyncio
    async def test_dahua_partial_failure(self, tmp_path):
        """Recording succeeds, NTP fails, encoding fails."""
        cam = _dahua_camera(
            tmp_path,
            {
                "RecordMode[0].Mode=1": MockResponse(text="OK\n"),
                "NTP.Enable": MockResponse(status_code=500, text="Error"),
            },
        )
        results = await cam.apply_optimal_settings()
        rec = next(r for r in results if r["setting"] == "recording")
        assert rec["success"] is True

        ntp = next(r for r in results if r["setting"] == "ntp")
        assert ntp["success"] is False

    @pytest.mark.asyncio
    async def test_reolink_partial_failure(self, tmp_path):
        """Recording succeeds, NTP fails."""
        cam = _reolink_camera(
            tmp_path,
            {
                "SetRecV20": _reolink_ok("SetRecV20"),
                "SetNtp": _reolink_error("SetNtp"),
                "GetEnc": _reolink_ok(
                    "GetEnc",
                    {
                        "Enc": {
                            "mainStream": {
                                "bitRate": 12288,
                                "frameRate": 20,
                                "gop": 2,
                                "profile": "High",
                            }
                        }
                    },
                ),
            },
        )
        results = await cam.apply_optimal_settings()
        rec = next(r for r in results if r["setting"] == "recording")
        assert rec["success"] is True

        ntp = next(r for r in results if r["setting"] == "ntp")
        assert ntp["success"] is False


# ── probe_dahua Tests ──────────────────────────────────────────────


class TestProbeDahua:
    @pytest.mark.asyncio
    async def test_success(self, monkeypatch):
        from unittest.mock import AsyncMock, MagicMock, patch

        from video_grouper.cameras import discovery

        response_text = (
            "deviceName=TestCam\n"
            "model=IPC-HFW2831T\n"
            "macAddress=AA:BB:CC:DD:EE:FF\n"
            "firmwareVersion=2.800.0000\n"
            "serialNumber=SN12345\n"
        )

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = response_text

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "video_grouper.cameras.discovery.httpx.AsyncClient",
            return_value=mock_client,
        ):
            result = await discovery.probe_dahua("192.168.1.100", "admin", "admin")

        assert result is not None
        assert result.model == "IPC-HFW2831T"
        assert result.mac == "AA:BB:CC:DD:EE:FF"
        assert result.manufacturer == "Dahua"

    @pytest.mark.asyncio
    async def test_connection_refused(self, monkeypatch):
        from unittest.mock import AsyncMock, patch

        from video_grouper.cameras import discovery

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(
            side_effect=httpx.ConnectError("Connection refused")
        )
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "video_grouper.cameras.discovery.httpx.AsyncClient",
            return_value=mock_client,
        ):
            result = await discovery.probe_dahua("192.168.1.100", "admin", "admin")

        assert result is None

    @pytest.mark.asyncio
    async def test_bad_credentials(self, monkeypatch):
        from unittest.mock import AsyncMock, MagicMock, patch

        from video_grouper.cameras import discovery

        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.text = "Unauthorized"

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "video_grouper.cameras.discovery.httpx.AsyncClient",
            return_value=mock_client,
        ):
            result = await discovery.probe_dahua("192.168.1.100", "admin", "wrong")

        assert result is None
