"""Setup-time camera configuration, one group at a time (reolink_setup).

A stateful fake camera answers the real ReolinkCamera API calls: Get commands
return its state, Set commands change it (or are refused the way the camera
refused them on 2026-11-29), so every group's write AND read-back is exercised.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import pytest

from video_grouper.cameras.reolink import ReolinkCamera, ReolinkFirmware
from video_grouper.cameras.reolink_setup import (
    configure_encoder,
    configure_image,
    configure_network,
    configure_recording,
    configure_reolink,
    configure_sound,
    configure_time,
    local_time_rules,
    read_recording,
    set_recording,
)
from video_grouper.utils.config import CameraConfig


@pytest.fixture(autouse=True)
def mock_httpx():  # noqa: PT004 - overrides conftest's: the fake camera is an httpx transport
    yield None


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004 - overrides conftest's: real temp dirs
    yield None


STOCK = ReolinkFirmware("stock", {}, "bitrate list")
CUSTOM_NETSTATE = ReolinkFirmware(
    "custom", {"variant": "soccercam", "netstate": "v3"}, "manifest"
)
CUSTOM_PLAIN = ReolinkFirmware("custom", {"variant": "comprehensive"}, "manifest")

CUSTOM_RATES = [3072, 4096, 5120, 6144, 7168, 8192, 9216, 10240, 20480]
STOCK_RATES = [1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192, 10240, 12288]


def _resp(status=200, payload=None, text=""):
    r = (
        httpx.Response(status, json=payload)
        if payload is not None
        else httpx.Response(status, text=text)
    )
    return r


class FakeReolink:
    """A camera that keeps state. ``refuse`` maps a Set command to the reply it
    is refused with; ``ignore`` lists Set commands it accepts but does not
    apply; ``down_after`` makes every call after that Set command fail."""

    def __init__(self, rates=CUSTOM_RATES):
        self.rates = rates
        self.enc = {
            "audio": 0,
            "channel": 0,
            "mainStream": {
                "bitRate": 4096,
                "frameRate": 15,
                "gop": 1,
                "profile": "Main",
                "size": "7680*2160",
            },
            "subStream": {"bitRate": 512},
        }
        # Stock firmware's own initial recording values (read on the camera
        # 2026-11-29): enabled, the timed row all off, motion/detection rows on.
        self.rec = {
            "enable": 1,
            "overwrite": 0,
            "postRec": "15 Seconds",
            "preRec": 1,
            "saveDay": 7,
            "schedule": {
                "channel": 0,
                "table": {"TIMING": "0" * 168, "MD": "1" * 168, "AI_PEOPLE": "1" * 168},
            },
        }
        self.ntp = {"enable": 0, "server": "", "port": 123, "interval": 1440}
        self.time = {
            "Time": {
                "year": 2026,
                "mon": 11,
                "day": 29,
                "hour": 12,
                "min": 0,
                "sec": 0,
                "timeZone": 0,
            },
            "Dst": {"enable": 0},
        }
        self.isp = {
            "channel": 0,
            "backLight": "Off",
            "drc": 128,
            "dayNight": "Auto",
            "antiFlicker": "50HZ",
            "nr3d": 1,
        }
        self.image = {
            "channel": 0,
            "saturation": 128,
            "contrast": 128,
            "bright": 128,
            "sharpen": 128,
            "hue": 128,
        }
        self.link = {
            "activeLink": "LAN",
            "type": "DHCP",
            "mac": "ec:71:db:00:00:01",
            "static": {
                "ip": "192.168.86.22",
                "mask": "255.255.255.0",
                "gateway": "192.168.86.1",
            },
            "dns": {"auto": 1, "dns1": "192.168.86.1", "dns2": ""},
        }
        self.refuse: dict[str, dict] = {}
        self.ignore: set[str] = set()
        self.down_after: str | None = None
        self.down = False
        self.lose_reply: set[str] = set()
        self.sent: list[tuple[str, dict]] = []
        self.logins = 0
        self.logouts = 0

    def handle(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("no answer", request=request)
        cmd = request.url.params.get("cmd")
        if cmd is None:  # the build manifest, which only custom firmware has
            return _resp(404)
        body = json.loads(request.content or b"[]")
        param = body[0].get("param", {}) if body else {}
        self.sent.append((cmd, param))
        ok = [{"cmd": cmd, "code": 0, "value": {"rspCode": 200}}]
        if cmd == "Login":
            self.logins += 1
            return _resp(
                payload=[
                    {
                        "cmd": cmd,
                        "code": 0,
                        "value": {"Token": {"name": "tok", "leaseTime": 3600}},
                    }
                ]
            )
        if cmd == "Logout":
            self.logouts += 1
            return _resp(payload=ok)
        if cmd in self.refuse:
            return _resp(payload=[{"cmd": cmd, **self.refuse[cmd]}])
        getters = {
            "GetEnc": lambda: {
                "value": {"Enc": copy.deepcopy(self.enc)},
                "range": {
                    "Enc": [
                        {
                            "mainStream": {
                                "bitRate": self.rates,
                                "frameRate": [20, 18, 16, 15, 12, 10],
                                "gop": {"min": 1, "max": 2},
                                "profile": ["Base", "Main", "High"],
                            }
                        }
                    ]
                },
            },
            "GetRecV20": lambda: {"value": {"Rec": copy.deepcopy(self.rec)}},
            "GetNtp": lambda: {"value": {"Ntp": copy.deepcopy(self.ntp)}},
            "GetTime": lambda: {"value": copy.deepcopy(self.time)},
            "GetIsp": lambda: {"value": {"Isp": copy.deepcopy(self.isp)}},
            "GetImage": lambda: {"value": {"Image": copy.deepcopy(self.image)}},
            "GetLocalLink": lambda: {"value": {"LocalLink": copy.deepcopy(self.link)}},
        }
        if cmd in getters:
            return _resp(payload=[{"cmd": cmd, "code": 0, **getters[cmd]()}])
        if cmd not in self.ignore:
            if cmd == "SetEnc":
                self.enc = copy.deepcopy(param["Enc"])
            elif cmd == "SetRecV20":
                rec = param["Rec"]
                self.rec.update({k: v for k, v in rec.items() if k != "schedule"})
                if "schedule" in rec:
                    self.rec["schedule"]["table"].update(rec["schedule"]["table"])
            elif cmd == "SetNtp":
                self.ntp.update(param["Ntp"])
            elif cmd == "SetTime":
                self.time["Time"].update(param.get("Time", {}))
                self.time["Dst"].update(param.get("Dst", {}))
            elif cmd == "SetIsp":
                self.isp.update(param["Isp"])
            elif cmd == "SetImage":
                self.image.update(param["Image"])
            elif cmd == "SetLocalLink":
                self.link = copy.deepcopy(param["LocalLink"])
        if cmd == self.down_after:
            self.down = True
        if cmd in self.lose_reply:
            raise httpx.ReadTimeout("reply lost", request=request)
        return _resp(payload=ok)

    def set_cmds(self):
        return [c for c, _ in self.sent if c.startswith("Set")]


def _camera(fake: FakeReolink, tmp_path) -> tuple[ReolinkCamera, httpx.AsyncClient]:
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake.handle))
    cfg = CameraConfig(
        name="field",
        type="reolink",
        device_ip="192.168.86.22",
        username="admin",
        password="pw",
    )
    return ReolinkCamera(cfg, str(tmp_path), client=client), client


# ── encoder ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_encoder_uses_the_most_the_camera_offers_and_reads_it_back(tmp_path):
    fake = FakeReolink()
    cam, client = _camera(fake, tmp_path)
    r = await configure_encoder(cam, client, STOCK, apply=True)
    assert r.status == "applied", r
    assert r.after == {"bitRate": 20480, "frameRate": 20, "gop": 2, "profile": "High"}
    assert fake.enc["subStream"] == {
        "bitRate": 512
    }  # the rest of Enc is sent back as read


@pytest.mark.asyncio
async def test_encoder_on_stock_firmware_takes_its_list_top(tmp_path):
    fake = FakeReolink(rates=STOCK_RATES)
    cam, client = _camera(fake, tmp_path)
    r = await configure_encoder(cam, client, STOCK, apply=True)
    assert r.after["bitRate"] == 12288


@pytest.mark.asyncio
async def test_encoder_already_set_writes_nothing(tmp_path):
    fake = FakeReolink()
    fake.enc["mainStream"].update(bitRate=20480, frameRate=20, gop=2, profile="High")
    cam, client = _camera(fake, tmp_path)
    r = await configure_encoder(cam, client, STOCK, apply=True)
    assert r.status == "already set"
    assert fake.set_cmds() == []


@pytest.mark.asyncio
async def test_encoder_plan_mode_writes_nothing(tmp_path):
    fake = FakeReolink()
    cam, client = _camera(fake, tmp_path)
    r = await configure_encoder(cam, client, STOCK, apply=False)
    assert r.status == "would apply"
    assert r.after["bitRate"] == 20480
    assert fake.set_cmds() == []


@pytest.mark.asyncio
async def test_encoder_refusal_carries_the_cameras_reason(tmp_path):
    fake = FakeReolink()
    # The camera's own reply to an unlisted bitrate, recorded 2026-11-29.
    fake.refuse["SetEnc"] = {
        "code": 1,
        "error": {"detail": "param error", "rspCode": -4},
    }
    cam, client = _camera(fake, tmp_path)
    r = await configure_encoder(cam, client, STOCK, apply=True)
    assert r.status == "refused"
    assert 'rspCode -4, "param error"' in r.detail


@pytest.mark.asyncio
async def test_encoder_is_not_changed_while_custom_firmware_records(tmp_path):
    fake = FakeReolink()
    fake.rec["schedule"]["table"]["TIMING"] = "1" * 168
    cam, client = _camera(fake, tmp_path)
    r = await configure_encoder(cam, client, CUSTOM_NETSTATE, apply=True)
    assert r.status == "skipped" and "recording now" in r.summary
    assert "SetEnc" not in fake.set_cmds()


@pytest.mark.asyncio
async def test_encoder_on_custom_firmware_explains_the_reported_rate(tmp_path):
    fake = FakeReolink()
    cam, client = _camera(fake, tmp_path)
    r = await configure_encoder(cam, client, CUSTOM_PLAIN, apply=True)
    assert r.status == "applied"
    assert "higher rate than this reading shows" in r.summary


# ── recording ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_stock_recording_becomes_always_on_and_the_read_back_is_shown(tmp_path):
    fake = FakeReolink(rates=STOCK_RATES)
    cam, client = _camera(fake, tmp_path)
    r = await configure_recording(cam, client, STOCK, apply=True)
    assert r.status == "applied"
    assert r.before == {"enable": 1, "hours_on": 0, "overwrite": 0}
    assert r.after == {"enable": 1, "hours_on": 168, "overwrite": 1}
    assert (
        r.summary
        == "Records 168 of 168 hours a week, overwriting the oldest when the card is full."
    )
    # only the timed row is written; the motion/detection rows stay as they were
    assert fake.rec["schedule"]["table"]["MD"] == "1" * 168
    ((_, param),) = [s for s in fake.sent if s[0] == "SetRecV20"]
    assert param["Rec"]["schedule"]["table"] == {"TIMING": "1" * 168}


@pytest.mark.asyncio
async def test_a_schedule_the_camera_does_not_keep_is_reported_from_its_read_back(
    tmp_path,
):
    fake = FakeReolink(rates=STOCK_RATES)
    fake.ignore.add("SetRecV20")
    cam, client = _camera(fake, tmp_path)
    r = await configure_recording(cam, client, STOCK, apply=True)
    assert r.status == "not applied"
    assert r.summary == "Records 0 of 168 hours a week."  # what the camera says now
    assert "hours_on=0" in r.detail


@pytest.mark.asyncio
async def test_custom_firmware_that_switches_recording_is_left_alone(tmp_path):
    fake = FakeReolink()
    fake.rec["enable"] = 0  # not recording at home, on purpose
    cam, client = _camera(fake, tmp_path)
    r = await configure_recording(cam, client, CUSTOM_NETSTATE, apply=True)
    assert r.status == "skipped" and r.ok
    assert "Setup leaves that alone." in r.summary
    assert not any(c.startswith("SetRec") or c == "GetRecV20" for c, _ in fake.sent)


# ── time ─────────────────────────────────────────────────────────────


def _zone(name):
    zone = ZoneInfo(name)

    def offset_at(ts):
        d = datetime.fromtimestamp(ts, zone)
        return int(d.utcoffset().total_seconds()), bool(d.dst())

    return offset_at


def test_us_eastern_rules_use_the_standard_offset_all_year():
    std, rule = local_time_rules(2026, _zone("America/New_York"))
    assert std == -5 * 3600  # never the summer -4
    assert rule == {
        "offset": 1,
        "startMon": 3,
        "startWeek": 2,
        "startWeekday": 0,
        "startHour": 2,
        "startMin": 0,
        "startSec": 0,
        "endMon": 11,
        "endWeek": 1,
        "endWeekday": 0,
        "endHour": 2,
        "endMin": 0,
        "endSec": 0,
    }


def test_central_europe_gets_its_own_last_sunday_rules():
    std, rule = local_time_rules(2026, _zone("Europe/Berlin"))
    assert std == 3600
    assert (
        rule["startMon"],
        rule["startWeek"],
        rule["startWeekday"],
        rule["startHour"],
    ) == (3, 5, 0, 2)
    assert (rule["endMon"], rule["endWeek"], rule["endWeekday"], rule["endHour"]) == (
        10,
        5,
        0,
        3,
    )


def test_a_zone_without_daylight_saving_has_no_rule():
    assert local_time_rules(2026, _zone("Asia/Tokyo")) == (9 * 3600, None)


@pytest.mark.asyncio
async def test_time_sets_ntp_standard_zone_and_dst_then_reads_back(tmp_path):
    fake = FakeReolink()
    cam, client = _camera(fake, tmp_path)
    rules = local_time_rules(2026, _zone("America/New_York"))
    r = await configure_time(cam, client, STOCK, apply=True, rules=rules)
    assert r.status == "applied", r
    assert fake.ntp["enable"] == 1 and fake.ntp["server"] == "pool.ntp.org"
    assert fake.time["Time"]["timeZone"] == 18000  # seconds west, standard time
    assert fake.time["Dst"]["enable"] == 1 and fake.time["Dst"]["startWeek"] == 2
    assert "UTC-5 standard time, daylight saving on" in r.summary

    again = await configure_time(cam, client, STOCK, apply=True, rules=rules)
    assert again.status == "already set"


@pytest.mark.asyncio
async def test_an_ntp_server_the_owner_set_is_kept(tmp_path):
    fake = FakeReolink()
    fake.ntp.update(enable=1, server="192.168.86.1")
    cam, client = _camera(fake, tmp_path)
    r = await configure_time(cam, client, STOCK, apply=True, rules=(3600, None))
    assert fake.ntp["server"] == "192.168.86.1"
    assert "SetNtp" not in fake.set_cmds()
    assert r.status == "applied"


# ── image ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_image_profile_is_applied_and_read_back(tmp_path):
    fake = FakeReolink()
    cam, client = _camera(fake, tmp_path)
    r = await configure_image(cam, client, STOCK, apply=True)
    assert r.status == "applied"
    assert (
        fake.isp["backLight"] == "DynamicRangeControl"
        and fake.image["saturation"] == 150
    )
    assert fake.isp["nr3d"] == 1  # fields it does not set are sent back as read
    assert (
        await configure_image(cam, client, STOCK, apply=True)
    ).status == "already set"


# ── network ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_network_keeps_the_current_address_fixed(tmp_path):
    fake = FakeReolink()
    cam, client = _camera(fake, tmp_path)
    plan = await configure_network(cam, client, STOCK, apply=False)
    assert plan.status == "would apply"
    assert (
        plan.after["ip"],
        plan.after["mask"],
        plan.after["gateway"],
        plan.after["dns1"],
    ) == (
        "192.168.86.22",
        "255.255.255.0",
        "192.168.86.1",
        "192.168.86.1",
    )
    assert (
        "reserve 192.168.86.22 for this camera (MAC ec:71:db:00:00:01)" in plan.summary
    )
    assert fake.set_cmds() == []

    r = await configure_network(cam, client, STOCK, apply=True, settle_seconds=0)
    assert r.status == "applied"
    assert (
        fake.link["type"] == "Static" and fake.link["static"]["ip"] == "192.168.86.22"
    )
    assert fake.link["dns"] == {"auto": 0, "dns1": "192.168.86.1", "dns2": ""}
    assert (
        await configure_network(cam, client, STOCK, apply=True)
    ).status == "already set"


@pytest.mark.asyncio
async def test_network_dns_falls_back_to_the_gateway(tmp_path):
    fake = FakeReolink()
    fake.link["dns"]["dns1"] = ""
    cam, client = _camera(fake, tmp_path)
    await configure_network(cam, client, STOCK, apply=True, settle_seconds=0)
    assert fake.link["dns"]["dns1"] == "192.168.86.1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "static",
    [
        {
            "ip": "192.168.0.100",
            "mask": "255.255.255.0",
            "gateway": "192.168.0.1",
        },  # stale values
        {
            "ip": "192.168.86.22",
            "mask": "255.255.255.0",
            "gateway": "10.0.0.1",
        },  # gateway elsewhere
        {"ip": "192.168.86.22", "mask": "not-a-mask", "gateway": "192.168.86.1"},
    ],
)
async def test_network_values_that_do_not_match_the_live_connection_are_not_written(
    tmp_path, static
):
    fake = FakeReolink()
    fake.link["static"] = static
    cam, client = _camera(fake, tmp_path)
    r = await configure_network(cam, client, STOCK, apply=True)
    assert r.status == "needs owner"
    assert "Setup has not changed it" in r.summary
    assert fake.set_cmds() == []


@pytest.mark.asyncio
async def test_network_change_whose_reply_is_lost_is_judged_by_the_read_back(tmp_path):
    fake = FakeReolink()
    fake.lose_reply.add("SetLocalLink")
    cam, client = _camera(fake, tmp_path)
    r = await configure_network(cam, client, STOCK, apply=True, settle_seconds=0)
    assert r.status == "applied"


@pytest.mark.asyncio
async def test_a_camera_that_does_not_come_back_is_reported_with_recovery_steps(
    tmp_path,
):
    fake = FakeReolink()
    fake.down_after = "SetLocalLink"
    cam, client = _camera(fake, tmp_path)
    slept = []

    async def no_wait(s):
        slept.append(s)

    r = await configure_network(
        cam, client, STOCK, apply=True, sleep=no_wait, settle_seconds=0
    )
    assert r.status == "unreachable" and not r.ok
    assert "did not answer at 192.168.86.22" in r.detail
    assert "Scan" in r.detail and "DHCP" in r.detail


# ── all groups ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_all_groups_run_in_order_in_one_session_and_log_out(tmp_path):
    fake = FakeReolink(rates=STOCK_RATES)
    cam, _ = _camera(fake, tmp_path)
    results = await configure_reolink(cam, apply=True, firmware=STOCK)
    assert [r.group for r in results] == [
        "encoder",
        "sound",
        "recording",
        "time",
        "image",
        "network",
    ]
    assert all(r.ok for r in results), [(r.group, r.status, r.detail) for r in results]
    assert fake.logins == 1 and fake.logouts == 1


@pytest.mark.asyncio
async def test_one_refused_group_does_not_stop_the_others(tmp_path):
    fake = FakeReolink(rates=STOCK_RATES)
    fake.refuse["SetEnc"] = {
        "code": 1,
        "error": {"detail": "set config failed", "rspCode": -13},
    }
    cam, _ = _camera(fake, tmp_path)
    results = await configure_reolink(
        cam, apply=True, firmware=STOCK, groups=("encoder", "image")
    )
    assert [(r.group, r.status) for r in results] == [
        ("encoder", "refused"),
        ("image", "applied"),
    ]


@pytest.mark.asyncio
async def test_an_unreachable_camera_gives_one_result_per_group(tmp_path):
    fake = FakeReolink()
    fake.down = True
    cam, _ = _camera(fake, tmp_path)
    results = await configure_reolink(
        cam, apply=True, firmware=STOCK, groups=("encoder", "time")
    )
    assert [(r.group, r.status) for r in results] == [
        ("encoder", "unreachable"),
        ("time", "unreachable"),
    ]


# ── tray pause/resume ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_tray_recording_toggle_is_refused_when_the_firmware_switches_it(
    tmp_path, monkeypatch
):
    fake = FakeReolink()
    cam, _ = _camera(fake, tmp_path)

    async def custom():
        return CUSTOM_NETSTATE

    monkeypatch.setattr(cam, "detect_firmware", custom)
    ok, message = await set_recording(cam, False)
    assert ok is False
    assert "custom firmware switches recording itself" in message
    assert "SetRecV20" not in fake.set_cmds()


@pytest.mark.asyncio
async def test_tray_recording_toggle_on_stock_firmware_writes_the_schedule(
    tmp_path, monkeypatch
):
    fake = FakeReolink(rates=STOCK_RATES)
    cam, _ = _camera(fake, tmp_path)

    async def stock():
        return STOCK

    monkeypatch.setattr(cam, "detect_firmware", stock)
    ok, message = await set_recording(cam, True)
    assert ok is True and message == "Recording resumed"
    assert "SetRecV20" in fake.set_cmds()
    assert fake.logouts == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("switch", "manifest", "down", "state"),
    [
        (1, "", False, "on"),
        (0, "", False, "paused"),
        (0, "variant=soccercam\nnetstate=v3\n", False, "automatic"),
        (0, "variant=comprehensive\n", False, "paused"),
        (1, "", True, "unknown"),
    ],
)
async def test_the_tray_reads_whether_the_camera_records(
    tmp_path, switch, manifest, down, state
):
    fake = FakeReolink()
    fake.rec["enable"] = switch
    fake.down = down

    def handle(request):
        if manifest and "cmd" not in request.url.params:
            return _resp(text=manifest)
        return fake.handle(request)

    cam, _ = _camera(fake, tmp_path)
    cam._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    assert await read_recording(cam) == state
    assert fake.set_cmds() == []
    assert fake.logins == fake.logouts


def test_the_legacy_time_zone_offset_is_the_standard_one(monkeypatch):
    """apply_optimal_settings' offset used to fold the current DST shift in."""
    import video_grouper.cameras.reolink_setup as setup

    monkeypatch.setattr(
        setup,
        "local_time_rules",
        lambda: local_time_rules(2026, _zone("America/New_York")),
    )
    assert ReolinkCamera._get_reolink_tz_offset() == 18000


# ── sound ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_sound_that_is_off_is_turned_on_and_nothing_else_changes(tmp_path):
    fake = FakeReolink()
    before = copy.deepcopy(fake.enc)
    cam, client = _camera(fake, tmp_path)
    assert await cam.match_sound() == "done"
    assert fake.enc == {**before, "audio": 1}
    sent = [param for cmd, param in fake.sent if cmd == "SetEnc"]
    assert sent == [{"Enc": {**before, "audio": 1}}]
    # Already on: read, never written again.
    fake.sent.clear()
    assert await cam.match_sound() == "done"
    assert fake.set_cmds() == []
    await client.aclose()


@pytest.mark.asyncio
async def test_sound_stays_off_for_someone_who_turned_it_off(tmp_path):
    fake = FakeReolink()
    cam, client = _camera(fake, tmp_path)
    cam.config.record_sound = False
    assert await cam.match_sound() == "done"
    assert fake.set_cmds() == [] and fake.enc["audio"] == 0
    fake.enc["audio"] = 1
    assert await cam.match_sound() == "done"
    assert fake.enc["audio"] == 0
    await client.aclose()


@pytest.mark.asyncio
async def test_a_camera_that_does_not_take_the_sound_setting_says_so(tmp_path):
    fake = FakeReolink()
    cam, client = _camera(fake, tmp_path)
    fake.refuse["SetEnc"] = {
        "code": 1,
        "error": {"rspCode": -4, "detail": "param error"},
    }
    assert await cam.match_sound() == "failed"
    fake.refuse.clear()
    fake.ignore.add("SetEnc")  # accepted, but reads back unchanged
    assert await cam.match_sound() == "failed"
    fake.down = True
    assert await cam.match_sound() == "unreachable"
    await client.aclose()


@pytest.mark.asyncio
async def test_sound_waits_while_the_camera_may_be_recording_a_game(tmp_path):
    fake = FakeReolink()
    fake.rec["schedule"]["table"]["TIMING"] = "1" * 168
    cam, client = _camera(fake, tmp_path)
    result = await configure_sound(cam, client, CUSTOM_NETSTATE, apply=True)
    assert result.status == "skipped" and fake.set_cmds() == []
    fake.rec["enable"] = 0
    result = await configure_sound(cam, client, CUSTOM_NETSTATE, apply=True)
    assert result.status == "applied"
    # Nonstop recording at home is no game, and would never leave a moment.
    fake.enc["audio"], fake.rec["enable"] = 0, 1
    result = await configure_sound(cam, client, STOCK, apply=True)
    assert result.status == "applied"
    await client.aclose()


# ── the settings kept with each recording ────────────────────────────


@pytest.mark.asyncio
async def test_the_picture_and_sound_settings_are_read_as_the_camera_gives_them(
    tmp_path,
):
    fake = FakeReolink()
    cam, client = _camera(fake, tmp_path)
    fake.refuse["GetStitch"] = {"code": 1, "error": {"rspCode": -9}}  # one lens
    blocks = {"Enc": fake.enc, "Image": fake.image, "Isp": fake.isp}
    assert await cam.read_settings() == blocks
    seam = {"distance": 8.5, "stitchXMove": -3, "stitchYMove": 2}
    fake.refuse["GetStitch"] = {
        "code": 0,
        "value": {"stitch": seam},
        "initial": {"stitch": {"distance": 8.0, "stitchXMove": 0, "stitchYMove": 0}},
    }
    assert await cam.read_settings() == {**blocks, "stitch": seam}
    assert fake.set_cmds() == []
    # Nothing but these is even asked for: no users, network or serial number.
    assert {cmd for cmd, _ in fake.sent} == {
        "Login",
        "GetEnc",
        "GetImage",
        "GetIsp",
        "GetStitch",
    }
    assert fake.logins == 1
    await cam.close()
    assert fake.logouts == 1
