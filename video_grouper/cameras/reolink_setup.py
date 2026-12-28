"""Configure a Reolink camera through its own API, one group of settings at a time.

Setup applies everything the camera lets it configure, right after the camera
is selected. Each group uses the camera's own commands the way its API intends
and nothing more:

    encoder    GetEnc / SetEnc          frame rate, bitrate, keyframe interval, profile
    sound      GetEnc / SetEnc          sound on, unless the owner turned it off
    recording  GetRecV20 / SetRecV20    always-on schedule (stock firmware only)
    time       GetNtp / SetNtp, GetTime / SetTime    NTP, time zone, daylight saving
    image      GetIsp / SetIsp, GetImage / SetImage  the outdoor-field picture profile
    network    GetLocalLink / SetLocalLink           keep the address it has now, fixed

A group reads the current values, decides what differs, writes only that, and
reads the values back; its :class:`GroupResult` says what the camera reports
afterwards, so the owner sees whether a setting took. ``apply=False`` runs the
same reads and decisions without writing, for the confirmation screen.

Firmware matters for two groups (see :class:`~.reolink.ReolinkFirmware`):
custom firmware records by itself whenever it is not on the home network and
not at home
owns the recording schedule, so the recording group leaves it alone; and on
custom firmware the encoder is never changed while the camera is recording
(a change rebuilds the encode path and restarts the stream).
"""

from __future__ import annotations

import asyncio
import calendar
import ipaddress
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import httpx

from .reolink import (
    OPTIMAL_MAIN_GOP,
    OUTDOOR_IMAGE,
    OUTDOOR_ISP,
    ReolinkFirmware,
    listed_main_bitrates,
    reolink_rejection,
)

if TYPE_CHECKING:
    from .base import SoundOutcome
    from .reolink import ReolinkCamera

logger = logging.getLogger(__name__)

# The order setup applies them in. The encoder goes before recording (a stream
# restart before continuous recording starts, not during it); the network last,
# because it is the one change that can move the camera.
GROUP_ORDER = ("encoder", "sound", "recording", "time", "image", "network")

ALL_HOURS = "1" * 168  # the weekly schedule, one character per hour
NTP_SERVER = "pool.ntp.org"
# How long to wait for the camera to answer after a network change.
NETWORK_SETTLE_SECONDS = 60
NETWORK_POLL_SECONDS = 3


@dataclass(frozen=True)
class GroupResult:
    """What became of one group of settings.

    ``status`` is one of:
      "applied"     written, and the read-back shows the new values
      "already set" the camera already had them; nothing written
      "would apply" (``apply=False``) these changes would be made
      "skipped"     deliberately left alone (``summary`` says why)
      "refused"     the camera refused the write (``detail``: its reason);
                    nothing in the group changed
      "not applied" the write was accepted but the read-back differs
      "needs owner" setup will not decide this alone (``summary`` says why)
      "unreachable" the camera did not answer (``detail``: what to do)
    ``before`` and ``after`` are the camera's own values (``after`` is the
    read-back, or the proposed values when nothing was written).
    """

    group: str
    status: str
    summary: str
    before: dict[str, Any] = field(default_factory=dict)
    after: dict[str, Any] = field(default_factory=dict)
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status in ("applied", "already set", "would apply", "skipped")


class _Unanswered(Exception):
    """The camera gave no usable reply (no login, no answer, bad status)."""


async def _read(
    camera: ReolinkCamera,
    client: httpx.AsyncClient,
    cmd: str,
    param: dict[str, Any],
    action: int = 0,
) -> dict[str, Any]:
    data = await camera._api_call(
        client, cmd, param, action=action, log_name=f"setup_{cmd}"
    )
    if not data:
        raise _Unanswered(f"no reply to {cmd}")
    why = reolink_rejection(data)
    if why:
        raise _Unanswered(f"{cmd}: {why}")
    return data[0]


async def _write(
    camera: ReolinkCamera,
    client: httpx.AsyncClient,
    cmd: str,
    param: dict[str, Any],
) -> str:
    """Send a Set command; ``""`` when the camera took it, else its reason."""
    data = await camera._api_call(client, cmd, param, log_name=f"setup_{cmd}")
    if not data:
        raise _Unanswered(f"no reply to {cmd}")
    return reolink_rejection(data)


def _main_range(entry: dict[str, Any]) -> dict[str, Any]:
    ranges = (entry.get("range") or {}).get("Enc")
    if isinstance(ranges, dict):
        ranges = [ranges]
    for item in ranges if isinstance(ranges, list) else []:
        main = (item or {}).get("mainStream")
        if isinstance(main, dict):
            return main
    return {}


def _finish(
    group: str,
    target: dict[str, Any],
    after: dict[str, Any],
    before: dict[str, Any],
    summary: str,
) -> GroupResult:
    """``applied`` when the read-back carries every target value."""
    missing = {k: v for k, v in target.items() if after.get(k) != v}
    if missing:
        return GroupResult(
            group,
            "not applied",
            summary,
            before,
            after,
            f"the camera accepted the change but reads back {', '.join(f'{k}={after.get(k)!r}' for k in missing)}",
        )
    return GroupResult(group, "applied", summary, before, after)


# ── encoder ──────────────────────────────────────────────────────────


def _recording_now(rec: dict[str, Any]) -> bool:
    timing = ((rec.get("schedule") or {}).get("table") or {}).get("TIMING", "")
    return bool(rec.get("enable")) and "1" in str(timing)


async def configure_encoder(
    camera: ReolinkCamera,
    client: httpx.AsyncClient,
    firmware: ReolinkFirmware,
    apply: bool,
) -> GroupResult:
    ch = camera.channel
    entry = await _read(camera, client, "GetEnc", {"channel": ch}, action=1)
    enc = entry["value"]["Enc"]
    main = enc.setdefault("mainStream", {})
    offered = _main_range(entry)

    # Whatever the camera itself offers: its highest bitrate and frame rate,
    # its longest keyframe interval, and the High profile when listed.
    target: dict[str, Any] = {}
    rates = listed_main_bitrates(entry)
    if rates:
        target["bitRate"] = max(rates)
    fps = [f for f in offered.get("frameRate") or [] if isinstance(f, int | float)]
    if fps:
        target["frameRate"] = max(fps)
    gop = offered.get("gop")
    target["gop"] = (
        int(gop["max"]) if isinstance(gop, dict) and "max" in gop else OPTIMAL_MAIN_GOP
    )
    profiles = offered.get("profile")
    if not isinstance(profiles, list) or "High" in profiles:
        target["profile"] = "High"

    before = {k: main.get(k) for k in target}
    note = (
        " A custom build may encode at a higher rate than this reading shows once it"
        " records; that is expected."
        if firmware.kind == "custom"
        else ""
    )
    summary = (
        f"{target.get('bitRate', main.get('bitRate'))} kbps, "
        f"{target.get('frameRate', main.get('frameRate'))} fps, keyframe every "
        f"{target['gop']} s, {target.get('profile', main.get('profile'))} profile.{note}"
    )
    if before == target:
        return GroupResult("encoder", "already set", summary, before, before)

    if firmware.kind == "custom":
        rec = (await _read(camera, client, "GetRecV20", {"channel": ch}))["value"][
            "Rec"
        ]
        if _recording_now(rec):
            return GroupResult(
                "encoder",
                "skipped",
                "The camera is recording now; a change would restart its stream. "
                "Run setup again while it is not recording.",
                before,
                before,
            )
    if not apply:
        return GroupResult("encoder", "would apply", summary, before, target)

    main.update(target)
    why = await _write(camera, client, "SetEnc", {"Enc": enc})
    if why:
        return GroupResult("encoder", "refused", summary, before, before, why)
    back = (await _read(camera, client, "GetEnc", {"channel": ch}))["value"]["Enc"]
    after = {k: (back.get("mainStream") or {}).get(k) for k in target}
    return _finish("encoder", target, after, before, summary)


# ── sound ────────────────────────────────────────────────────────────


async def configure_sound(
    camera: ReolinkCamera,
    client: httpx.AsyncClient,
    firmware: ReolinkFirmware,
    apply: bool,
) -> GroupResult:
    """Sound on or off, as ``record_sound`` says; the rest of ``Enc`` as read."""
    ch = camera.channel
    on = camera.config.record_sound
    enc = (await _read(camera, client, "GetEnc", {"channel": ch}))["value"]["Enc"]
    before = {"audio": enc.get("audio")}
    target = {"audio": int(on)}
    summary = (
        "Your games are recorded with sound. You can turn it off in Settings."
        if on
        else "Your games are recorded without sound. You can turn it on in Settings."
    )
    if before == target:
        return GroupResult("sound", "already set", summary, before, before)

    # SetEnc restarts the stream. A camera that switches recording by itself
    # records only away from home, so this may be a game. Any other camera
    # records nonstop, and while Soccer-Cam can reach it, it is at home.
    if firmware.manages_recording:
        rec = (await _read(camera, client, "GetRecV20", {"channel": ch}))["value"][
            "Rec"
        ]
        if _recording_now(rec):
            return GroupResult(
                "sound",
                "skipped",
                "Your camera is recording right now. Soccer-Cam will change the "
                "sound setting when recording stops.",
                before,
                before,
            )
    if not apply:
        return GroupResult("sound", "would apply", summary, before, target)

    why = await _write(camera, client, "SetEnc", {"Enc": {**enc, **target}})
    if why:
        return GroupResult("sound", "refused", summary, before, before, why)
    back = (await _read(camera, client, "GetEnc", {"channel": ch}))["value"]["Enc"]
    return _finish("sound", target, {"audio": back.get("audio")}, before, summary)


async def match_sound(camera: ReolinkCamera) -> SoundOutcome:
    """The sound group alone, for the poller and the camera's page. Stays logged
    in: the poller's camera may be downloading with the same login."""
    client, close_client = camera._get_client()
    try:
        firmware = await camera.detect_firmware()
        result = await configure_sound(camera, client, firmware, apply=True)
    except (httpx.HTTPError, _Unanswered) as e:
        logger.info("Could not check the camera's sound: %s", e)
        return "unreachable"
    finally:
        if close_client:
            await client.aclose()
    if result.status == "skipped":
        return "recording"
    if not result.ok:
        logger.info("Camera's sound: %s %s", result.status, result.detail)
        return "failed"
    if result.status == "applied":
        logger.info(
            "Camera's sound turned %s", "on" if result.after["audio"] else "off"
        )
    return "done"


# ── recording ────────────────────────────────────────────────────────


def _schedule_state(rec: dict[str, Any]) -> dict[str, Any]:
    timing = str(((rec.get("schedule") or {}).get("table") or {}).get("TIMING", ""))
    return {
        "enable": int(rec.get("enable") or 0),
        "hours_on": timing.count("1"),
        "overwrite": int(rec.get("overwrite") or 0),
    }


def _schedule_summary(state: dict[str, Any]) -> str:
    if not state["enable"]:
        return "Recording is off."
    return f"Records {state['hours_on']} of 168 hours a week" + (
        ", overwriting the oldest when the card is full." if state["overwrite"] else "."
    )


async def configure_recording(
    camera: ReolinkCamera,
    client: httpx.AsyncClient,
    firmware: ReolinkFirmware,
    apply: bool,
) -> GroupResult:
    if firmware.manages_recording:
        return GroupResult(
            "recording",
            "skipped",
            "This camera turns recording on when it's away from home and off at home "
            "automatically. Setup leaves that alone.",
        )
    ch = camera.channel
    rec = (await _read(camera, client, "GetRecV20", {"channel": ch}))["value"]["Rec"]
    before = _schedule_state(rec)
    # Always on, and overwriting the oldest recording when the card is full:
    # without overwrite a continuously recording camera stops once it fills.
    target = {"enable": 1, "hours_on": 168, "overwrite": 1}
    if before == target:
        return GroupResult(
            "recording", "already set", _schedule_summary(before), before, before
        )
    if not apply:
        return GroupResult(
            "recording", "would apply", _schedule_summary(target), before, target
        )

    why = await _write(
        camera,
        client,
        "SetRecV20",
        {
            "Rec": {
                "enable": 1,
                "overwrite": 1,
                "schedule": {"channel": ch, "table": {"TIMING": ALL_HOURS}},
            }
        },
    )
    if why:
        return GroupResult(
            "recording", "refused", _schedule_summary(before), before, before, why
        )
    back = (await _read(camera, client, "GetRecV20", {"channel": ch}))["value"]["Rec"]
    after = _schedule_state(back)
    # The summary is the read-back: what the camera now reports it records.
    return _finish("recording", target, after, before, _schedule_summary(after))


# ── time ─────────────────────────────────────────────────────────────

OffsetAt = Callable[[float], tuple[int, bool]]


def _system_offset_at(ts: float) -> tuple[int, bool]:
    """This computer's UTC offset (seconds east) and whether DST is in force."""
    lt = time.localtime(ts)
    return lt.tm_gmtoff, lt.tm_isdst > 0


def local_time_rules(
    year: int | None = None, offset_at: OffsetAt = _system_offset_at
) -> tuple[int, dict[str, int] | None]:
    """``(standard offset in seconds east of UTC, DST rule)`` for this computer's
    time zone, found from its own transitions in ``year``.

    The camera takes only numbers: a standard offset and DST start/end as month,
    week of the month (5 = the last), weekday (0 = Sunday) and local hour. The
    rule is ``None`` where the zone keeps no daylight saving.
    """
    year = year or datetime.now(UTC).year
    t = calendar.timegm((year, 1, 1, 0, 0, 0))
    end = calendar.timegm((year + 1, 1, 1, 0, 0, 0))
    prev_off, prev_dst = offset_at(t)
    standard = prev_off if not prev_dst else None
    start = finish = None
    dst_off = None
    while t < end:
        t += 3600
        off, dst = offset_at(t)
        if not dst and standard is None:
            standard = off
        if (off, dst) != (prev_off, prev_dst):
            wall = datetime.fromtimestamp(t + prev_off, UTC)
            if dst and not prev_dst:
                start, dst_off = wall, off
            elif prev_dst and not dst:
                finish = wall
        prev_off, prev_dst = off, dst
    if standard is None:
        standard = prev_off
    if start is None or finish is None or dst_off is None:
        return standard, None

    def when(d: datetime, prefix: str) -> dict[str, int]:
        days = calendar.monthrange(d.year, d.month)[1]
        week = 5 if d.day + 7 > days else (d.day - 1) // 7 + 1
        return {
            f"{prefix}Mon": d.month,
            f"{prefix}Week": week,
            f"{prefix}Weekday": (d.weekday() + 1) % 7,
            f"{prefix}Hour": d.hour,
            f"{prefix}Min": d.minute,
            f"{prefix}Sec": 0,
        }

    rule = {
        "offset": round((dst_off - standard) / 3600),
        **when(start, "start"),
        **when(finish, "end"),
    }
    return standard, rule


def reolink_time_zone(standard_offset: int) -> int:
    """The camera's ``timeZone``: seconds WEST of UTC, of the standard offset
    (daylight saving is its own setting, so it is never folded in here)."""
    return -standard_offset


async def configure_time(
    camera: ReolinkCamera,
    client: httpx.AsyncClient,
    firmware: ReolinkFirmware,
    apply: bool,
    rules: tuple[int, dict[str, int] | None] | None = None,
) -> GroupResult:
    standard, dst_rule = rules or local_time_rules()
    ntp = (await _read(camera, client, "GetNtp", {}))["value"]["Ntp"]
    tval = (await _read(camera, client, "GetTime", {}))["value"]
    cur_time = dict(tval.get("Time") or {})
    cur_dst = dict(tval.get("Dst") or {})

    ntp_target: dict[str, Any] = {"enable": 1}
    if not ntp.get("server"):
        ntp_target["server"] = NTP_SERVER
    tz = reolink_time_zone(standard)
    dst_target: dict[str, int] = (
        {"enable": 1, **dst_rule} if dst_rule else {"enable": 0}
    )

    def state(n: dict, t: dict, d: dict) -> dict[str, Any]:
        s = {
            "ntp": n.get("enable"),
            "ntp_server": n.get("server"),
            "timeZone": t.get("timeZone"),
        }
        s.update({f"dst_{k}": d.get(k) for k in dst_target})
        return s

    before = state(ntp, cur_time, cur_dst)
    target = {
        "ntp": 1,
        "ntp_server": ntp.get("server") or NTP_SERVER,
        "timeZone": tz,
        **{f"dst_{k}": v for k, v in dst_target.items()},
    }
    hours = -tz / 3600
    summary = f"Clock set from {target['ntp_server']}; UTC{hours:+g} standard time" + (
        ", daylight saving on." if dst_rule else ", no daylight saving."
    )
    if before == target:
        return GroupResult("time", "already set", summary, before, before)
    if not apply:
        return GroupResult("time", "would apply", summary, before, target)

    if before["ntp"] != 1 or before["ntp_server"] != target["ntp_server"]:
        why = await _write(camera, client, "SetNtp", {"Ntp": {**ntp, **ntp_target}})
        if why:
            return GroupResult(
                "time", "refused", summary, before, before, f"SetNtp {why}"
            )
    cur_time["timeZone"] = tz
    cur_dst.update(dst_target)
    why = await _write(camera, client, "SetTime", {"Time": cur_time, "Dst": cur_dst})
    if why:
        return GroupResult("time", "refused", summary, before, before, f"SetTime {why}")
    n2 = (await _read(camera, client, "GetNtp", {}))["value"]["Ntp"]
    t2 = (await _read(camera, client, "GetTime", {}))["value"]
    after = state(n2, t2.get("Time") or {}, t2.get("Dst") or {})
    return _finish("time", target, after, before, summary)


# ── image ────────────────────────────────────────────────────────────


async def configure_image(
    camera: ReolinkCamera,
    client: httpx.AsyncClient,
    firmware: ReolinkFirmware,
    apply: bool,
) -> GroupResult:
    ch = camera.channel
    isp = (await _read(camera, client, "GetIsp", {"channel": ch}, action=1))["value"][
        "Isp"
    ]
    image = (await _read(camera, client, "GetImage", {"channel": ch}, action=1))[
        "value"
    ]["Image"]
    target = {**OUTDOOR_ISP, **OUTDOOR_IMAGE}
    before = {k: isp.get(k) for k in OUTDOOR_ISP} | {
        k: image.get(k) for k in OUTDOOR_IMAGE
    }
    summary = (
        f"Outdoor-field profile: wide dynamic range on, colour always, saturation "
        f"{OUTDOOR_IMAGE['saturation']}, contrast {OUTDOOR_IMAGE['contrast']}, "
        f"brightness {OUTDOOR_IMAGE['bright']}, sharpness {OUTDOOR_IMAGE['sharpen']}."
    )
    if before == target:
        return GroupResult("image", "already set", summary, before, before)
    if not apply:
        return GroupResult("image", "would apply", summary, before, target)

    if any(isp.get(k) != v for k, v in OUTDOOR_ISP.items()):
        why = await _write(camera, client, "SetIsp", {"Isp": {**isp, **OUTDOOR_ISP}})
        if why:
            return GroupResult(
                "image", "refused", summary, before, before, f"SetIsp {why}"
            )
    if any(image.get(k) != v for k, v in OUTDOOR_IMAGE.items()):
        why = await _write(
            camera, client, "SetImage", {"Image": {**image, **OUTDOOR_IMAGE}}
        )
        if why:
            return GroupResult(
                "image", "refused", summary, before, before, f"SetImage {why}"
            )
    isp2 = (await _read(camera, client, "GetIsp", {"channel": ch}))["value"]["Isp"]
    img2 = (await _read(camera, client, "GetImage", {"channel": ch}))["value"]["Image"]
    after = {k: isp2.get(k) for k in OUTDOOR_ISP} | {
        k: img2.get(k) for k in OUTDOOR_IMAGE
    }
    return _finish("image", target, after, before, summary)


# ── network ──────────────────────────────────────────────────────────

RESERVE_ADVICE = (
    "In your router's settings, reserve {ip} for this camera (MAC {mac}), or keep "
    "it outside the range the router hands out, so it is never given to another device."
)
UNREACHABLE_ADVICE = (
    "The camera did not answer at {ip} after the change. Check that it is powered "
    "and plugged in, then use Scan in setup to find it. If it still cannot be found, "
    "set its network back to DHCP in the Reolink app, or reset the camera, and run "
    "setup again."
)


def _network_state(link: dict[str, Any]) -> dict[str, Any]:
    static = link.get("static") or {}
    dns = link.get("dns") or {}
    return {
        "type": link.get("type"),
        "ip": static.get("ip"),
        "mask": static.get("mask"),
        "gateway": static.get("gateway"),
        "dns1": dns.get("dns1"),
        "dns2": dns.get("dns2"),
        "mac": link.get("mac"),
    }


def _same_subnet(ip: str, mask: str, gateway: str) -> bool:
    try:
        net = ipaddress.IPv4Network(f"{ip}/{mask}", strict=False)
        return (
            ipaddress.IPv4Address(gateway) in net
            and ipaddress.IPv4Address(ip) != net.network_address
        )
    except ValueError:
        return False


async def configure_network(
    camera: ReolinkCamera,
    client: httpx.AsyncClient,
    firmware: ReolinkFirmware,
    apply: bool,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    settle_seconds: float = NETWORK_SETTLE_SECONDS,
) -> GroupResult:
    """Fix the address the camera has now, using the values it reports.

    Written only when the camera's reported address is the one setup is
    talking to and its gateway is on that subnet; otherwise the values are
    shown and the owner decides (``"needs owner"``). DNS stays what the camera
    reports (on DHCP that is what the router gave it), else the gateway.
    """
    link = (await _read(camera, client, "GetLocalLink", {}))["value"]["LocalLink"]
    before = _network_state(link)
    host = camera.device_ip.split(":")[0]
    advice = RESERVE_ADVICE.format(
        ip=before["ip"] or host, mac=before["mac"] or "unknown"
    )

    if before["type"] == "Static" and before["ip"] == host:
        return GroupResult(
            "network", "already set", f"Fixed address {host}. {advice}", before, before
        )
    if before["ip"] != host or not _same_subnet(
        str(before["ip"]), str(before["mask"]), str(before["gateway"])
    ):
        return GroupResult(
            "network",
            "needs owner",
            f"The camera reports address {before['ip']}, mask {before['mask']}, gateway "
            f"{before['gateway']}, which does not match how setup reached it at {host}. "
            "Setup has not changed it.",
            before,
            before,
        )

    static = dict(link.get("static") or {})
    dns = dict(link.get("dns") or {})
    dns.update({"auto": 0, "dns1": dns.get("dns1") or before["gateway"]})
    target = {**before, "type": "Static", "dns1": dns["dns1"]}
    # The address, mask, gateway and DNS are shown beside this as values.
    summary = f"Keep {host} as this camera's fixed address. {advice}"
    if not apply:
        return GroupResult("network", "would apply", summary, before, target)

    try:
        why = await _write(
            camera,
            client,
            "SetLocalLink",
            {"LocalLink": {**link, "type": "Static", "static": static, "dns": dns}},
        )
    except (httpx.HTTPError, _Unanswered) as e:
        # The reply can be lost when the network restarts; the read-back decides.
        logger.info("SetLocalLink reply lost (%s); checking the camera answers", e)
        why = ""
    if why:
        return GroupResult("network", "refused", summary, before, before, why)

    deadline = time.monotonic() + settle_seconds
    while True:
        try:
            back = (await _read(camera, client, "GetLocalLink", {}))["value"][
                "LocalLink"
            ]
            after = _network_state(back)
            return _finish(
                "network", {"type": "Static", "ip": host}, after, before, summary
            )
        except (httpx.HTTPError, _Unanswered):
            if time.monotonic() >= deadline:
                return GroupResult(
                    "network",
                    "unreachable",
                    summary,
                    before,
                    target,
                    UNREACHABLE_ADVICE.format(ip=host),
                )
            await sleep(NETWORK_POLL_SECONDS)


# ── all groups ───────────────────────────────────────────────────────

_GROUPS = {
    "encoder": configure_encoder,
    "sound": configure_sound,
    "recording": configure_recording,
    "time": configure_time,
    "image": configure_image,
    "network": configure_network,
}


async def configure_reolink(
    camera: ReolinkCamera,
    *,
    apply: bool,
    groups: tuple[str, ...] = GROUP_ORDER,
    firmware: ReolinkFirmware | None = None,
) -> list[GroupResult]:
    """Run each group in ``groups`` (in :data:`GROUP_ORDER`), one result each.

    One login serves every group and is logged out at the end. A group that
    fails does not stop the next: the owner sees each one's outcome.
    """
    if firmware is None:
        firmware = await camera.detect_firmware()
    results: list[GroupResult] = []
    client, close_client = camera._get_client()
    try:
        for name in (g for g in GROUP_ORDER if g in groups):
            try:
                results.append(await _GROUPS[name](camera, client, firmware, apply))
            except (httpx.HTTPError, _Unanswered) as e:
                results.append(
                    GroupResult(
                        name,
                        "unreachable",
                        f"Could not reach the camera at {camera.device_ip}.",
                        detail=str(e),
                    )
                )
    finally:
        await camera._logout(client)
        if close_client:
            await client.aclose()
    return results


async def read_recording(camera: ReolinkCamera) -> str:
    """Whether the camera's master recording switch is "on" or "paused"; "automatic"
    when its own firmware switches it, "unknown" when it does not answer. For the
    tray. Logs out of the camera afterwards."""
    client, close_client = camera._get_client()
    try:
        firmware = await camera.detect_firmware()
        if firmware.manages_recording:
            return "automatic"
        answer = await _read(camera, client, "GetRecV20", {"channel": camera.channel})
        return "on" if answer["value"]["Rec"]["enable"] else "paused"
    except (httpx.HTTPError, _Unanswered) as e:
        logger.info("Could not read whether %s records: %s", camera.name, e)
        return "unknown"
    finally:
        await camera.close()
        if close_client:
            await client.aclose()


async def set_recording(camera: ReolinkCamera, enabled: bool) -> tuple[bool, str]:
    """Switch recording on or off (the camera's master recording switch), unless
    the camera's own firmware switches it (then refused, with the reason). For
    the tray's Pause/Resume Recording. Logs out of the camera afterwards."""
    try:
        firmware = await camera.detect_firmware()
        if firmware.manages_recording:
            return False, (
                "This camera's custom firmware switches recording itself "
                "(whenever it is not on the home network), so it is not changed here."
            )
        ok = await (camera.start_recording() if enabled else camera.stop_recording())
        verb = "resume" if enabled else "pause"
        if ok:
            return True, (
                "Recording resumed"
                if enabled
                else "Recording paused. Click Resume Recording before your next game."
            )
        return False, f"Failed to {verb} recording"
    finally:
        await camera.close()
