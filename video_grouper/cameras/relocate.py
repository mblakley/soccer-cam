"""Find a camera again when the address soccer-cam has for it stops answering.

A camera plugged into a home router takes its address by DHCP, and the router
may hand it a different one after a power cycle or when the lease changes.
soccer-cam reaches the camera only by the address in its ``[CAMERA.<name>]``
section, so without this it would stop finding the camera until someone ran
setup again.

When a camera has missed :data:`FAILED_POLLS_BEFORE_SEARCH` polls in a row, the
poller looks for it (at most once every :data:`SEARCH_INTERVAL_SECONDS`):

1. Sweep the directly attached networks for cameras
   (:func:`discovery.discover_cameras`, no login). The sweep covers the /24
   around each of this computer's own addresses, so a large subnet is never
   swept whole.
2. Narrow without a login: when the camera's MAC is known, the computer's own
   neighbour (ARP) table says which swept address has it, and only that address
   is logged into. When no MAC is known (a camera set up before it was
   recorded), at most :data:`MAX_LOGIN_CANDIDATES` cameras of the same make are
   tried. The addresses tried are logged; the login never is.
3. Log in with the stored username and password, read the serial number, and
   log out (:func:`discovery.identify_camera`; it uses the camera's HTTP API,
   the same transport every other call to the camera uses). The one whose
   serial matches is this camera: its new address is used at once and written
   to ``config.ini``. Any other camera is logged out of and left alone.

Nothing is guessed: without a known serial number there is no search. The
serial comes from ``[CAMERA.<name>] serial`` (written by setup) or, for a camera
set up before setup recorded it, from :data:`IDENTITY_FILE`, which the poller
fills the first time it reaches the camera (:func:`check_identity`). The poller
also checks, after every outage, that what answers at the address is this camera,
and syncs nothing from another one.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from video_grouper.utils.atomic_json import read_json, update_json

logger = logging.getLogger(__name__)

FAILED_POLLS_BEFORE_SEARCH = 3
# Without a known MAC, the most same-make cameras logged into per search.
MAX_LOGIN_CANDIDATES = 3
# The wait between searches starts here and doubles after each search that
# finds nothing, up to SEARCH_INTERVAL_MAX_SECONDS: a camera that is simply
# switched off between games is not swept for every few minutes all week.
SEARCH_INTERVAL_SECONDS = 600
SEARCH_INTERVAL_MAX_SECONDS = 3600
# How often to try again to read a camera's identity when it gave none.
IDENTITY_RETRY_SECONDS = 3600
IDENTITY_FILE = "camera_identity.json"


def _identity_path(storage_path: str) -> str:
    return os.path.join(storage_path, IDENTITY_FILE)


def _learned(cam_config: Any, storage_path: str) -> dict:
    learned = read_json(_identity_path(storage_path), default={}) or {}
    entry = learned.get(getattr(cam_config, "name", ""), {})
    return entry if isinstance(entry, dict) else {}


def known_serial(cam_config: Any, storage_path: str) -> str:
    """The camera's serial number: from its config, else as learned here."""
    serial = str(getattr(cam_config, "serial", "") or "")
    return serial or str(_learned(cam_config, storage_path).get("serial") or "")


def known_mac(cam_config: Any, storage_path: str) -> str:
    """The camera's MAC, normalised: from its config, else as learned here."""
    mac = str(getattr(cam_config, "mac", "") or "")
    return normalise_mac(
        mac or str(_learned(cam_config, storage_path).get("mac") or "")
    )


def normalise_mac(mac: str) -> str:
    return mac.strip().lower().replace("-", ":")


_MAC = re.compile(r"([0-9a-fA-F]{2}(?:[:-][0-9a-fA-F]{2}){5})")
_IP = re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b")


def parse_neighbours(text: str) -> dict[str, str]:
    """``{ip: mac}`` from ``/proc/net/arp`` or ``arp -a`` output (Windows,
    Linux, macOS formats); incomplete entries are left out."""
    table: dict[str, str] = {}
    for line in text.splitlines():
        ip, mac = _IP.search(line), _MAC.search(line)
        if ip and mac:
            m = normalise_mac(mac.group(1))
            if m != "00:00:00:00:00:00" and m != "ff:ff:ff:ff:ff:ff":
                table[ip.group(1)] = m
    return table


def neighbour_macs() -> dict[str, str]:
    """This computer's neighbour (ARP) table. The sweep has just talked to every
    address it found, so their MACs are in it."""
    try:
        with open("/proc/net/arp", encoding="utf-8") as f:
            return parse_neighbours(f.read())
    except OSError:
        pass
    try:
        out = subprocess.run(
            ["arp", "-a"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            # no console window flashing up from the service or the tray
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
    except (OSError, subprocess.SubprocessError) as e:
        logger.debug("CAMERA: no neighbour table: %s", e)
        return {}
    return parse_neighbours(out)


async def check_identity(camera: Any, storage_path: str) -> str:
    """Whether the device answering at the camera's address is this camera.

    ``"ok"``: its serial is the one known for this camera, or (when none is
    known yet) it was just recorded. ``"wrong"``: its serial (or, with no serial
    known, its MAC) is another camera's: nothing may be synced from it.
    ``"unknown"``: it gave no serial, so nothing is decided.
    """
    cam_config = getattr(camera, "config", None)
    try:
        info = await camera.get_device_info()
    except Exception as e:
        logger.debug("CAMERA: no device info from %s yet: %s", camera.name, e)
        return "unknown"
    serial = str((info or {}).get("serial_number") or "")
    if not serial:
        return "unknown"
    expected = known_serial(cam_config, storage_path)
    if expected:
        return "ok" if serial == expected else "wrong"

    mac = normalise_mac(str((info or {}).get("mac_address") or ""))
    expected_mac = normalise_mac(str(getattr(cam_config, "mac", "") or ""))
    if expected_mac and mac and mac != expected_mac:
        return "wrong"

    def add(data: dict) -> None:
        data[camera.name] = {"serial": serial, "mac": mac}

    try:
        update_json(_identity_path(storage_path), add, default={})
    except Exception as e:
        # Polling and downloads must go on whether or not this can be saved.
        logger.warning(
            "CAMERA: could not record the identity of %s: %s", camera.name, e
        )
    else:
        logger.info(
            "CAMERA: recorded the identity of %s (serial %s)", camera.name, serial
        )
    return "ok"


Identify = Callable[[str, str, str], Awaitable[Any]]
Discover = Callable[..., Awaitable[list[Any]]]


async def find_camera(
    cam_config: Any,
    serial: str,
    mac: str = "",
    *,
    discover: Discover | None = None,
    identify: Identify | None = None,
    neighbours: Callable[[], dict[str, str]] = neighbour_macs,
    attempt: int = 0,
) -> str | None:
    """The address on the attached networks of the camera with ``serial``, or
    ``None``. With a known ``mac`` only the address holding it is logged into
    (none, when no address has it); without one, or when this computer's
    neighbour table cannot be read, at most :data:`MAX_LOGIN_CANDIDATES`
    cameras, those of the same make first. ``attempt`` (the search count)
    rotates which ones, so a camera further down the list is tried in time."""
    from . import discovery

    discover = discover or discovery.discover_cameras
    identify = identify or discovery.identify_camera
    current = str(cam_config.device_ip).split(":")[0]
    make = str(cam_config.type).lower()
    found_devices = [
        d
        for d in await discover(3.0)
        if d.ip != current and (not d.vendor or d.vendor.lower() == make)
    ]
    # Devices that said they are this make first, then those that did not say.
    candidates = [d.ip for d in found_devices if d.vendor] + [
        d.ip for d in found_devices if not d.vendor
    ]
    mac = normalise_mac(mac)
    table = neighbours() if mac else {}
    if mac and table:
        candidates = [ip for ip in candidates if table.get(ip) == mac]
        if not candidates:
            logger.info(
                "CAMERA: no address on the network has %s's MAC", cam_config.name
            )
            return None
        candidates = candidates[:1]
    elif len(candidates) > MAX_LOGIN_CANDIDATES:
        start = (attempt * MAX_LOGIN_CANDIDATES) % len(candidates)
        candidates = (candidates[start:] + candidates[:start])[:MAX_LOGIN_CANDIDATES]
    logger.info(
        "CAMERA: looking for %s; trying %s",
        cam_config.name,
        ", ".join(candidates) or "none",
    )
    for ip in candidates:
        found = await identify(ip, cam_config.username, cam_config.password)
        if not found:
            continue
        found_type, info = found
        if found_type == make and str(getattr(info, "serial", "")) == serial:
            return ip
    return None


def with_port(old_address: str, ip: str) -> str:
    """``ip`` with the ``:port`` the old address carried, if it had one."""
    _, sep, port = str(old_address).partition(":")
    return f"{ip}:{port}" if sep and port else ip


def move_camera(camera: Any, ip: str) -> None:
    """Point a camera object at a new address (keeping any ``:port`` it had).
    Any API session it held was for the old address, so it is dropped."""
    ip = with_port(getattr(camera, "device_ip", ""), ip)
    camera.device_ip = ip
    cam_config = getattr(camera, "config", None)
    if cam_config is not None:
        cam_config.device_ip = ip
    if hasattr(camera, "_token"):
        camera._token = None
        camera._token_expiry = 0


def save_camera_address(config_path: Path, camera_name: str, ip: str) -> bool:
    """Write the camera's new address into ``config.ini``. The service restarts
    on a config change, so every part of it then uses the new address."""
    from video_grouper.utils.config import load_config, save_config

    config = load_config(config_path)
    for cam in config.cameras:
        if cam.name == camera_name:
            ip = with_port(cam.device_ip, ip)
            if cam.device_ip == ip:
                return False
            cam.device_ip = ip
            save_config(config, config_path)
            return True
    return False
