import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import aiofiles
import httpx
import pytz

from video_grouper.models import ConnectionEvent
from video_grouper.utils.config import CameraConfig
from video_grouper.utils.locking import FileLock
from video_grouper.utils.paths import get_camera_state_path

from . import register_camera
from .base import (
    Camera,
    ConfigResult,
    DeviceInfo,
    SoundOutcome,
    describe_download_error,
)
from .reolink_download import (
    collect_failure_notes,
    download_and_mux,
    summarize_failure_notes,
)

# What read_settings keeps: the command, and the block taken from its answer.
# GetStitch lines up the two pictures; a camera with one lens refuses it.
SETTINGS_BLOCKS = {
    "GetEnc": "Enc",
    "GetImage": "Image",
    "GetIsp": "Isp",
    "GetStitch": "stitch",
}

# Default timeout for camera HTTP requests (30 seconds connect, 60 seconds read)
CAMERA_HTTP_TIMEOUT = httpx.Timeout(60.0, connect=30.0)

logger = logging.getLogger(__name__)

# Outdoor-field image profile. Tuned 2026-06-15 against a controlled scene and
# measured objectively (chroma spread / contrast / clipping per setting) — see
# training/docs/DECISIONS.md. WDR on (DynamicRangeControl) keeps highlight detail
# in the high-dynamic-range sun+field scene; a MODERATE saturation/contrast boost
# improves on-field color differentiation (grass vs kits vs the white ball).
# Saturation above ~160 measurably CLIPS (>20% of field pixels) and *merges*
# colors, so it is deliberately capped at 150. Image values are 0-255 (128=default).
# nr3d (3D noise reduction) is left at the camera default here: turning it OFF
# recovers ~16x more fine detail (better for tiny far balls) but adds noise that
# eats the bitrate — that is a separate experiment to validate on real footage.
OUTDOOR_ISP = {
    "backLight": "DynamicRangeControl",
    "drc": 150,
    "dayNight": "Color",
    "antiFlicker": "Off",
}
OUTDOOR_IMAGE = {"saturation": 150, "contrast": 140, "bright": 118, "sharpen": 145}

# Main-stream keyframe interval. The API's ``gop`` is in seconds (a multiple of
# the frame rate), and GetEnc gives its range as 1 to 2: gop=1 is a keyframe every
# 20 frames at 20 fps, gop=2 every 40. A value outside the range makes the camera
# refuse the WHOLE SetEnc (rspCode -13 "set config failed"), so the bitrate and
# frame rate sent with it are lost too. 2 s halves the keyframes and frees their
# bits for the frames between (reolink-duo3-tweaks docs/FAR_FIELD_BITS.md).
OPTIMAL_MAIN_GOP = 2

# The main-stream bitrate is only ever a value the camera itself lists:
# GetEnc's ``range.Enc[*].mainStream.bitRate``. Any other value is refused
# with rspCode -4 "param error" and the whole SetEnc is lost. The list
# depends on the firmware:
#   - stock firmware: the list ends at 12288;
#   - custom firmware: on the Duo 3 checked 2026-11-29 the list is 3072-10240
#     and then 20480, and 12288 is refused.
# Picking the largest listed value is what lets this use whatever the firmware
# offers, matching the setup guidance of choosing the highest bitrate the
# camera lists.
MIN_GOOD_MAIN_BITRATE = 12288  # below this the result carries a note


def listed_main_bitrates(get_enc_entry: dict) -> list[int]:
    """The main-stream bitrates (kbps) a GetEnc ``action=1`` reply lists, or
    ``[]`` when the reply carries no usable range."""
    ranges = (get_enc_entry.get("range") or {}).get("Enc")
    if isinstance(ranges, dict):
        ranges = [ranges]
    if not isinstance(ranges, list):
        return []
    for entry in ranges:
        rates = ((entry or {}).get("mainStream") or {}).get("bitRate")
        if isinstance(rates, list):
            return [int(r) for r in rates if isinstance(r, int | float) and r > 0]
    return []


def reolink_rejection(data: list[dict] | None) -> str:
    """Why the camera did not accept a command, or ``""`` when it did.

    Covers both ways a refusal can come back: a nonzero ``code`` with an
    ``error`` object, and ``code`` 0 whose ``value.rspCode`` is not a success
    (200). The text carries the camera's own ``rspCode`` and ``detail``.
    """
    if not data:
        return "no response from the camera"
    entry = data[0]
    error = entry.get("error") or {}
    value = entry.get("value")
    rsp_code = error.get("rspCode")
    if rsp_code is None and isinstance(value, dict):
        rsp_code = value.get("rspCode")
    if entry.get("code") == 0 and rsp_code in (None, 0, 200):
        return ""
    parts = [f"code {entry.get('code')}"]
    if rsp_code is not None:
        parts.append(f"rspCode {rsp_code}")
    if error.get("detail"):
        parts.append(f'"{error["detail"]}"')
    return "camera refused: " + ", ".join(parts)


_PASSWORD_FIELD = re.compile(r'("password"\s*:\s*)"(?:[^"\\]|\\.)*"')


def redact_passwords(body: str) -> str:
    """``body`` with the value of every JSON ``"password"`` field replaced, so
    the debug HTTP logs never hold the camera login (Login, ModifyUser)."""
    return _PASSWORD_FIELD.sub(r'\1"***"', body)


# ── Firmware: stock or custom ─────────────────────────────────────────
#
# Every build reports the same stock version string, so the firmware is told
# apart by what it serves. Custom firmware writes a build manifest of
# ``key=value`` lines (``variant=``, ``pak=``, ``netstate=``, ``rootshell=``,
# ``roiqp=`` ...) that is readable with no login at BUILD_MANIFEST_PATH; stock
# firmware answers 404 there. Builds older than the manifest are told apart by
# the main-stream bitrate list instead: stock firmware's ends at 12288, custom
# firmware's at 20480 (reolink-duo3-tweaks docs/FIRMWARE_PATCH_NOTES.md).
BUILD_MANIFEST_PATH = "/downloadfile/soccercam/build.txt"
STOCK_FIRMWARE_MAX_BITRATE = 12288
CUSTOM_FIRMWARE_MAX_BITRATE = 20480


@dataclass(frozen=True)
class ReolinkFirmware:
    """What a Reolink camera runs: ``kind`` is "stock", "custom" or "unknown"
    (could not tell); ``manifest`` holds a custom build's manifest lines."""

    kind: str
    manifest: dict[str, str] = field(default_factory=dict)
    source: str = ""  # how it was told: "manifest", "bitrate list", or why not

    @property
    def manages_recording(self) -> bool:
        """True when the camera's own daemon switches recording on and off
        (custom firmware whose manifest has a ``netstate=`` line), so nothing
        else may set the recording schedule."""
        return self.kind == "custom" and bool(self.manifest.get("netstate"))


def parse_build_manifest(text: str) -> dict[str, str]:
    """The ``key=value`` lines of a build manifest (older builds wrote
    ``key: value``); anything else is ignored."""
    manifest: dict[str, str] = {}
    for line in text.splitlines():
        for sep in ("=", ":"):
            key, found, value = line.partition(sep)
            if found and key.strip() and " " not in key.strip():
                manifest[key.strip()] = value.strip()
                break
    return manifest


def firmware_from_bitrates(rates: list[int]) -> str:
    """ "custom", "stock" or "unknown" from the main-stream bitrate list."""
    if not rates:
        return "unknown"
    top = max(rates)
    if top >= CUSTOM_FIRMWARE_MAX_BITRATE:
        return "custom"
    if top <= STOCK_FIRMWARE_MAX_BITRATE:
        return "stock"
    return "unknown"


async def fetch_build_manifest(
    ip: str, client: httpx.AsyncClient | None = None
) -> dict[str, str] | None:
    """The camera's build manifest, ``{}`` when it has none (HTTP 404: stock
    firmware, or a custom build older than the manifest), or ``None`` when
    the camera could not be asked (no answer, another status)."""
    url = f"http://{ip}{BUILD_MANIFEST_PATH}"
    own = client is None
    http = client or httpx.AsyncClient(timeout=httpx.Timeout(5.0, connect=3.0))
    try:
        response = await http.get(url)
    except httpx.HTTPError as e:
        logger.debug("Reolink build manifest at %s not reachable: %s", ip, e)
        return None
    finally:
        if own:
            await http.aclose()
    if response.status_code == 404:
        return {}
    if response.status_code != 200:
        return None
    return parse_build_manifest(response.text)


class ReolinkCamera(Camera):
    """ReoLink camera implementation using the ReoLink HTTP JSON API."""

    def __init__(self, config: CameraConfig, storage_path: str, client=None):
        self.config = config
        self.storage_path = storage_path
        self.device_ip = config.device_ip
        self.username = config.username
        self.password = config.password
        self.channel = config.channel
        self._state_file = get_camera_state_path(storage_path)
        self._connection_events: list[ConnectionEvent] = []
        self._is_connected = False
        self._log_dir = os.path.join(self.storage_path, "camera_http_logs")
        os.makedirs(self._log_dir, exist_ok=True)
        self._client = client
        self.logger = logging.getLogger(__name__)
        self._token: str | None = None
        self._token_expiry: float = 0
        self._file_sizes: dict[str, int] = {}
        self._load_state()

    # ── Token management ──────────────────────────────────────────────

    async def _login(self, client: httpx.AsyncClient) -> bool:
        """Authenticate with the camera and obtain an API token."""
        url = f"http://{self.device_ip}/cgi-bin/api.cgi?cmd=Login&token=null"
        payload = [
            {
                "cmd": "Login",
                "action": 0,
                "param": {
                    "User": {
                        "userName": self.username,
                        "password": self.password,
                    }
                },
            }
        ]
        response = await client.post(url, json=payload)
        await self._log_http_call("login", response.request, response)

        if response.status_code != 200:
            logger.error(f"Login failed with status {response.status_code}")
            return False

        data = response.json()
        if not data or data[0].get("code") != 0:
            error = data[0].get("error") if data else "empty response"
            logger.error(f"Login failed: {error}")
            return False

        token_info = data[0]["value"]["Token"]
        self._token = token_info["name"]
        lease_time = token_info.get("leaseTime", 3600)
        # Refresh 60 seconds before expiry
        self._token_expiry = time.time() + lease_time - 60
        logger.debug("Successfully obtained ReoLink API token")
        return True

    async def _ensure_token(self, client: httpx.AsyncClient) -> bool:
        """Ensure we have a valid token, refreshing if needed."""
        if self._token and time.time() < self._token_expiry:
            return True
        return await self._login(client)

    def _api_url(self, cmd: str) -> str:
        """Build an API URL with the current token."""
        return f"http://{self.device_ip}/cgi-bin/api.cgi?cmd={cmd}&token={self._token}"

    # ── API helpers ───────────────────────────────────────────────────

    async def _api_call(
        self,
        client: httpx.AsyncClient,
        cmd: str,
        param: dict[str, Any],
        action: int = 0,
        log_name: str = "",
    ) -> list[dict] | None:
        """Make an authenticated API call. Returns the JSON response array or None.

        A token the camera no longer accepts (rspCode -6 "please login first":
        it was logged out, or the camera rebooted) is replaced by one fresh
        login and the call is made once more.
        """
        for attempt in (1, 2):
            if not await self._ensure_token(client):
                return None

            url = self._api_url(cmd)
            payload = [{"cmd": cmd, "action": action, "param": param}]
            response = await client.post(url, json=payload)
            await self._log_http_call(log_name or cmd, response.request, response)

            if response.status_code != 200:
                logger.error(
                    f"API call {cmd} failed with status {response.status_code}"
                )
                return None

            data = response.json()
            if not data:
                logger.error(f"API call {cmd} returned empty response")
                return None

            error = data[0].get("error") if isinstance(data[0], dict) else None
            if attempt == 1 and isinstance(error, dict) and error.get("rspCode") == -6:
                logger.info(
                    "Reolink %s: token no longer accepted; logging in again", cmd
                )
                self._token = None
                self._token_expiry = 0
                continue
            return data
        return None

    async def _logout(self, client: httpx.AsyncClient) -> None:
        """End this instance's API session on the camera, if it has one.

        The camera allows only a few sessions at once and holds an abandoned
        one for its whole lease (an hour), so every login must be paired with
        a logout. Best effort: a camera that does not answer is not an error.
        """
        token = self._token
        if not token:
            return
        self._token = None
        self._token_expiry = 0
        url = f"http://{self.device_ip}/cgi-bin/api.cgi?cmd=Logout&token={token}"
        try:
            await client.post(url, json=[{"cmd": "Logout", "action": 0, "param": {}}])
        except Exception as e:
            logger.debug("Reolink logout from %s failed: %s", self.device_ip, e)

    def _refusal(self, cmd: str, data: list[dict] | None) -> str:
        """:func:`reolink_rejection` for ``cmd``'s response, logged when refused."""
        why = reolink_rejection(data)
        if why:
            logger.warning("Reolink %s at %s: %s", cmd, self.device_ip, why)
        return why

    @staticmethod
    def _datetime_to_reolink(dt: datetime) -> dict[str, int]:
        """Convert a datetime to ReoLink's time dict format."""
        return {
            "year": dt.year,
            "mon": dt.month,
            "day": dt.day,
            "hour": dt.hour,
            "min": dt.minute,
            "sec": dt.second,
        }

    @staticmethod
    def _reolink_to_datetime_str(t: dict[str, int]) -> str:
        """Convert ReoLink's time dict to an ISO-style datetime string."""
        return (
            f"{t['year']:04d}-{t['mon']:02d}-{t['day']:02d} "
            f"{t['hour']:02d}:{t['min']:02d}:{t['sec']:02d}"
        )

    def _parse_file_list(self, raw_files: list) -> list[dict[str, Any]]:
        """Parse raw file entries from SearchResult into our file list format."""
        files = []
        for f in raw_files:
            start = f.get("StartTime", {})
            end = f.get("EndTime", {})
            file_entry = {
                "path": f.get("name", ""),
                "startTime": self._reolink_to_datetime_str(start),
                "endTime": self._reolink_to_datetime_str(end),
            }
            if "size" in f:
                size_val = int(f["size"])
                file_entry["size"] = size_val
                self._file_sizes[file_entry["path"]] = size_val
            files.append(file_entry)
        logger.info(f"Found {len(files)} recording files from ReoLink camera")
        return files

    async def _search_by_active_days(
        self,
        client,
        status_entries: list,
        start_time: datetime,
        end_time: datetime,
    ) -> list[dict[str, Any]]:
        """Search day-by-day for files on days marked active in the status bitmap.

        Reolink's Search API returns a status bitmap (31-char string, one per day)
        instead of file results when the time range spans multiple months.
        """
        active_days = []
        for entry in status_entries:
            year = entry.get("year", 0)
            mon = entry.get("mon", 0)
            table = entry.get("table", "")
            for day_idx, char in enumerate(table):
                if char == "1":
                    day = day_idx + 1  # 0-indexed to 1-indexed
                    try:
                        dt = datetime(year, mon, day)
                        if start_time.date() <= dt.date() <= end_time.date():
                            active_days.append(dt)
                    except ValueError:
                        continue

        if not active_days:
            logger.info("No active recording days found in status bitmap")
            return []

        logger.info(
            f"Status bitmap shows {len(active_days)} active days, "
            f"searching each for files"
        )

        all_files = []
        for day in active_days:
            day_start = day.replace(hour=0, minute=0, second=0)
            day_end = day.replace(hour=23, minute=59, second=59)

            data = await self._api_call(
                client,
                "Search",
                {
                    "Search": {
                        "channel": self.channel,
                        "onlyStatus": 0,
                        "streamType": "main",
                        "StartTime": self._datetime_to_reolink(day_start),
                        "EndTime": self._datetime_to_reolink(day_end),
                    }
                },
                action=1,
                log_name="get_file_list_day",
            )

            if data is None:
                continue

            resp = data[0]
            if resp.get("code") != 0:
                continue

            sr = resp.get("value", {}).get("SearchResult", {})
            raw_files = sr.get("File", [])
            if raw_files:
                all_files.extend(self._parse_file_list(raw_files))

        return all_files

    # ── State persistence (same pattern as Dahua) ─────────────────────

    def _load_state(self):
        try:
            if os.path.exists(self._state_file):
                with open(self._state_file) as f:
                    all_state = json.load(f)
                    state = all_state.get(self.config.name, {})
                    self._connection_events = state.get("connection_events", [])
                    self._is_connected = state.get("is_connected", False)
        except Exception as e:
            logger.error(f"Error loading camera state: {e}")

    def _save_state(self):
        # Atomic write under a shared FileLock. CameraPoller writes the
        # high-water mark into the SAME camera_state.json file from a
        # different code path; a plain truncate-then-write here can leave the
        # reader (CameraPoller._get_latest_processed_time) catching an empty
        # or half-written file and silently resetting the HWM. Read-merge,
        # write to a temp file, then os.replace so the on-disk file is always
        # a complete, valid JSON document.
        try:
            os.makedirs(os.path.dirname(self._state_file), exist_ok=True)
            with FileLock(self._state_file):
                all_state = {}
                if os.path.exists(self._state_file):
                    try:
                        with open(self._state_file) as f:
                            all_state = json.load(f)
                    except (json.JSONDecodeError, FileNotFoundError):
                        all_state = {}
                cam_state = all_state.setdefault(self.config.name, {})
                cam_state["connection_events"] = self._connection_events
                cam_state["is_connected"] = self._is_connected
                temp_path = self._state_file + ".tmp"
                with open(temp_path, "w") as f:
                    json.dump(all_state, f, indent=4)
                os.replace(temp_path, self._state_file)
        except Exception as e:
            logger.error(f"Error saving camera state: {e}")

    def _get_local_timezone(self):
        timezone_str = getattr(self.config, "timezone", None)
        if not timezone_str and hasattr(self.config, "app"):
            timezone_str = getattr(self.config.app, "timezone", None)
        if not timezone_str:
            timezone_str = "America/New_York"
        try:
            return pytz.timezone(timezone_str)
        except pytz.UnknownTimeZoneError:
            logger.warning(f"Unknown timezone '{timezone_str}', falling back to UTC")
            return pytz.utc

    def _record_connection_event(self, event_type: str, message: str):
        local_tz = self._get_local_timezone()
        event: ConnectionEvent = {
            "event_datetime": datetime.now(local_tz).isoformat(),
            "event_type": event_type,
            "message": message,
        }
        self._connection_events.append(event)
        self._save_state()

    # How far past its start a still-open (never-closed) "connected" session
    # is allowed to extend when classifying home footage. A trailing
    # `connected` event with no matching `disconnected` used to be treated as
    # open-ended (end=None -> "now"), so a single stale connect event
    # blanketed every recording made since as "recorded at home" and the
    # poller skipped real game footage forever. The camera is plugged in at
    # home for at most a few hours before it goes to a field, so we bound the
    # open session to this horizon instead of letting it run to now.
    OPEN_CONNECTED_SESSION_HORIZON_HOURS = 12

    def get_connected_timeframes(self) -> list[tuple[datetime, datetime | None]]:
        timeframes = []
        start_time = None

        parsed_events = []
        for event in self._connection_events:
            dt = datetime.fromisoformat(event["event_datetime"])
            if dt.tzinfo is None:
                dt = pytz.utc.localize(dt)
            parsed_events.append((dt, event["event_type"]))

        sorted_events = sorted(parsed_events, key=lambda x: x[0])

        for event_time, event_type in sorted_events:
            if event_type == "connected":
                if start_time is None:
                    start_time = event_time
            else:
                if start_time is not None:
                    timeframes.append((start_time, event_time))
                    start_time = None

        if start_time is not None:
            # Open-ended session: never let it stretch to "now" and blanket
            # historical recordings as home footage. Bound it to a short
            # horizon past its start. If that horizon is already in the past
            # the session is treated as closed at the horizon; only a session
            # whose horizon is still in the future is reported as ongoing
            # (end=None) so genuinely-current home recordings are still
            # filtered.
            from datetime import timedelta

            horizon = start_time + timedelta(
                hours=self.OPEN_CONNECTED_SESSION_HORIZON_HOURS
            )
            now = datetime.now(pytz.utc)
            if horizon <= now:
                timeframes.append((start_time, horizon))
            else:
                timeframes.append((start_time, None))

        return timeframes

    # ── HTTP logging (same pattern as Dahua) ──────────────────────────

    async def _log_http_call(
        self,
        name: str,
        request: httpx.Request,
        response: httpx.Response = None,
        error: Exception = None,
        stream_response: bool = False,
    ):
        if os.environ.get("LOG_LEVEL", "").lower() != "debug":
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        req_filename = os.path.join(self._log_dir, f"{timestamp}_{name}_request.log")
        async with aiofiles.open(req_filename, "w") as f:
            await f.write(f"URL: {request.method} {request.url}\n")
            await f.write("Headers:\n")
            for key, value in request.headers.items():
                await f.write(f"  {key}: {value}\n")
            if request.content:
                await f.write("\nBody:\n")
                await f.write(
                    redact_passwords(request.content.decode("utf-8", errors="ignore"))
                )

        res_filename = os.path.join(self._log_dir, f"{timestamp}_{name}_response.log")
        async with aiofiles.open(res_filename, "w") as f:
            if response:
                await f.write(f"Status Code: {response.status_code}\n")
                await f.write("Headers:\n")
                for key, value in response.headers.items():
                    await f.write(f"  {key}: {value}\n")
                await f.write("\nBody:\n")
                if stream_response:
                    await f.write("[Streamed content not logged]")
                else:
                    await f.write(response.text)
            elif error:
                await f.write(f"Error: {type(error).__name__}\n")
                await f.write(str(error))

    # ── Client helper ─────────────────────────────────────────────────

    def _get_client(self) -> tuple[httpx.AsyncClient, bool]:
        """Return (client, should_close) tuple."""
        if self._client:
            return self._client, False
        return httpx.AsyncClient(timeout=CAMERA_HTTP_TIMEOUT), True

    # ── Camera interface implementation ───────────────────────────────

    async def check_availability(self) -> bool:
        try:
            client, close_client = self._get_client()
            try:
                data = await self._api_call(
                    client,
                    "GetDevInfo",
                    {"DevInfo": {"channel": self.channel}},
                    log_name="check_availability",
                )
                available = data is not None and data[0].get("code") == 0

                if available and not self._is_connected:
                    self._is_connected = True
                    self._record_connection_event(
                        "connected", "Successfully connected to camera."
                    )
                elif not available and self._is_connected:
                    self._is_connected = False
                    self._record_connection_event(
                        "disconnected", "Camera became unavailable."
                    )

                return available
            except httpx.ConnectError as e:
                logger.info(f"Unable to connect to camera at {self.device_ip}: {e}")
                if self._is_connected:
                    self._is_connected = False
                    self._record_connection_event("disconnected", str(e))
                return False
            except httpx.RequestError as e:
                logger.info(f"Request to camera at {self.device_ip} failed")
                if self._is_connected:
                    self._is_connected = False
                    self._record_connection_event("disconnected", str(e))
                return False
            finally:
                if close_client:
                    await client.aclose()
        except Exception as e:
            logger.error(f"Error checking camera availability: {e}", exc_info=True)
            if self._is_connected:
                self._is_connected = False
                self._record_connection_event("disconnected", str(e))
            return False

    async def get_clock(self) -> datetime | None:
        """What the camera's own clock says now, or None if it can't be read."""
        client, close_client = self._get_client()
        try:
            data = await self._api_call(client, "GetTime", {}, log_name="get_clock")
            if not data or data[0].get("code") != 0:
                return None
            now = data[0]["value"]["Time"]
            return datetime(
                *(int(now[k]) for k in ("year", "mon", "day", "hour", "min", "sec"))
            )
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as e:
            logger.warning(f"Could not read the camera's clock: {e}")
            return None
        finally:
            if close_client:
                await client.aclose()

    async def get_file_list(
        self, start_time: datetime, end_time: datetime
    ) -> list[dict[str, Any]]:
        try:
            client, close_client = self._get_client()
            try:
                data = await self._api_call(
                    client,
                    "Search",
                    {
                        "Search": {
                            "channel": self.channel,
                            "onlyStatus": 0,
                            "streamType": "main",
                            "StartTime": self._datetime_to_reolink(start_time),
                            "EndTime": self._datetime_to_reolink(end_time),
                        }
                    },
                    action=1,
                    log_name="get_file_list",
                )

                if data is None:
                    return []

                resp = data[0]
                if resp.get("code") != 0:
                    logger.error(f"Search failed: {resp.get('error', 'unknown error')}")
                    return []

                search_result = resp.get("value", {}).get("SearchResult", {})
                status_bitmap = search_result.get("Status")
                # Reolink's Search response shape varies with the query range:
                #   - same-day:               Status: list(1)  +  File: full
                #   - cross-day same-month:   Status: list(1)  +  File: []
                #   - cross-MONTH:            Status: list(2+) +  File: 1 file (start day only)
                # The cross-month variant silently drops every file outside
                # the start day, so an HWM that lands on a month-end day
                # never advances past the boundary. Route every multi-day
                # query through the day-by-day helper, which iterates the
                # bitmap and issues a per-day Search for each active day.
                if (
                    start_time.date() != end_time.date()
                    and isinstance(status_bitmap, list)
                    and status_bitmap
                ):
                    return await self._search_by_active_days(
                        client, status_bitmap, start_time, end_time
                    )

                return self._parse_file_list(search_result.get("File", []))
            except (httpx.RequestError, httpx.HTTPStatusError) as e:
                logger.error(f"Failed to get file list from camera: {e}")
                return []
            finally:
                if close_client:
                    await client.aclose()
        except Exception as e:
            logger.error(f"Error getting file list: {e}")
            return []

    async def get_file_size(self, file_path: str) -> int:
        """Get file size from search metadata or HTTP HEAD.

        Prefers the 'size' field from get_file_list() search results (available
        in the SearchResult).  Falls back to an HTTP HEAD request.
        """
        # Try cached search metadata first (populated by get_file_list)
        size = self._file_sizes.get(file_path, 0)
        if size > 0:
            return size

        # Fallback: HTTP HEAD (broken on some firmware, may return 0)
        try:
            client, close_client = self._get_client()
            try:
                if not await self._ensure_token(client):
                    return 0
                url = (
                    f"http://{self.device_ip}/cgi-bin/api.cgi"
                    f"?cmd=Download&source={file_path}"
                    f"&output={file_path}&token={self._token}"
                )
                response = await client.head(url)
                await self._log_http_call("get_file_size", response.request, response)
                if response.status_code == 200:
                    return int(response.headers.get("content-length", 0))
                return 0
            finally:
                if close_client:
                    await client.aclose()
        except Exception as e:
            logger.error(f"Error getting file size: {e}")
            return 0

    async def download_file(self, file_path: str, local_path: str) -> bool:
        """Download a recording via Baichuan protocol (port 9000).

        The Reolink HTTP Download API is broken on some firmware versions.
        This uses the native Baichuan binary protocol to stream the recording
        to disk, then remuxes to MP4 via PyAV.
        """
        self.last_download_error = None
        try:
            os.makedirs(os.path.dirname(local_path), exist_ok=True)

            dir_name = os.path.basename(os.path.dirname(local_path))
            file_name = os.path.basename(local_path)
            file_size = await self.get_file_size(file_path)

            if file_size > 0:
                self.logger.info(
                    f"Downloading {file_name} to '{dir_name}' "
                    f"({file_size / 1024 / 1024:.1f}MB)"
                )
            else:
                self.logger.info(f"Downloading {file_name} to '{dir_name}'")

            def _progress(bytes_written, elapsed):
                if file_size > 0:
                    pct = bytes_written / file_size * 100
                    speed = bytes_written / elapsed if elapsed > 0 else 0
                    self.logger.info(
                        f"Downloading {file_name}: {pct:.0f}% "
                        f"({bytes_written / 1024 / 1024:.1f}MB) "
                        f"@ {speed / 1024 / 1024:.1f}MB/s"
                    )

            # Extract hostname without port (device_ip may be "host:port")
            baichuan_host = self.device_ip.split(":")[0]

            with collect_failure_notes() as notes:
                success = await download_and_mux(
                    host=baichuan_host,
                    port=self.config.baichuan_port,
                    username=self.username,
                    password=self.password,
                    file_path=file_path,
                    output_mp4=local_path,
                    channel=self.channel,
                    on_progress=_progress,
                    http_port=self.config.http_port,
                    download_protocol=self.config.download_protocol,
                )

            if success:
                self.logger.info(f"Download complete: {os.path.basename(file_path)}")
            else:
                # None when no path left a note; DownloadProcessor says so.
                self.last_download_error = summarize_failure_notes(notes)
                self.logger.error(
                    f"Download failed: {os.path.basename(file_path)}"
                    f" ({self.last_download_error or 'no reason given'})"
                )
                if os.path.exists(local_path):
                    try:
                        os.remove(local_path)
                    except OSError:
                        pass
            return success

        except Exception as e:
            self.logger.error(f"Error downloading {file_path}: {e}")
            self.last_download_error = describe_download_error(e)
            if os.path.exists(local_path):
                try:
                    os.remove(local_path)
                    self.logger.info(f"Removed partial download: {local_path}")
                except Exception as cleanup_err:
                    self.logger.error(
                        f"Failed to remove partial download {local_path}: {cleanup_err}"
                    )
            return False

    async def stop_recording(self) -> bool:
        """Disable recording via the SetRecV20 master enable switch."""
        return await self._set_recording_enabled(False)

    async def start_recording(self) -> bool:
        """Enable recording via the SetRecV20 master enable switch."""
        return await self._set_recording_enabled(True)

    async def _set_recording_enabled(self, enabled: bool) -> bool:
        """Toggle the RecV20 master enable switch. Does not touch schedules."""
        try:
            client, close_client = self._get_client()
            try:
                data = await self._api_call(
                    client,
                    "SetRecV20",
                    {
                        "Rec": {
                            "channel": self.channel,
                            "enable": 1 if enabled else 0,
                        }
                    },
                    log_name="set_recording_enabled",
                )
                return data is not None and data[0].get("code") == 0
            finally:
                if close_client:
                    await client.aclose()
        except Exception as e:
            logger.error(f"Error setting recording enabled={enabled}: {e}")
            return False

    async def delete_files(self, file_paths: list[str]) -> int:
        """Delete recording files from the camera.

        Most Reolink models (including Duo 3 PoE) do not support
        programmatic file deletion via the HTTP API. The Remove command
        returns "not support". Only a handful of newer models (Atlas,
        Elite Floodlight WiFi, Home Hub) support deletion via the
        mobile app. Recordings auto-overwrite when the SD card fills.
        """
        if not file_paths:
            return 0
        logger.info(
            f"Reolink cameras do not support file deletion via API. "
            f"{len(file_paths)} file(s) will remain on the SD card "
            f"until overwritten."
        )
        return 0

    async def get_recording_status(self) -> bool:
        """Check if recording is enabled via the GetRecV20 master switch.

        Returns True if enable=1, False otherwise.
        """
        try:
            client, close_client = self._get_client()
            try:
                data = await self._api_call(
                    client,
                    "GetRecV20",
                    {"channel": self.channel},
                    log_name="get_recording_status",
                )
                if data is None or data[0].get("code") != 0:
                    return False
                rec_info = data[0].get("value", {}).get("Rec", {})
                return rec_info.get("enable", 0) == 1
            finally:
                if close_client:
                    await client.aclose()
        except Exception as e:
            logger.error(f"Error getting recording status: {e}")
            return False

    async def get_device_info(self) -> DeviceInfo:
        try:
            client, close_client = self._get_client()
            try:
                data = await self._api_call(
                    client,
                    "GetDevInfo",
                    {"DevInfo": {"channel": self.channel}},
                    log_name="get_device_info",
                )
                if data is not None and data[0].get("code") == 0:
                    info = data[0]["value"]["DevInfo"]
                    mac = info.get("mac", "") or await self._local_link_mac(client)
                    return DeviceInfo(
                        device_name=info.get("name", ""),
                        device_type=info.get("type", ""),
                        firmware_version=info.get("firmVer", ""),
                        serial_number=info.get("serial", ""),
                        ip_address=self.device_ip,
                        mac_address=mac,
                        model=info.get("model", ""),
                        manufacturer="Reolink",
                    )
                return DeviceInfo(
                    device_name="",
                    device_type="",
                    firmware_version="",
                    serial_number="",
                    ip_address=self.device_ip,
                    mac_address="",
                    model="",
                    manufacturer="Reolink",
                )
            finally:
                if close_client:
                    await client.aclose()
        except Exception as e:
            logger.error(f"Error getting device info: {e}")
            return DeviceInfo(
                device_name="",
                device_type="",
                firmware_version="",
                serial_number="",
                ip_address=self.device_ip,
                mac_address="",
                model="",
                manufacturer="Reolink",
            )

    async def _local_link_mac(self, client) -> str:
        """The MAC from GetLocalLink, or "" when it can't be read.

        Some models (the Duo 3 PoE, read 2026-11-28) put no ``mac`` in
        GetDevInfo; GetLocalLink carries it and a guest account can read it.
        """
        # Never raises: a failure here must not cost the serial GetDevInfo
        # already returned, whatever shape the reply takes.
        try:
            data = await self._api_call(
                client, "GetLocalLink", {}, log_name="get_device_info_mac"
            )
            if not data or data[0].get("code") != 0:
                return ""
            mac = data[0]["value"]["LocalLink"].get("mac")
        except Exception as e:  # noqa: BLE001 -- the serial still identifies it
            logger.debug("Could not read the MAC from GetLocalLink: %s", e)
            return ""
        return mac if isinstance(mac, str) else ""

    @property
    def connection_events(self) -> list[tuple[datetime, str]]:
        return []

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    # ── Configuration push ──────────────────────────────────────────

    @staticmethod
    def _get_reolink_tz_offset() -> int | None:
        """Get Reolink timezone offset from the local system clock.

        Reolink uses positive values for west of UTC (inverted sign):
        US Eastern (UTC-5) = 18000, US Central (UTC-6) = 21600, etc. It is the
        STANDARD offset: daylight saving is the camera's separate Dst setting,
        so folding the current DST shift in here put the camera an hour out
        for half the year.
        """
        from .reolink_setup import local_time_rules, reolink_time_zone

        try:
            return reolink_time_zone(local_time_rules()[0])
        except Exception:
            return None

    async def get_current_settings(self) -> list[ConfigResult]:
        results: list[ConfigResult] = []
        client, close_client = self._get_client()
        try:
            # Recording
            data = await self._api_call(
                client,
                "GetRecV20",
                {"channel": self.channel},
                log_name="get_settings_rec",
            )
            if data and data[0].get("code") == 0:
                rec = data[0].get("value", {}).get("Rec", {})
                enabled = rec.get("enable", 0) == 1
                timing = rec.get("schedule", {}).get("table", {}).get("TIMING", "")
                all_on = timing == "1" * 168
                if enabled and all_on:
                    rec_str = "Always on (24/7)"
                elif enabled:
                    rec_str = "Enabled (partial schedule)"
                else:
                    rec_str = "Disabled"
                results.append(
                    ConfigResult(
                        setting="recording",
                        success=True,
                        current_value=rec_str,
                        applied_value="",
                        error="",
                    )
                )
            else:
                results.append(
                    ConfigResult(
                        setting="recording",
                        success=False,
                        current_value="Unknown",
                        applied_value="",
                        error="Failed to read GetRecV20",
                    )
                )

            # NTP
            data = await self._api_call(
                client,
                "GetNtp",
                {},
                log_name="get_settings_ntp",
            )
            if data and data[0].get("code") == 0:
                ntp = data[0].get("value", {}).get("Ntp", {})
                enabled = ntp.get("enable", 0) == 1
                server = ntp.get("server", "")
                ntp_str = f"{'Enabled' if enabled else 'Disabled'}"
                if server:
                    ntp_str += f", server={server}"
                results.append(
                    ConfigResult(
                        setting="ntp",
                        success=True,
                        current_value=ntp_str,
                        applied_value="",
                        error="",
                    )
                )
            else:
                results.append(
                    ConfigResult(
                        setting="ntp",
                        success=False,
                        current_value="Unknown",
                        applied_value="",
                        error="Failed to read GetNtp",
                    )
                )

            # Encoding
            data = await self._api_call(
                client,
                "GetEnc",
                {"channel": self.channel},
                action=1,
                log_name="get_settings_enc",
            )
            if data and data[0].get("code") == 0:
                enc = data[0].get("value", {}).get("Enc", {})
                main = enc.get("mainStream", {})
                codec = main.get("vType", "?")
                bitrate = main.get("bitRate", "?")
                fps = main.get("frameRate", "?")
                size = main.get("size", "?")
                gop = main.get("gop", "?")
                profile = main.get("profile", "?")
                results.append(
                    ConfigResult(
                        setting="encoding",
                        success=True,
                        current_value=(
                            f"{codec} {size} {bitrate}kbps {fps}fps GOP={gop} {profile}"
                        ),
                        applied_value="",
                        error="",
                    )
                )
            else:
                results.append(
                    ConfigResult(
                        setting="encoding",
                        success=False,
                        current_value="Unknown",
                        applied_value="",
                        error="Failed to read GetEnc",
                    )
                )
            # DST
            data = await self._api_call(
                client,
                "GetTime",
                {},
                log_name="get_settings_time",
            )
            if data and data[0].get("code") == 0:
                dst = data[0].get("value", {}).get("Dst", {})
                dst_enabled = dst.get("enable", 0) == 1
                results.append(
                    ConfigResult(
                        setting="dst",
                        success=True,
                        current_value="Enabled" if dst_enabled else "Disabled",
                        applied_value="",
                        error="",
                    )
                )
            else:
                results.append(
                    ConfigResult(
                        setting="dst",
                        success=False,
                        current_value="Unknown",
                        applied_value="",
                        error="Failed to read GetTime",
                    )
                )

            # Network
            data = await self._api_call(
                client,
                "GetLocalLink",
                {},
                log_name="get_settings_net",
            )
            if data and data[0].get("code") == 0:
                link = data[0].get("value", {}).get("LocalLink", {})
                net_type = link.get("type", "?")
                ip = link.get("static", {}).get("ip", "?")
                net_str = "DHCP" if net_type == "DHCP" else f"Static ({ip})"
                results.append(
                    ConfigResult(
                        setting="network",
                        success=True,
                        current_value=net_str,
                        applied_value="",
                        error="",
                    )
                )
            else:
                results.append(
                    ConfigResult(
                        setting="network",
                        success=False,
                        current_value="Unknown",
                        applied_value="",
                        error="Failed to read GetLocalLink",
                    )
                )

            # Image quality (WDR + color profile)
            isp = await self._api_call(
                client,
                "GetIsp",
                {"channel": self.channel},
                action=1,
                log_name="get_settings_isp",
            )
            image = await self._api_call(
                client,
                "GetImage",
                {"channel": self.channel},
                action=1,
                log_name="get_settings_image",
            )
            if isp and isp[0].get("code") == 0 and image and image[0].get("code") == 0:
                i = isp[0].get("value", {}).get("Isp", {})
                m = image[0].get("value", {}).get("Image", {})
                wdr = "on" if i.get("backLight") == "DynamicRangeControl" else "off"
                results.append(
                    ConfigResult(
                        setting="image",
                        success=True,
                        current_value=(
                            f"WDR {wdr}, sat={m.get('saturation', '?')} "
                            f"contrast={m.get('contrast', '?')} "
                            f"bright={m.get('bright', '?')} nr3d={i.get('nr3d', '?')}"
                        ),
                        applied_value="",
                        error="",
                    )
                )
            else:
                results.append(
                    ConfigResult(
                        setting="image",
                        success=False,
                        current_value="Unknown",
                        applied_value="",
                        error="Failed to read GetIsp/GetImage",
                    )
                )
        finally:
            if close_client:
                await client.aclose()

        return results

    async def detect_firmware(self) -> ReolinkFirmware:
        """Whether this camera runs stock or custom firmware.

        The build manifest first (no login); without one, the main-stream
        bitrate list from ``GetEnc`` (logs in: call :meth:`close` afterwards
        so the session is ended).
        """
        client, close_client = self._get_client()
        try:
            manifest = await fetch_build_manifest(self.device_ip, client)
            if manifest and {"pak", "variant", "build"} & manifest.keys():
                return ReolinkFirmware("custom", manifest, "manifest")
            try:
                data = await self._api_call(
                    client,
                    "GetEnc",
                    {"channel": self.channel},
                    action=1,
                    log_name="detect_firmware_get_enc",
                )
            except httpx.HTTPError as e:
                return ReolinkFirmware("unknown", {}, f"camera not reachable: {e}")
            rates = (
                listed_main_bitrates(data[0])
                if data and data[0].get("code") == 0
                else []
            )
            kind = firmware_from_bitrates(rates)
            if kind != "unknown":
                return ReolinkFirmware(kind, {}, "bitrate list")
            why = (
                "no answer for the build manifest"
                if manifest is None
                else "no build manifest and no bitrate list"
            )
            return ReolinkFirmware("unknown", {}, why)
        finally:
            if close_client:
                await client.aclose()

    async def apply_optimal_settings(self, timezone: str = "") -> list[ConfigResult]:
        results: list[ConfigResult] = []
        client, close_client = self._get_client()
        try:
            # 1. Recording: enable + continuous TIMING schedule
            data = await self._api_call(
                client,
                "SetRecV20",
                {
                    "Rec": {
                        "channel": self.channel,
                        "enable": 1,
                        "schedule": {
                            "channel": self.channel,
                            "table": {"TIMING": "1" * 168},
                        },
                    }
                },
                log_name="apply_settings_rec",
            )
            why = self._refusal("SetRecV20", data)
            results.append(
                ConfigResult(
                    setting="recording",
                    success=not why,
                    current_value="",
                    applied_value="Always on (24/7)",
                    error=f"SetRecV20 {why}" if why else "",
                )
            )

            # 2. NTP + timezone
            data = await self._api_call(
                client,
                "SetNtp",
                {
                    "Ntp": {
                        "enable": 1,
                        "server": "pool.ntp.org",
                        "port": 123,
                        "interval": 1440,
                    }
                },
                log_name="apply_settings_ntp",
            )
            errors = []
            why = self._refusal("SetNtp", data)
            if why:
                errors.append(f"SetNtp {why}")

            # Set timezone via SetTime (auto-detect from system clock)
            tz_note = ""
            tz_offset = self._get_reolink_tz_offset()
            if tz_offset is not None:
                data = await self._api_call(
                    client,
                    "SetTime",
                    {"Time": {"timeZone": tz_offset}},
                    log_name="apply_settings_tz",
                )
                why = self._refusal("SetTime", data)
                if why:
                    errors.append(f"SetTime {why}")
                tz_note = f", tz offset={tz_offset}s"

            results.append(
                ConfigResult(
                    setting="ntp",
                    success=not errors,
                    current_value="",
                    applied_value=f"Enabled, pool.ntp.org{tz_note}",
                    error="; ".join(errors),
                )
            )

            # 3. Encoding: read-modify-write for optimal soccer recording
            # Target: 20fps, the highest bitrate the camera lists (GetEnc's
            # range, read with action=1), gop=OPTIMAL_MAIN_GOP s, High
            # profile. All of it goes in ONE SetEnc, and the camera refuses the
            # whole call if any field is out of range, so a refusal is reported
            # with the camera's own reason rather than read as applied.
            data = await self._api_call(
                client,
                "GetEnc",
                {"channel": self.channel},
                action=1,
                log_name="apply_settings_get_enc",
            )
            if data and data[0].get("code") == 0:
                enc = data[0]["value"]["Enc"]
                main = enc.get("mainStream", {})
                changes = []
                current_bitrate = main.get("bitRate", 0)
                current_fps = main.get("frameRate", 0)
                current_gop = main.get("gop", 0)
                current_profile = main.get("profile", "")

                if current_fps < 20:
                    main["frameRate"] = 20
                    changes.append(f"FPS {current_fps}->20")
                offered = listed_main_bitrates(data[0])
                notes = []
                if not offered:
                    notes.append("camera lists no bitrates; bitrate left unchanged")
                else:
                    best = max(offered)
                    if current_bitrate != best:
                        main["bitRate"] = best
                        changes.append(f"bitrate {current_bitrate}->{best}kbps")
                    if best < MIN_GOOD_MAIN_BITRATE:
                        notes.append(
                            f"camera's highest bitrate {best}kbps is below "
                            f"{MIN_GOOD_MAIN_BITRATE}kbps"
                        )
                if current_gop != OPTIMAL_MAIN_GOP:
                    main["gop"] = OPTIMAL_MAIN_GOP
                    changes.append(f"GOP {current_gop}->{OPTIMAL_MAIN_GOP}s")
                if current_profile != "High":
                    main["profile"] = "High"
                    changes.append(f"profile {current_profile}->High")

                if changes:
                    data = await self._api_call(
                        client,
                        "SetEnc",
                        {"Enc": enc},
                        log_name="apply_settings_set_enc",
                    )
                    why = self._refusal("SetEnc", data)
                    results.append(
                        ConfigResult(
                            setting="encoding",
                            success=not why,
                            current_value="",
                            # On a refusal nothing changed: report what was
                            # attempted, never as applied.
                            applied_value=""
                            if why
                            else "; ".join([", ".join(changes), *notes]),
                            error=(
                                f"SetEnc {why}; nothing changed (attempted: "
                                f"{', '.join(changes)})"
                                if why
                                else ""
                            ),
                        )
                    )
                else:
                    results.append(
                        ConfigResult(
                            setting="encoding",
                            success=True,
                            current_value="",
                            applied_value="; ".join(["No changes needed", *notes]),
                            error="",
                        )
                    )
            else:
                results.append(
                    ConfigResult(
                        setting="encoding",
                        success=False,
                        current_value="",
                        applied_value="",
                        error="Failed to read current encoding",
                    )
                )

            # 4. DST: US rules (2nd Sunday March 2AM -> 1st Sunday Nov 2AM)
            # Read current time settings first, then merge DST fields
            data = await self._api_call(
                client,
                "GetTime",
                {},
                log_name="apply_settings_get_time",
            )
            time_param: dict = {}
            if data and data[0].get("code") == 0:
                time_param = data[0].get("value", {})

            # This computer's own zone rules, not hard-coded US ones.
            from .reolink_setup import local_time_rules

            dst_rule = local_time_rules()[1]
            time_param["Dst"] = {"enable": 1, **dst_rule} if dst_rule else {"enable": 0}
            data = await self._api_call(
                client,
                "SetTime",
                time_param,
                log_name="apply_settings_dst",
            )
            why = self._refusal("SetTime", data)
            results.append(
                ConfigResult(
                    setting="dst",
                    success=not why,
                    current_value="",
                    applied_value="Daylight saving from this computer's time zone",
                    error=f"SetTime DST {why}" if why else "",
                )
            )

            # 5. Static IP: lock the current IP so it doesn't change
            data = await self._api_call(
                client,
                "GetLocalLink",
                {},
                log_name="apply_settings_get_net",
            )
            if data and data[0].get("code") == 0:
                link = data[0].get("value", {}).get("LocalLink", {})
                current_type = link.get("type", "DHCP")
                if current_type == "DHCP":
                    # Switch to static with current IP
                    ip_parts = self.device_ip.split(":")[0]
                    static = link.get("static", {})
                    static["ip"] = ip_parts
                    link["type"] = "Static"
                    link["dns"]["auto"] = 0
                    if not link["dns"].get("dns1"):
                        link["dns"]["dns1"] = "8.8.8.8"
                        link["dns"]["dns2"] = "8.8.4.4"
                    data = await self._api_call(
                        client,
                        "SetLocalLink",
                        {"LocalLink": link},
                        log_name="apply_settings_set_net",
                    )
                    why = self._refusal("SetLocalLink", data)
                    results.append(
                        ConfigResult(
                            setting="network",
                            success=not why,
                            current_value="DHCP",
                            applied_value=f"Static IP {ip_parts}",
                            error=f"SetLocalLink {why}" if why else "",
                        )
                    )
                else:
                    results.append(
                        ConfigResult(
                            setting="network",
                            success=True,
                            current_value="Static",
                            applied_value="Already static",
                            error="",
                        )
                    )
            else:
                results.append(
                    ConfigResult(
                        setting="network",
                        success=False,
                        current_value="Unknown",
                        applied_value="",
                        error="Failed to read network config",
                    )
                )

            # 6. Image quality: WDR + outdoor color profile (read-modify-write).
            # Tuned + measured (see OUTDOOR_ISP/OUTDOOR_IMAGE and DECISIONS.md).
            image_errors = []
            data = await self._api_call(
                client,
                "GetIsp",
                {"channel": self.channel},
                action=1,
                log_name="apply_settings_get_isp",
            )
            if data and data[0].get("code") == 0:
                isp = data[0]["value"]["Isp"]
                isp.update(OUTDOOR_ISP)
                data = await self._api_call(
                    client, "SetIsp", {"Isp": isp}, log_name="apply_settings_set_isp"
                )
                why = self._refusal("SetIsp", data)
                if why:
                    image_errors.append(f"SetIsp {why}")
            else:
                image_errors.append("Failed to read current ISP settings")
            data = await self._api_call(
                client,
                "GetImage",
                {"channel": self.channel},
                action=1,
                log_name="apply_settings_get_image",
            )
            if data and data[0].get("code") == 0:
                image = data[0]["value"]["Image"]
                image.update(OUTDOOR_IMAGE)
                data = await self._api_call(
                    client,
                    "SetImage",
                    {"Image": image},
                    log_name="apply_settings_set_image",
                )
                why = self._refusal("SetImage", data)
                if why:
                    image_errors.append(f"SetImage {why}")
            else:
                image_errors.append("Failed to read current image settings")
            results.append(
                ConfigResult(
                    setting="image",
                    success=not image_errors,
                    current_value="",
                    applied_value=(
                        f"WDR on, color profile (sat{OUTDOOR_IMAGE['saturation']}/"
                        f"con{OUTDOOR_IMAGE['contrast']}/bri{OUTDOOR_IMAGE['bright']}/"
                        f"sharpen{OUTDOOR_IMAGE['sharpen']})"
                    ),
                    error="; ".join(image_errors),
                )
            )
        finally:
            if close_client:
                await client.aclose()

        return results

    async def change_camera_password(
        self, current_password: str, new_password: str
    ) -> bool:
        try:
            client, close_client = self._get_client()
            try:
                data = await self._api_call(
                    client,
                    "ModifyUser",
                    {"User": {"userName": self.username, "password": new_password}},
                    log_name="change_password",
                )
                if data is not None and data[0].get("code") == 0:
                    self.password = new_password
                    # Invalidate token so next call re-authenticates with new password
                    self._token = None
                    self._token_expiry = 0
                    return True
                return False
            finally:
                if close_client:
                    await client.aclose()
        except Exception as e:
            logger.error(f"Error changing password: {e}")
            return False

    async def read_settings(self) -> dict[str, dict[str, Any]]:
        client, close_client = self._get_client()
        blocks = {}
        try:
            for cmd, name in SETTINGS_BLOCKS.items():
                data = await self._api_call(
                    client, cmd, {"channel": self.channel}, action=1
                )
                if not data:
                    raise ConnectionError(f"no reply to {cmd}")
                value = data[0].get("value") or {}
                if data[0].get("code") == 0 and name in value:
                    blocks[name] = value[name]
        finally:
            if close_client:
                await client.aclose()
        return blocks

    async def match_sound(self) -> SoundOutcome:
        from .reolink_setup import match_sound

        return await match_sound(self)

    async def close(self):
        logger.info("Closing ReolinkCamera resources")
        if self._token:
            client, close_client = self._get_client()
            try:
                await self._logout(client)
            finally:
                if close_client:
                    await client.aclose()
        if self._client:
            try:
                await self._client.aclose()
                logger.info("Closed HTTP client")
            except Exception as e:
                logger.error(f"Error closing HTTP client: {e}")


# Register with the camera registry
register_camera("reolink", ReolinkCamera)
