import configparser
import copy
import json
import logging
import os
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import google.oauth2.credentials
import httplib2
from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

from video_grouper.models import MatchInfo

logger = logging.getLogger(__name__)


class YouTubeQuotaError(Exception):
    """Raised when YouTube API quota is exceeded. Should not be retried immediately."""

    pass


class UploadSessionUnknownError(Exception):
    """Whether an earlier upload finished couldn't be learned: a saved session's state, or the
    channel's uploads (network, auth, an unexpected answer). It may have finished: nothing is
    uploaded until it can be checked. ``retry_after``: seconds YouTube asked to wait, if any."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class UploadAbortedError(Exception):
    """Raised by an ``on_progress`` callback to stop an upload between chunks (the caller no
    longer holds the work it uploads for). The session stays resumable. ``conflict``: the
    caller was told it lost the work; otherwise it couldn't confirm it still holds it."""

    def __init__(self, message: str, *, conflict: bool):
        super().__init__(message)
        self.conflict = conflict


# Reels are uploaded in chunks of at most this size, so the caller can check it still holds
# the reel between chunks; a 50 MiB chunk over a slow line could outlast the reel's lease.
SMALL_UPLOAD_CHUNK = 8 * 1024 * 1024
# Resumable chunks must be a multiple of this (Google's resumable upload protocol).
CHUNK_UNIT = 256 * 1024
# A Retry-After on a chunk up to this long is waited out in place; a longer one stops the upload
# (the session is resumed later, no sooner than asked).
INLINE_RETRY_WAIT_SECONDS = 30.0
# Pages of the uploads playlist (50 uploads, 2 quota units each) one search for an earlier
# upload may read across its scans: 2,000 units, a fifth of the default daily quota, so a
# search always finishes within a day's quota (a search that needed more would stop at the
# quota every day and never get further).
SCAN_PAGE_BUDGET = 1000
# The first adaptive chunk, sent before the line's speed is known.
FIRST_ADAPTIVE_CHUNK = 4 * CHUNK_UNIT


def adaptive_chunk(bytes_per_second: float, target_seconds: float, ceiling: int) -> int:
    """The chunk size that takes about ``target_seconds`` at the measured rate: a multiple of
    CHUNK_UNIT, at least one unit and at most ``ceiling``."""
    units = int(max(bytes_per_second, 0.0) * target_seconds) // CHUNK_UNIT
    return max(CHUNK_UNIT, min(ceiling, units * CHUNK_UNIT))


def _retry_after(resp) -> float | None:
    """Seconds a Retry-After header asks to wait: a number, or an HTTP date."""
    value = resp.get("retry-after") if hasattr(resp, "get") else None
    if value is None:
        return None
    try:
        return max(float(value), 0.0)
    except (TypeError, ValueError):
        pass
    try:
        from email.utils import parsedate_to_datetime

        when = parsedate_to_datetime(str(value))
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        return max((when - datetime.now(UTC)).total_seconds(), 0.0)
    except (TypeError, ValueError, IndexError):
        return None


QUOTA_REASONS = (
    "uploadLimitExceeded",
    "quotaExceeded",
    "rateLimitExceeded",
    "dailyLimitExceeded",
)


def _quota_reason(exc: BaseException) -> str:
    """The YouTube quota reason an HttpError carries ("" if it isn't one)."""
    resp = getattr(exc, "resp", None)
    status = getattr(resp, "status", None)
    if status not in (400, 403, 429):
        return ""
    try:
        detail = json.loads(getattr(exc, "content", b"") or b"{}")
        errors = detail.get("error", {}).get("errors", [])
        reason = errors[0].get("reason", "") if errors else ""
    except Exception:
        reason = ""
    if not reason and status == 429:
        reason = "rateLimitExceeded"
    return reason if reason in QUOTA_REASONS else ""


def seconds_to_quota_reset(now: datetime | None = None) -> float:
    """Until YouTube's daily quota resets (midnight Pacific time), plus a minute."""
    from zoneinfo import ZoneInfo

    pacific = (now or datetime.now(UTC)).astimezone(ZoneInfo("America/Los_Angeles"))
    midnight = (pacific + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    # In UTC: within one zone Python subtracts wall-clock times, an hour off across a DST change.
    return (midnight.astimezone(UTC) - pacific.astimezone(UTC)).total_seconds() + 60


class _SessionNotingHttp:
    """Wraps the request's http for an upload.

    ``on_session``: the resumable session's URI is handed to it the moment YouTube opens it,
    before the first byte of video is sent. googleapiclient opens the session and sends the
    first chunk in one ``next_chunk`` call, and a reel fits in one chunk, so without this the
    URI is only known once YouTube already has the video. One that raises stops the upload
    before anything is sent.

    ``before_put``: called right before EVERY request on the session (each chunk, a chunk sent
    again after YouTube kept none of it, a status query googleapiclient makes after an error),
    for a new session or a resumed one. It may raise (UploadAbortedError) and that request
    isn't sent. Below this wrapper no PUT is sent twice: the transport under it
    (``_without_auth_replay``) doesn't re-send after a 401, and sends each PUT once. Other
    methods (the POST that opens a session) keep httplib2's own retry: a repeated POST only
    opens a session that is never used."""

    def __init__(
        self,
        http,
        on_session: Callable[[str], None] | None,
        before_put: Callable[[], None] | None = None,
        file_size: int | None = None,
    ):
        self._http = http
        self._on_session = on_session
        self._before_put = before_put
        self._file_size = file_size
        self._noted = False
        # Seconds YouTube asked to wait (Retry-After on a 308), for the upload loop to honour.
        self.retry_after: float | None = None

    def request(self, uri, method="GET", body=None, headers=None, **kwargs):
        _refresh_if_expiring(self._http)
        if method == "PUT" and self._before_put is not None:
            self._before_put()
        resp, content = self._http.request(
            uri, method=method, body=body, headers=headers, **kwargs
        )
        if method == "PUT" and getattr(resp, "status", None) == 308:
            self._check_308(resp)
        if (
            self._on_session is not None
            and not self._noted
            and method == "POST"
            and getattr(resp, "status", None) == 200
            and "location" in resp
        ):
            self._on_session(resp["location"])
            self._noted = True
        return resp, content

    def _check_308(self, resp) -> None:
        """A live "308 Resume Incomplete": an offset covering the whole file can't be right
        (YouTube would have answered with the video), so nothing more is sent and the session
        is probed later; a Retry-After is kept for the loop to wait out."""
        import re as _re

        if self._file_size is not None:
            match = _re.match(r"bytes=0-(\d+)$", str(resp.get("range", "")).strip())
            if match and int(match.group(1)) + 1 >= self._file_size:
                raise UploadSessionUnknownError(
                    "YouTube reported the whole file received without finishing the upload"
                )
        self.retry_after = _retry_after(resp)

    def __getattr__(self, name):
        return getattr(self._http, name)


# A token closer than this to expiring is refreshed before a request on the upload session.
TOKEN_REFRESH_MARGIN = timedelta(minutes=5)


class _OneTryHttp(httplib2.Http):
    """httplib2 for an upload session: a PUT is sent once. httplib2 sends a request again on
    its own after a failed or malformed answer (its reconnect retry), which on an upload
    session would be a second PUT beneath the fence; here that failure raises instead, and the
    session is probed later, through the fence. Other methods are unchanged."""

    def _conn_request(self, conn, request_uri, method, body, headers):
        if method != "PUT":
            return super()._conn_request(conn, request_uri, method, body, headers)
        try:
            if conn.sock is None:
                conn.connect()
            conn.request(method, request_uri, body, headers)
            raw = conn.getresponse()
            content = raw.read()
        except Exception:
            conn.close()
            raise
        response = httplib2.Response(raw)
        return response, httplib2._decompressContent(response, content)


def _one_try(http):
    """``http`` (an httplib2.Http) as a ``_OneTryHttp`` that follows no redirect (a redirect
    would send the body again too). It keeps ``http``'s settings (timeout, proxy, certificates)
    and has a connection pool of its own, so an upload never shares a socket with the client's
    other calls (httplib2 isn't thread-safe). ``copy.copy`` already gives it an empty pool
    (``Http.__setstate__``); the assignment below only says so where it is relied on."""
    if not isinstance(http, httplib2.Http) or isinstance(http, _OneTryHttp):
        return http
    one = copy.copy(http)
    one.__class__ = _OneTryHttp
    one.follow_redirects = False
    one.connections = {}
    return one


def _without_auth_replay(http):
    """The upload session's transport: each PUT is sent once.
    No PUT is sent again: not by httplib2's reconnect retry or a redirect (both off for PUTs,
    ``_OneTryHttp``), and not by google-auth, whose AuthorizedHttp answers a 401 by refreshing
    the token and replaying the request; here a 401 is an error instead (the session is probed
    again later), and the token is refreshed before each request (``_refresh_if_expiring``).
    The POST that opens a session keeps httplib2's own retry."""
    try:
        import google_auth_httplib2
    except ImportError:  # pragma: no cover - the client always ships with it
        return _one_try(http)
    if isinstance(http, google_auth_httplib2.AuthorizedHttp):
        return google_auth_httplib2.AuthorizedHttp(
            http.credentials, http=_one_try(http.http), max_refresh_attempts=0
        )
    return _one_try(http)


def _refresh_if_expiring(http) -> None:
    """Refresh the upload transport's token if it has expired or soon will, before a request,
    so no request needs the 401 refresh (and its resend). A failed refresh raises."""
    creds = getattr(http, "credentials", None)
    refresh_request = getattr(http, "_request", None)
    if creds is None or refresh_request is None or not hasattr(creds, "refresh"):
        return
    expiry = getattr(creds, "expiry", None)
    if not getattr(creds, "valid", True) or (
        expiry is not None
        and expiry.replace(tzinfo=expiry.tzinfo or UTC)
        <= datetime.now(UTC) + TOKEN_REFRESH_MARGIN
    ):
        creds.refresh(refresh_request)


def _session_state(http, session_uri: str, size: int) -> tuple[str, Any]:
    """Ask YouTube where a resumable upload session stands (the documented status query: an
    empty PUT with ``Content-Range: bytes */<size>``).

    Returns ("complete", video resource), ("partial", next byte offset) or ("gone", None) for
    a session that no longer exists (404/410). "gone" does not prove the upload never finished:
    the caller looks for it on the channel before uploading again. Anything else, including an
    answer that doesn't parse or a range outside the file, raises UploadSessionUnknownError."""
    import json as _json
    import re as _re

    try:
        resp, content = http.request(
            session_uri,
            method="PUT",
            body=None,
            headers={"Content-Range": f"bytes */{size}", "content-length": "0"},
        )
    except Exception as exc:
        raise UploadSessionUnknownError(f"upload session check failed: {exc}") from exc
    status = getattr(resp, "status", None)
    if status in (200, 201):
        try:
            video = _json.loads(content)
        except ValueError as exc:
            raise UploadSessionUnknownError("upload session answer unreadable") from exc
        if not isinstance(video, dict) or not (
            isinstance(video.get("id"), str) and video["id"].strip()
        ):
            raise UploadSessionUnknownError("upload session answer has no video id")
        return "complete", video
    if status == 308:
        wait = _retry_after(resp)
        if wait is not None:
            raise UploadSessionUnknownError("upload session busy", retry_after=wait)
        done = resp.get("range") if hasattr(resp, "get") else None
        if not done:
            return "partial", 0
        match = _re.fullmatch(r"bytes=0-(\d+)", str(done).strip())
        # Every byte received but no video yet is not a state to resume from either.
        if not match or int(match.group(1)) + 1 >= size:
            raise UploadSessionUnknownError(f"upload session range unusable: {done!r}")
        return "partial", int(match.group(1)) + 1
    if status in (404, 410):
        return "gone", None
    raise UploadSessionUnknownError(
        f"upload session check answered {status}", retry_after=_retry_after(resp)
    )


def _published(item: dict) -> datetime | None:
    value = (item.get("contentDetails") or {}).get("videoPublishedAt")
    try:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)


class YouTubeUploadRejectedError(Exception):
    """YouTube processed the upload and rejected it (duplicate, copyright,
    length, ...). Sending the same file again gets the same answer, so this is
    never retried: the queue fails the item instead of re-uploading a whole
    game up to three times.

    ``video_id`` is the rejected video's id when YouTube gave one (the upload
    itself went through), so the caller can record it instead of uploading the
    same file again."""

    def __init__(self, message: str, video_id: str | None = None):
        super().__init__(message)
        self.video_id = video_id


class YouTubeChannelNotVerifiedError(YouTubeQuotaError):
    """The channel cannot accept videos longer than 15 minutes.

    YouTube caps unverified channels at 15 minutes, and it does not refuse the
    upload: videos.insert returns 200 with a real id, the video briefly reports
    uploadStatus="uploaded", and then it is destroyed. videos.list then returns
    zero items forever, so there is no rejectionReason left to inspect -- the
    only trace is a "Deleted video" tombstone in the uploads playlist.
    (Measured 2026-08-23 on both the multipart and resumable paths.)

    Since a game is 60-90 minutes, an unverified channel loses every game
    silently. This is raised BEFORE uploading so nothing is lost.

    Subclasses YouTubeQuotaError deliberately: the queue processor already
    parks on that and re-probes on an interval instead of failing the item, so
    the upload is held and resumes on its own once the user verifies at
    https://www.youtube.com/verify -- no new machinery, nothing dropped.
    """

    pass


MAX_RETRIES = 5

# How long to watch a freshly uploaded video before believing it survived.
# The discarded 16-minute test video still reported uploadStatus="uploaded"
# at t+10s and was gone by t+20s, so presence alone -- checked early -- reports
# success for a video that is about to be destroyed.
# Unverified channels keep videos up to 15 minutes and destroy longer ones
# after accepting them. Measured 2026-11-27 on an unverified channel: 15 s to
# 15:30 all reached "processed" and stayed (checked at +38..63 min); 20:00 and
# 60:00 were accepted and gone within 15 s (16:00 likewise on 2026-08-23).
LONG_UPLOAD_LIMIT_SECONDS = 15 * 60


def _video_duration_seconds(path: str) -> float | None:
    """Container duration in seconds, or None if it can't be read."""
    try:
        import av

        with av.open(path) as container:
            if container.duration:
                return container.duration / av.time_base
    except Exception:
        return None
    return None


UPLOAD_SETTLE_TIMEOUT_SECONDS = 180
UPLOAD_SETTLE_POLL_SECONDS = 10


# What YouTube's rejectionReason values mean to a camera manager.
_REJECTION_REASONS = {
    "claim": "blocked by a Content ID claim (usually music heard in the video)",
    "copyright": "removed for a copyright complaint",
    "duplicate": "rejected as a duplicate of a video already on the channel",
    "inappropriate": "rejected as inappropriate",
    "legal": "rejected for legal reasons",
    "length": "rejected as too long for this channel",
    "termsOfUse": "rejected for breaking YouTube's terms of use",
    "trademark": "rejected for a trademark complaint",
    "uploaderAccountClosed": "rejected: the YouTube account is closed",
    "uploaderAccountSuspended": "rejected: the YouTube account is suspended",
}


@dataclass(frozen=True)
class VideoAvailability:
    """Whether an uploaded video can be watched, from YouTube's own status.

    ``state`` is ``ready`` (processed and playable), ``processing`` (still
    being transcoded), ``blocked`` (rejected, claimed, blocked everywhere or
    failed processing), ``gone`` (no longer on YouTube) or ``unknown`` (the
    status could not be read). ``reason`` says why, in words for the camera
    manager; for a ``ready`` video it may note a partial region block.
    """

    state: str
    reason: str = ""

    @property
    def playable(self) -> bool:
        return self.state == "ready"

    @property
    def settled(self) -> bool:
        """True once the state will not change by waiting."""
        return self.state in ("ready", "blocked", "gone")


def availability_from_item(item: dict[str, Any] | None) -> VideoAvailability:
    """Read a ``videos.list`` item (parts ``status``, ``processingDetails``,
    ``contentDetails``) into a :class:`VideoAvailability`.

    ``None`` -- the video is not in the response -- means YouTube no longer has
    it. ``processingDetails`` is only returned to the video's owner, which
    this uploader is.
    """
    if not item:
        return VideoAvailability("gone", "YouTube no longer has this video")
    status = item.get("status") or {}
    upload = status.get("uploadStatus")
    if upload == "rejected":
        why = status.get("rejectionReason") or "unknown"
        return VideoAvailability(
            "blocked", _REJECTION_REASONS.get(why, f"rejected by YouTube ({why})")
        )
    if upload == "failed":
        why = status.get("failureReason") or "unknown"
        return VideoAvailability("blocked", f"YouTube could not process it ({why})")
    if upload == "deleted":
        return VideoAvailability("gone", "the video was deleted from YouTube")

    processing = item.get("processingDetails") or {}
    proc_state = processing.get("processingStatus")
    if proc_state in ("failed", "terminated"):
        why = processing.get("processingFailureReason") or proc_state
        return VideoAvailability("blocked", f"YouTube could not process it ({why})")

    region = (item.get("contentDetails") or {}).get("regionRestriction") or {}
    if "allowed" in region and not region["allowed"]:
        # An empty allow-list blocks the video in every country.
        return VideoAvailability(
            "blocked", "blocked in every country (usually a Content ID claim)"
        )

    if upload != "processed" or proc_state == "processing":
        return VideoAvailability("processing", "YouTube is still processing it")

    note = ""
    if region.get("allowed"):
        note = f"viewable only in {', '.join(sorted(region['allowed']))}"
    elif region.get("blocked"):
        note = f"blocked in {', '.join(sorted(region['blocked']))}"
    return VideoAvailability("ready", note)


# If modifying these scopes, delete the token.json file.
# ``youtube`` already includes read access, so ``youtube.readonly`` is not
# requested: Google's sensitive-scope review asks for the narrowest set.
SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube",  # Required for playlist operations
]
API_SERVICE_NAME = "youtube"
API_VERSION = "v3"

# Default paths for YouTube credentials and token
YOUTUBE_DIR = "youtube"
CREDENTIALS_FILENAME = "client_secret.json"
TOKEN_FILENAME = "token.json"

# Embedded OAuth client for Desktop app -- users don't need to touch GCP Console.
# Client secrets for Desktop/Installed apps are NOT truly secret per Google's docs:
# https://developers.google.com/identity/protocols/oauth2/native-app
#
# Values are injected at build time via _youtube_secrets.py (generated from
# GitHub secrets by the build script) or read from environment variables.
# See build-installer.ps1 for the injection step.


def _load_embedded_client_config():
    """Load OAuth client config from build-time secrets or env vars."""
    # Try build-time generated secrets file first
    try:
        from video_grouper.utils._youtube_secrets import YT_CLIENT_ID, YT_CLIENT_SECRET
    except ImportError:
        # Fall back to environment variables
        YT_CLIENT_ID = os.environ.get("SOCCER_CAM_YT_CLIENT_ID", "")
        YT_CLIENT_SECRET = os.environ.get("SOCCER_CAM_YT_CLIENT_SECRET", "")

    return {
        "installed": {
            "client_id": YT_CLIENT_ID,
            "project_id": "team-tech-tools-app",
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
            "client_secret": YT_CLIENT_SECRET,
            "redirect_uris": ["http://localhost"],
        }
    }


EMBEDDED_CLIENT_CONFIG = _load_embedded_client_config()

# The publisher (TTT) client additionally asks for the account's email so the
# quota-project step can check the user picked the same Google account twice.
PUBLISHER_SCOPES = SCOPES + [
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
]


class YouTubeQuotaProjectMissing(Exception):
    """A publisher-client token has no user-owned quota project configured.

    Raised instead of falling back: without the ``x-goog-user-project`` header
    every call bills the publisher's project, one pool shared by every install.
    See ROADMAP "Fail closed".
    """


def publisher_client_id() -> str:
    return EMBEDDED_CLIENT_CONFIG["installed"]["client_id"] or ""


def publisher_client_available() -> bool:
    """True when this build carries the publisher OAuth client."""
    cfg = EMBEDDED_CLIENT_CONFIG["installed"]
    return bool(cfg["client_id"] and cfg["client_secret"])


def is_publisher_token(token_data: dict) -> bool:
    cid = publisher_client_id()
    return bool(cid) and token_data.get("client_id") == cid


def is_byo_token(token_file: str) -> bool:
    """True only when the token's client is the ``client_secret.json`` beside it.

    Decided from the files, never from whether *this* process happens to know
    the publisher client id: a source run or a build without the injected id
    would otherwise treat a publisher token as BYO and bill the publisher's
    shared project (fail closed).
    """
    try:
        with open(token_file) as f:
            token_client = json.load(f).get("client_id")
        secret_file = os.path.join(os.path.dirname(token_file), CREDENTIALS_FILENAME)
        with open(secret_file) as f:
            blob = json.load(f)
    except (OSError, ValueError):
        return False
    cfg = blob.get("installed") or blob.get("web") or {}
    return bool(token_client) and cfg.get("client_id") == token_client


def make_publisher_flow(redirect_uri: str, scopes: list[str]) -> InstalledAppFlow:
    """Flow against the build-injected publisher client (no client_secret.json)."""
    flow = InstalledAppFlow.from_client_config(EMBEDDED_CLIENT_CONFIG, scopes)
    flow.redirect_uri = redirect_uri
    return flow


def load_youtube_credentials(token_file: str):
    """Load ``token.json``, attaching the user's quota project when required.

    BYO tokens (see :func:`is_byo_token`) load as before. Every other token
    gets ``with_quota_project(<id>)``, which sends ``x-goog-user-project`` on
    every call; with no project saved this raises
    :class:`YouTubeQuotaProjectMissing` rather than falling back.
    """
    from video_grouper.utils.youtube_quota_project import read_quota_project

    with open(token_file) as f:
        data = json.load(f)
    if is_byo_token(token_file):
        return google.oauth2.credentials.Credentials.from_authorized_user_info(
            data, SCOPES
        )
    saved = read_quota_project(os.path.dirname(token_file))
    if not saved:
        raise YouTubeQuotaProjectMissing(
            "YouTube uploads are paused: no Google Cloud quota project is set "
            "up for this YouTube connection (or its client_secret.json is "
            "missing). Use 'Set up YouTube quota' or reconnect YouTube on the "
            "dashboard."
        )
    creds = google.oauth2.credentials.Credentials.from_authorized_user_info(data)
    with_project = creds.with_quota_project(saved["project_id"])
    # google-auth's copy drops the expiry, and a token with no expiry reads as
    # valid forever: nothing refreshed it, and an upload with no call before it
    # (a clip) sent the stale token and got a 401.
    with_project.expiry = creds.expiry
    return with_project


def make_youtube_flow(credentials_file: str, redirect_uri: str) -> InstalledAppFlow:
    """Build an InstalledAppFlow against the user's BYO ``client_secret.json``.

    The wizard's per-user model: each user creates their own GCP OAuth
    Desktop client (so their daily YouTube API quota is isolated from
    every other soccer-cam install) and drops the downloaded
    ``client_secret.json`` into ``<storage>/youtube/``. The web OAuth
    endpoints in ``web/auth_server.py`` use this flow to redirect the
    user's browser to Google's authorize URL with the loopback callback
    pointing back at the service's own port.
    """
    flow = InstalledAppFlow.from_client_secrets_file(credentials_file, SCOPES)
    flow.redirect_uri = redirect_uri
    return flow


def get_youtube_paths(storage_path: str) -> tuple[str, str]:
    """Get the paths for YouTube credentials and token files.

    Args:
        storage_path: Base storage path from STORAGE.path

    Returns:
        Tuple[str, str]: (credentials_file_path, token_file_path)
    """
    youtube_dir = os.path.join(storage_path, YOUTUBE_DIR)
    os.makedirs(youtube_dir, exist_ok=True)

    credentials_file = os.path.join(youtube_dir, CREDENTIALS_FILENAME)
    token_file = os.path.join(youtube_dir, TOKEN_FILENAME)

    return credentials_file, token_file


def ensure_valid_token(credentials_file: str, token_file: str) -> tuple[bool, str]:
    """Check if YouTube token is valid, refreshing if needed. No interactive auth.

    This is used by the main pipeline (service) which runs headless.
    If the token is missing, expired, or cannot be refreshed, it returns failure
    so the caller can notify the user to re-authenticate via the tray app.

    Args:
        credentials_file: Path to the client_secret.json file
        token_file: Path to the token.json file

    Returns:
        Tuple[bool, str]: (success, message)
    """
    if not os.path.exists(token_file):
        if not os.path.exists(credentials_file):
            return False, "YouTube is not connected. Connect it on the dashboard."
        return (
            False,
            "No YouTube token found. Please authenticate via the tray app.",
        )

    # token.json carries its own client id/secret, so a publisher-client
    # token needs no client_secret.json beside it.
    try:
        creds = load_youtube_credentials(token_file)
    except YouTubeQuotaProjectMissing as e:
        return False, str(e)
    except Exception as e:
        return False, f"Error loading YouTube token: {e}"

    if creds.valid:
        return True, "Token is valid"

    if creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            # Save refreshed token
            with open(token_file, "w") as f:
                f.write(creds.to_json())
            return True, "Token refreshed successfully"
        except Exception as e:
            return (
                False,
                f"Token refresh failed: {e}. Please re-authenticate via the tray app.",
            )

    return (
        False,
        "YouTube token expired and cannot be refreshed. "
        "Please re-authenticate via the tray app.",
    )


def authenticate_youtube(credentials_file: str, token_file: str) -> tuple[bool, str]:
    """Authenticate with YouTube API.

    Args:
        credentials_file: Path to the client_secret.json file
        token_file: Path to store the token.json file

    Returns:
        Tuple[bool, str]: (success, message)
    """
    try:
        # Check if credentials file exists
        if not os.path.exists(credentials_file):
            return False, f"Credentials file not found: {credentials_file}"

        creds = None

        # Check if token file exists
        if os.path.exists(token_file):
            try:
                with open(token_file) as token:
                    creds_data = json.load(token)
                    creds = (
                        google.oauth2.credentials.Credentials.from_authorized_user_info(
                            creds_data, SCOPES
                        )
                    )
            except Exception as e:
                logger.error(f"Error loading credentials from token file: {e}")

        # If credentials don't exist or are invalid, run the OAuth flow
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                try:
                    creds.refresh(Request())
                except Exception as e:
                    logger.error(f"Error refreshing credentials: {e}")
                    creds = None

            # If still no valid credentials, run the flow
            if not creds:
                # Try with trailing slash first (most common configuration)
                try:
                    flow = InstalledAppFlow.from_client_secrets_file(
                        credentials_file, SCOPES
                    )
                    # Use explicit redirect URI configuration with trailing slash
                    flow.redirect_uri = "http://localhost:8080/"
                    creds = flow.run_local_server(
                        port=8080, access_type="offline", prompt="consent"
                    )
                except Exception as first_error:
                    logger.error(
                        f"First OAuth attempt failed with trailing slash: {first_error}"
                    )

                    # Try without trailing slash
                    try:
                        flow = InstalledAppFlow.from_client_secrets_file(
                            credentials_file, SCOPES
                        )
                        # Use explicit redirect URI configuration without trailing slash
                        flow.redirect_uri = "http://localhost:8080"
                        creds = flow.run_local_server(
                            port=8080, access_type="offline", prompt="consent"
                        )
                    except Exception as second_error:
                        error_msg = str(second_error)
                        logger.error(
                            f"Second OAuth attempt failed without trailing slash: {second_error}"
                        )

                        # Provide detailed error message
                        if "redirect_uri_mismatch" in error_msg:
                            return False, (
                                "Redirect URI mismatch error. Please add ALL of the following redirect URIs to your OAuth client in Google Cloud Console:\n"
                                "- http://localhost:8080/ (with trailing slash)\n"
                                "- http://localhost:8080 (without trailing slash)\n"
                                "- http://127.0.0.1:8080/ (with trailing slash)\n"
                                "- http://127.0.0.1:8080 (without trailing slash)\n\n"
                                "Steps:\n"
                                "1. Go to Google Cloud Console > APIs & Services > Credentials\n"
                                "2. Edit your OAuth 2.0 Client ID\n"
                                "3. Add these URIs to the 'Authorized redirect URIs' section\n"
                                "4. Click Save and try again"
                            )
                        elif "invalid_client" in error_msg:
                            return (
                                False,
                                "Invalid client error. Please check that your credentials file is correct and not corrupted.",
                            )
                        elif "access_denied" in error_msg:
                            return (
                                False,
                                "Access denied. You declined to authorize the application.",
                            )

                        return False, f"Authentication failed: {error_msg}"

            # Save the credentials for the next run
            try:
                os.makedirs(os.path.dirname(token_file), exist_ok=True)
                with open(token_file, "w") as token:
                    token.write(creds.to_json())
            except Exception as e:
                logger.error(f"Error saving credentials to token file: {e}")
                return False, f"Failed to save token: {str(e)}"

        # Test the credentials by building the service
        try:
            youtube = build(API_SERVICE_NAME, API_VERSION, credentials=creds)

            # Instead of checking channels, just verify we can get upload status
            # which is compatible with the upload scope
            try:
                # Simple API call that works with upload scope
                youtube.videos().getRating(id="dQw4w9WgXcQ").execute()
                logger.info("YouTube API client created successfully")
                return True, "Successfully authenticated with YouTube"
            except Exception as e:
                logger.error(f"Error creating YouTube API client: {e}")
                return False, f"Failed to connect to YouTube API: {str(e)}"

        except Exception as e:
            logger.error(f"Error creating YouTube API client: {e}")
            return False, f"Failed to connect to YouTube API: {str(e)}"

    except Exception as e:
        logger.error(f"Unexpected error during authentication: {e}")
        return False, f"Authentication error: {str(e)}"


def authenticate_youtube_embedded(token_file: str) -> tuple[bool, str]:
    """Authenticate with YouTube using the embedded OAuth client.

    No client_secret.json file is needed -- the OAuth client config is
    shipped with the app. Users just sign into their Google account.

    Args:
        token_file: Path to store the token.json file

    Returns:
        Tuple[bool, str]: (success, message)
    """
    try:
        creds = None

        # Check if token file exists and is valid
        if os.path.exists(token_file):
            try:
                with open(token_file) as f:
                    creds_data = json.load(f)
                    creds = (
                        google.oauth2.credentials.Credentials.from_authorized_user_info(
                            creds_data, SCOPES
                        )
                    )
            except Exception as e:
                logger.error(f"Error loading token file: {e}")

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                try:
                    creds.refresh(Request())
                except Exception as e:
                    logger.error(f"Error refreshing credentials: {e}")
                    creds = None

            if not creds:
                flow = InstalledAppFlow.from_client_config(
                    EMBEDDED_CLIENT_CONFIG, SCOPES
                )
                creds = flow.run_local_server(
                    port=8080, access_type="offline", prompt="consent"
                )

            # Save the credentials
            try:
                os.makedirs(os.path.dirname(token_file), exist_ok=True)
                with open(token_file, "w") as f:
                    f.write(creds.to_json())
            except Exception as e:
                logger.error(f"Error saving token: {e}")
                return False, f"Failed to save token: {str(e)}"

        # Verify the credentials work
        try:
            youtube = build(API_SERVICE_NAME, API_VERSION, credentials=creds)
            youtube.videos().getRating(id="dQw4w9WgXcQ").execute()
            return True, "Successfully authenticated with YouTube"
        except Exception as e:
            logger.error(f"Error verifying YouTube API: {e}")
            return False, f"Failed to connect to YouTube API: {str(e)}"

    except Exception as e:
        logger.error(f"Unexpected error during authentication: {e}")
        return False, f"Authentication error: {str(e)}"


class YouTubeUploader:
    """Class to handle YouTube uploads."""

    def __init__(
        self,
        credentials_file: str,
        token_file: str,
        skip_upload: bool = False,
    ):
        """Initialize the YouTube uploader.

        Args:
            credentials_file: Path to the client_secret.json file
            token_file: Path to store the token.json file
            skip_upload: Smoke-test escape hatch. When True, upload_video()
                returns a fake ``smoke-<uuid>`` video id without calling
                the Google API and without touching credentials. MUST NOT be
                set in production — downstream consumers will end up with
                reels referencing video ids that don't exist on YouTube.
        """
        self.credentials_file = credentials_file
        self.token_file = token_file
        self._long_uploads_status: str | None = None
        self.skip_upload = skip_upload
        self.youtube = None

    def _authenticate_headless(self) -> bool:
        """Load the stored token (refreshing it if needed) without ever opening
        a browser. Status probes run from web requests and the service, where
        an interactive sign-in would block the request thread indefinitely."""
        ok, message = ensure_valid_token(self.credentials_file, self.token_file)
        if not ok:
            logger.warning("YouTube status check skipped: %s", message)
            return False
        # Through the fail-closed loader: a publisher token's status probes
        # must carry its quota project too, never bill the shared one.
        creds = load_youtube_credentials(self.token_file)
        self.youtube = build(API_SERVICE_NAME, API_VERSION, credentials=creds)
        return True

    def authenticate(self) -> bool:
        """Authenticate with YouTube API.

        Returns:
            bool: True if authentication was successful, False otherwise
        """
        if self._is_publisher_token():
            # Publisher tokens never go through the interactive BYO flow; a
            # missing quota project raises rather than billing the publisher.
            ok, message = ensure_valid_token(self.credentials_file, self.token_file)
            if not ok:
                logger.error("YouTube authentication failed: %s", message)
                return False
            creds = load_youtube_credentials(self.token_file)
            self.youtube = build(API_SERVICE_NAME, API_VERSION, credentials=creds)
            return True
        success, _ = authenticate_youtube(self.credentials_file, self.token_file)
        if success:
            creds = load_youtube_credentials(self.token_file)
            self.youtube = build(API_SERVICE_NAME, API_VERSION, credentials=creds)
            return True
        return False

    def _is_publisher_token(self) -> bool:
        try:
            if not os.path.exists(self.token_file):
                return False
            return not is_byo_token(self.token_file)
        except (OSError, ValueError):
            return False

    def get_long_uploads_status(self) -> str | None:
        """Whether this channel may upload videos longer than 15 minutes.

        Returns "allowed", "eligible", "disallowed" or None if unknown.
        "eligible" means the channel *could* be verified but has not been --
        long uploads are still destroyed. Only "allowed" is safe.

        Only "allowed" is cached (verification is one-way). Anything else is
        re-read on the next call, so verifying the channel takes effect on the
        next upload attempt without a restart. Never signs in interactively.
        """
        if self._long_uploads_status == "allowed":
            return "allowed"
        if not self.youtube and not self._authenticate_headless():
            return None
        try:
            resp = self.youtube.channels().list(part="status", mine=True).execute()
        except Exception as exc:
            logger.warning("Could not read channel upload status: %s", exc)
            return None
        items = resp.get("items", [])
        if not items:
            # 200 with no items means the Google account has no YouTube
            # channel at all. Sign-in looks healthy; uploads fail later.
            logger.error(
                "This Google account has no YouTube channel. "
                "Create one at https://www.youtube.com before uploading."
            )
            return None
        status = items[0].get("status", {}).get("longUploadsStatus")
        if status == "allowed":
            self._long_uploads_status = status
        return status

    def confirm_upload_settled(self, video_id: str) -> str:
        """Public form of the post-upload check, for callers that saved an id
        from an earlier attempt: "processed", "present" or "discarded".

        Signs in headlessly first (a fresh uploader after a restart has not).
        When it can't sign in there is no answer to get: "present", the same as
        when every status check fails (keep the id rather than upload a
        duplicate)."""
        if not self.youtube and not self._authenticate_headless():
            logger.error(
                "Could not sign in to YouTube to confirm %s; keeping it as uploaded",
                video_id,
            )
            return "present"
        state = self._confirm_upload_settled(video_id)
        return "present" if state == "unknown" else state

    def check_availability(self, video_id: str) -> VideoAvailability:
        """Ask YouTube whether *video_id* can be watched yet. Never raises.

        Signs in headlessly when this uploader has not uploaded anything yet
        (a re-check in a later run). In smoke-test mode (no real upload) the
        fake id is reported as playable."""
        if self.skip_upload:
            return VideoAvailability("ready", "smoke-test mode: nothing uploaded")
        if not self.youtube and not self._authenticate_headless():
            return VideoAvailability("unknown", "could not sign in to YouTube")
        try:
            resp = (
                self.youtube.videos()
                .list(part="status,processingDetails,contentDetails", id=video_id)
                .execute()
            )
        except Exception as exc:  # noqa: BLE001 -- a failed check is "unknown"
            logger.warning("Could not check YouTube status of %s: %s", video_id, exc)
            return VideoAvailability("unknown", f"could not read its status: {exc}")
        if not isinstance(resp, dict):
            return VideoAvailability("unknown", "unexpected answer from YouTube")
        items = resp.get("items") or []
        return availability_from_item(items[0] if items else None)

    def _confirm_upload_settled(self, video_id: str) -> str:
        """Watch a freshly uploaded video long enough to trust it.

        Returns "processed", "present" (still transcoding when we stopped
        watching -- normal for a large game), "discarded", or "unknown" (no
        check got an answer; each caller decides what that means for it).

        A video that YouTube destroys disappears from videos.list entirely, so
        disappearance is the signal. Checking rejectionReason cannot work: the
        video object is gone, so no field survives to carry a reason.
        """
        attempts = max(1, UPLOAD_SETTLE_TIMEOUT_SECONDS // UPLOAD_SETTLE_POLL_SECONDS)
        ever_seen = False
        any_answer = False  # did any status check actually get a reply?
        for attempt in range(attempts):
            if attempt:
                # Poll immediately first: a small video can already be
                # processed, and there is no reason to wait to find that out.
                time.sleep(UPLOAD_SETTLE_POLL_SECONDS)
            try:
                resp = self.youtube.videos().list(part="status", id=video_id).execute()
            except Exception as exc:
                logger.warning("Could not check upload status: %s", exc)
                continue
            if not isinstance(resp, dict):
                # Not an answer: count it like a failed check.
                logger.warning(
                    "Unexpected videos.list response for %s (%s)",
                    video_id,
                    type(resp).__name__,
                )
                continue
            any_answer = True
            items = resp.get("items", [])
            if not items:
                if ever_seen:
                    return "discarded"
                # Not indexed yet -- there is a propagation window of roughly
                # 10-20s after insert. Keep waiting.
                continue
            ever_seen = True
            state = items[0].get("status", {}).get("uploadStatus")
            if state == "processed":
                return "processed"
            if state in ("rejected", "failed"):
                status = items[0].get("status", {})
                reason = status.get("rejectionReason") or status.get("failureReason")
                raise YouTubeUploadRejectedError(
                    f"YouTube {state} video {video_id}: {reason}. Not retrying: "
                    "the same file would get the same answer.",
                    video_id=video_id,
                )
        if ever_seen:
            return "present"
        if not any_answer:
            # Every check failed (network, quota): whether the video survived is unknown.
            # The caller decides (a game keeps it as uploaded; a reel waits and checks again).
            logger.error("Could not confirm %s: every status check failed.", video_id)
            return "unknown"
        return "discarded"

    def confirm_upload(self, video_id: str) -> str:
        """Check an upload saved earlier, as for a fresh one (``_confirm_upload_settled``):
        "processed", "present" or "discarded"; raises YouTubeUploadRejectedError if YouTube
        rejected it, and UploadSessionUnknownError if not signed in or if no check got an
        answer (never taken for "present": that could publish a rejected video)."""
        if not self.youtube and not self.authenticate():
            raise UploadSessionUnknownError("not signed in to YouTube")
        state = self._confirm_upload_settled(video_id)
        if state == "unknown":
            raise UploadSessionUnknownError(f"couldn't learn what became of {video_id}")
        return state

    def channel_id(self) -> str:
        """The id of the channel this install uploads to. Raises UploadSessionUnknownError if
        it can't be read, YouTubeQuotaError when the day's quota is spent."""
        if self.skip_upload:
            return "smoke-channel"
        try:
            if not self.youtube and not self.authenticate():
                raise UploadSessionUnknownError("not signed in to YouTube")
            resp = self.youtube.channels().list(part="id", mine=True).execute()
            return str(resp["items"][0]["id"])
        except UploadSessionUnknownError:
            raise
        except HttpError as exc:
            reason = _quota_reason(exc)
            if reason:
                raise YouTubeQuotaError(reason) from exc
            raise UploadSessionUnknownError(
                f"couldn't read the channel: {exc}",
                retry_after=_retry_after(getattr(exc, "resp", None)),
            ) from exc
        except Exception as exc:
            raise UploadSessionUnknownError(
                f"couldn't read the channel: {exc}"
            ) from exc

    def find_marked_uploads(
        self,
        marker: str | tuple[str, ...],
        since: datetime | None,
        max_pages: int | None = None,
    ) -> list[dict]:
        """This channel's uploads tagged ``marker`` (or any of several), newest first, as
        ``{"id", "status", "marker"}`` (``status`` is the video's uploadStatus).

        Reads the uploads playlist (``playlistItems.list``, then ``videos.list`` for the tags:
        a quota unit each per page of 50) back to a day before ``since`` (the earliest an
        upload of this render could have been made; the day covers clock skew), or to its end
        (always, without ``since``), reading at most ``max_pages`` pages: a scan never needs
        more than its share of the daily quota (a channel with more uploads since then than
        that covers is searched only that far, and says so). Any failure on the way raises
        UploadSessionUnknownError: a partial scan proves nothing, and the caller must not
        upload on a guess."""
        markers = (marker,) if isinstance(marker, str) else tuple(marker)
        if self.skip_upload:
            return []
        try:
            if not self.youtube and not self.authenticate():
                raise UploadSessionUnknownError("not signed in to YouTube")
            channels = (
                self.youtube.channels().list(part="contentDetails", mine=True).execute()
            )
            uploads = channels["items"][0]["contentDetails"]["relatedPlaylists"][
                "uploads"
            ]
            floor = since - timedelta(days=1) if since else None
            found: list[dict] = []
            token, pages = None, 0
            while True:
                page = (
                    self.youtube.playlistItems()
                    .list(
                        part="contentDetails",
                        playlistId=uploads,
                        maxResults=50,
                        pageToken=token,
                    )
                    .execute()
                )
                items = page.get("items") or []
                ids = [i["contentDetails"]["videoId"] for i in items]
                if ids:
                    videos = (
                        self.youtube.videos()
                        .list(part="snippet,status", id=",".join(ids), maxResults=50)
                        .execute()
                    )
                    by_id = {v.get("id"): v for v in videos.get("items") or []}
                    for vid in ids:  # playlist order: newest first
                        video = by_id.get(vid)
                        tags = (
                            ((video.get("snippet") or {}).get("tags") or [])
                            if video
                            else []
                        )
                        hit = next((m for m in markers if m in tags), None)
                        if hit:
                            found.append(
                                {
                                    "id": vid,
                                    "status": (video.get("status") or {}).get(
                                        "uploadStatus"
                                    ),
                                    "marker": hit,
                                }
                            )
                pages += 1
                token = page.get("nextPageToken")
                # The uploads playlist lists newest first: a page wholly older than the floor
                # means every later page is too. An item without a date keeps the scan going.
                older = (
                    floor is not None
                    and bool(items)
                    and all(
                        _published(i) is not None and _published(i) < floor
                        for i in items
                    )
                )
                if not token or older:
                    return found
                if max_pages is not None and pages >= max_pages:
                    logger.warning(
                        "Searched the newest %d uploads of this channel for an earlier"
                        " upload and stopped there (quota); older ones aren't searched",
                        pages * 50,
                    )
                    return found
        except UploadSessionUnknownError:
            raise
        except HttpError as exc:
            raise UploadSessionUnknownError(
                f"couldn't read the channel's uploads: {exc}",
                retry_after=seconds_to_quota_reset()
                if _quota_reason(exc)
                else _retry_after(getattr(exc, "resp", None)),
            ) from exc
        except Exception as exc:
            raise UploadSessionUnknownError(
                f"couldn't read the channel's uploads: {exc}"
            ) from exc

    def adopt_marked_upload(
        self,
        marker: str | tuple[str, ...],
        exclude: set[str],
        since: datetime | None,
        waits: tuple[float, ...] = (),
    ) -> str | None:
        """An earlier upload tagged ``marker`` to use instead of uploading again, or None.

        Skips ``exclude`` (ids the caller knows are not this render's: rejected, or the
        version a re-render replaces) and videos YouTube rejected or failed. Prefers a
        processed one, then the oldest. Never deletes anything: extras are logged. ``waits``:
        seconds to wait before scanning again when nothing is found (a new upload can take a
        moment to appear in the uploads playlist)."""
        # All the scans of one adoption share SCAN_PAGE_BUDGET pages (two quota units each).
        per_scan = max(1, SCAN_PAGE_BUDGET // (1 + len(waits)))
        for wait in (0.0, *waits):
            if wait:
                time.sleep(wait)
            found = self.find_marked_uploads(marker, since, max_pages=per_scan)
            usable = [
                f
                for f in found
                if f["id"] not in exclude and f["status"] not in ("rejected", "failed")
            ]
            for f in found:
                if f["id"] not in exclude and f not in usable:
                    logger.warning(
                        "An earlier upload of %s (%s) was %s by YouTube",
                        marker,
                        f["id"],
                        f["status"],
                    )
            if usable:
                processed = [f for f in usable if f["status"] == "processed"]
                chosen = (processed or usable)[-1]["id"]
                if len(usable) > 1:
                    logger.warning(
                        "%d uploads carry %s (%s); using %s and leaving the rest",
                        len(usable),
                        marker,
                        ", ".join(f["id"] for f in usable),
                        chosen,
                    )
                return chosen
        return None

    def upload_video(
        self,
        video_path: str,
        title: str,
        description: str,
        tags: list[str] | None = None,
        privacy_status: str = "unlisted",
        playlist_id: str | None = None,
        on_progress: Callable[[int], None] | None = None,
        on_video_id: Callable[[str], None] | None = None,
        session_uri: str | None = None,
        on_session: Callable[[str], None] | None = None,
        *,
        session_resumable: bool = True,
        marker: str | None = None,
        exclude_ids: set[str] | None = None,
        scan_since: datetime | None = None,
        scan_waits: tuple[float, ...] = (),
        chunk_size: int = 50 * 1024 * 1024,
        chunk_seconds: float | None = None,
        strict: bool = False,
        before_chunk: Callable[[int], None] | None = None,
        session_chunk: int | None = None,
        on_chunk_size: Callable[[int], None] | None = None,
        other_sessions: tuple[tuple[str, int], ...] = (),
        other_markers: tuple[str, ...] = (),
    ) -> str | None:
        """Upload a video to YouTube.

        Args:
            video_path: Path to the video file
            title: Video title
            description: Video description
            tags: List of tags for the video
            privacy_status: Privacy status (private, unlisted, public)
            playlist_id: ID of playlist to add video to (optional)
            on_progress: Optional callable(percent_int 0-100) invoked after each
                chunk upload completes. Exceptions raised by the callback are
                caught and logged; they never abort the upload.
            on_video_id: Optional callable(video_id) invoked as soon as YouTube
                has accepted the upload and assigned its id, before the
                processing check (up to UPLOAD_SETTLE_TIMEOUT_SECONDS) and
                the playlist step. A caller can save the id there so a
                restart does not upload the same file again. Exceptions it
                raises are caught and logged.
            on_session: Optional callable(session_uri) invoked once YouTube has opened the
                resumable upload session and before any video byte is sent. A caller saves
                it so that after a stop it resumes (or finds finished) this upload instead
                of starting another. If it raises, nothing is uploaded and the error
                propagates.
            session_uri: A session saved by ``on_session`` earlier. Its state is asked
                first: finished, its video id is used (no second upload); partly sent, the
                upload continues from where YouTube has it; gone (expired), a new upload
                starts. If its state can't be learned, UploadSessionUnknownError is raised
                and nothing is uploaded.
            session_resumable: False when the file is not the one the session was sending
                (cut again): a partly sent session is then abandoned (it can't become a
                video without the rest) instead of continued with other bytes.
            marker: A tag identifying this exact render. It is added to the upload's tags,
                and before any new upload the channel's uploads are searched for it
                (``adopt_marked_upload``, with ``exclude_ids``, ``scan_since`` and
                ``scan_waits``): an earlier upload found there is used instead.
            chunk_size: Bytes per resumable chunk; ``on_progress`` runs after each one and
                may raise UploadAbortedError to stop between chunks.
            chunk_seconds: Size chunks to take about this long at the measured rate
                (multiples of 256 KiB, at most ``chunk_size``), starting at 1 MiB.
            before_chunk: Runs right before every request that sends video bytes (the first
                chunk included, after the session opens), with the percent sent so far; it may
                raise UploadAbortedError and nothing more is sent.
            strict: For an upload that must never be repeated or published on a guess (a
                reel). A failure once the session is open, or a processing check that got no
                answer, raises UploadSessionUnknownError (the session is probed again later)
                instead of returning None or treating the video as present.

        Returns:
            str: Video ID if upload was successful, None otherwise
        """
        if self.skip_upload:
            if not os.path.exists(video_path):
                logger.error(f"Video file not found: {video_path}")
                return None
            fake_id = f"smoke-{uuid.uuid4().hex[:11]}"
            logger.warning(
                "YOUTUBE_SKIP_UPLOAD: returning fake video id %s for %s (smoke-test mode)",
                fake_id,
                video_path,
            )
            if on_progress is not None:
                try:
                    on_progress(100)
                except Exception as cb_exc:
                    logger.warning("on_progress callback raised: %s", cb_exc)
            return fake_id

        if not self.youtube:
            if not self.authenticate():
                logger.error("Failed to authenticate with YouTube API")
                return None

        if not os.path.exists(video_path):
            logger.error(f"Video file not found: {video_path}")
            return None

        # An unverified channel destroys anything over 15 minutes after
        # accepting it (no refusal, no reason), so a long upload has to be
        # held BEFORE anything is sent. Shorter videos -- clips, reels -- are
        # kept, so they go through. A video whose length can't be read is
        # treated as long. Decided 2026-11-27 on measurements (see
        # LONG_UPLOAD_LIMIT_SECONDS).
        duration = _video_duration_seconds(video_path)
        is_long = duration is None or duration > LONG_UPLOAD_LIMIT_SECONDS
        status = self.get_long_uploads_status() if is_long else None
        if status is not None and status != "allowed":
            raise YouTubeChannelNotVerifiedError(
                f"Holding {os.path.basename(video_path)}: this YouTube channel "
                f"is not verified (longUploadsStatus={status}), and YouTube "
                "deletes videos longer than 15 minutes from unverified "
                "channels. Clips and other short videos still upload. To fix "
                "it: open "
                "https://www.youtube.com/verify, sign in as the Google "
                "account this install is authorized under, and choose text "
                "message or voice call to receive a code. Held uploads then "
                "resume automatically."
            )

        # Get file size for progress tracking
        file_size = os.path.getsize(video_path)
        logger.info(
            f"Uploading {os.path.basename(video_path)} ({file_size / (1024 * 1024):.1f} MB)"
        )

        try:
            # Prepare the request body
            body = {
                "snippet": {
                    "title": title,
                    "description": description,
                    "tags": tags or [],
                    "categoryId": "17",  # Sports category
                },
                "status": {
                    "privacyStatus": privacy_status,
                    "selfDeclaredMadeForKids": False,
                },
            }

            # Use resumable upload for reliable large file transfers
            logger.info("Using resumable upload")
            if marker:
                body["snippet"]["tags"] = [*(tags or []), marker]
            # One chunk size for the whole session (every chunk but the last the same size, as
            # the resumable protocol expects): a resumed session keeps the size it was opened
            # with; a new one is sized from the rate measured on this uploader's earlier
            # chunks, to take about ``chunk_seconds``.
            if session_chunk:
                session_size = session_chunk
            elif chunk_seconds:
                session_size = (
                    adaptive_chunk(self._measured_bps, chunk_seconds, chunk_size)
                    if getattr(self, "_measured_bps", None)
                    else min(chunk_size, FIRST_ADAPTIVE_CHUNK)
                )
            else:
                session_size = chunk_size
            media = MediaFileUpload(video_path, resumable=True, chunksize=session_size)

            # Create the upload request
            request = self.youtube.videos().insert(
                part=",".join(body.keys()), body=body, media_body=media
            )
            logger.info(f"Created upload request for video: {title}")
            http = _without_auth_replay(getattr(request, "http", None))
            response = None

            def _fence_put() -> None:
                if before_chunk is not None:
                    sent = getattr(request, "resumable_progress", 0) or 0
                    before_chunk(int(sent * 100 / max(file_size, 1)))

            if session_uri:
                # The status query is a request on the session too: fenced like a chunk.
                if http is not None:
                    _refresh_if_expiring(http)
                _fence_put()
                state, value = _session_state(http, session_uri, file_size)
                if state == "complete" and value["id"] in (exclude_ids or ()):
                    logger.warning(
                        "Upload session finished as %s, which isn't this render's (rejected or"
                        " replaced); not using it",
                        value["id"],
                    )
                elif state == "complete":
                    logger.info("Upload session already finished: %s", value.get("id"))
                    response = value
                elif state == "partial" and session_resumable:
                    logger.info("Resuming upload session at byte %d", value)
                    request.resumable_uri = session_uri
                    request.resumable_progress = value
                elif state == "partial":
                    logger.warning(
                        "Upload session was sending another cut; it can't finish, so it is"
                        " left unfinished"
                    )
                else:
                    logger.warning(
                        "Upload session expired; looking for its upload on the channel"
                    )
            if response is None and not getattr(request, "resumable_uri", None):
                # Before a new upload: the sessions earlier attempts of the same request opened
                # for another cut of it (a source changed in between). One that finished holds
                # the video; one that can't be read stops this upload.
                for other_uri, other_size in other_sessions:
                    if http is not None:
                        _refresh_if_expiring(http)
                    _fence_put()
                    state, value = _session_state(http, other_uri, other_size)
                    if state == "complete" and value["id"] not in (exclude_ids or ()):
                        logger.info(
                            "An earlier session of this request finished as %s; using it",
                            value["id"],
                        )
                        response = value
                        break
            if (
                response is None
                and marker
                and not getattr(request, "resumable_uri", None)
            ):
                adopted = self.adopt_marked_upload(
                    (marker, *other_markers),
                    set(exclude_ids or ()),
                    scan_since,
                    scan_waits,
                )
                if adopted:
                    logger.info(
                        "Found this render already on the channel: %s; not uploading again",
                        adopted,
                    )
                    response = {"id": adopted}
            new_session = not getattr(request, "resumable_uri", None)
            if new_session and response is None and on_chunk_size is not None:
                on_chunk_size(session_size)
            chunk_http = (
                _SessionNotingHttp(
                    http,
                    on_session if new_session else None,
                    _fence_put if before_chunk is not None else None,
                    file_size,
                )
                if http is not None and response is None
                else None
            )

            # Execute the resumable upload with progress tracking
            start_time = time.time()
            logger.info(
                f"Starting upload... (file: {file_size / (1024 * 1024):.1f} MB)"
            )

            try:
                while response is None:
                    sent_before = getattr(request, "resumable_progress", 0) or 0
                    # Every request that sends video is fenced inside the wrapper, right before
                    # it goes out (a new session's first chunk follows its POST in one call).
                    # Without a wrapper (no http to wrap), before each chunk here.
                    if before_chunk is not None and chunk_http is None:
                        before_chunk(int(sent_before * 100 / max(file_size, 1)))
                    chunk_started = time.monotonic()
                    status, response = (
                        request.next_chunk(http=chunk_http)
                        if chunk_http is not None
                        else request.next_chunk()
                    )
                    if status:
                        took = max(time.monotonic() - chunk_started, 1e-3)
                        sent = (
                            getattr(request, "resumable_progress", 0) or 0
                        ) - sent_before
                        if sent > 0:
                            # Sizes the next session's chunks; this one's stay as they are.
                            self._measured_bps = sent / took
                    wait = getattr(chunk_http, "retry_after", None)
                    if response is None and wait:
                        chunk_http.retry_after = None
                        if wait > INLINE_RETRY_WAIT_SECONDS:
                            raise UploadSessionUnknownError(
                                f"YouTube asked to wait {wait:.0f}s before the next chunk",
                                retry_after=wait,
                            )
                        logger.info(
                            "YouTube asked to wait %.0fs before the next chunk", wait
                        )
                        time.sleep(wait)
                    if status:
                        pct = int(status.progress() * 100)
                        elapsed = time.time() - start_time
                        speed = (
                            status.progress() * file_size / elapsed / 1024 / 1024
                            if elapsed > 0
                            else 0
                        )
                        logger.info(f"Upload {pct}% ({speed:.1f} MB/s)")
                        if on_progress is not None:
                            try:
                                on_progress(pct)
                            except UploadAbortedError:
                                raise
                            except Exception as cb_exc:
                                logger.warning(
                                    "on_progress callback raised: %s", cb_exc
                                )
                logger.info("Upload completed successfully")
                if on_progress is not None:
                    try:
                        on_progress(100)
                    except Exception as cb_exc:
                        logger.warning("on_progress final callback raised: %s", cb_exc)
            except (UploadAbortedError, UploadSessionUnknownError):
                raise
            except HttpError as e:
                reason = ""
                # 429 is what the API actually returns when the project's
                # "Video Uploads per day" limit is hit. It was missing here,
                # so `reason` stayed empty, YouTubeQuotaError was never
                # raised, and the queue's quota-deferral path never ran --
                # the uploader just retried every 60s. Observed 2026-08-04:
                # 1,800 such calls in six hours, all answered identically.
                if e.resp and e.resp.status in (400, 403, 429):
                    try:
                        import json

                        detail = json.loads(e.content)
                        errors = detail.get("error", {}).get("errors", [])
                        reason = errors[0].get("reason", "") if errors else ""
                    except Exception:
                        pass
                # Belt and braces: a 429 from this API is a quota response
                # whatever the body parses to.
                if not reason and e.resp and e.resp.status == 429:
                    reason = "rateLimitExceeded"
                if reason in QUOTA_REASONS:
                    logger.error(
                        f"YouTube quota exceeded ({reason}). "
                        f"Upload will be retried after quota resets."
                    )
                    if strict and getattr(request, "resumable_uri", None):
                        # The session is open and may hold the video: probe it once the quota
                        # is back, never upload again on a guess.
                        raise UploadSessionUnknownError(
                            f"quota exceeded mid-upload ({reason})",
                            retry_after=seconds_to_quota_reset(),
                        ) from e
                    raise YouTubeQuotaError(reason) from e
                logger.error(f"Upload failed with error: {e}")
                if strict and getattr(request, "resumable_uri", None):
                    # The session is open: the bytes may have arrived (a lost answer to the
                    # last chunk). Probe it later rather than call the upload failed.
                    raise UploadSessionUnknownError(
                        f"upload interrupted: {e}",
                        retry_after=_retry_after(getattr(e, "resp", None)),
                    ) from e
                return None
            except Exception as e:
                logger.error(f"Unexpected error during upload: {e}")
                if strict and getattr(request, "resumable_uri", None):
                    raise UploadSessionUnknownError(f"upload interrupted: {e}") from e
                return None

            total_time = time.time() - start_time
            logger.info("Upload completed")
            if strict and not (
                isinstance(response, dict) and str(response.get("id") or "").strip()
            ):
                # YouTube answered the last chunk without a video: what became of the bytes
                # is unknown. The session is probed later.
                raise UploadSessionUnknownError("upload finished without a video id")
            if response:
                video_id = response["id"]
                logger.info(f"Upload transferred: {title} (ID: {video_id})")
                logger.info(f"Upload completed in {total_time:.1f}s")
                if on_video_id is not None:
                    try:
                        on_video_id(video_id)
                    except Exception as cb_exc:
                        logger.warning("on_video_id callback raised: %s", cb_exc)

                # A returned id does not mean the video survived -- YouTube can
                # accept an upload and then destroy it. Confirm before telling
                # the caller this game is safely on YouTube.
                settled = self._confirm_upload_settled(video_id)
                if settled == "unknown" and strict:
                    raise UploadSessionUnknownError(
                        f"couldn't learn whether YouTube kept {video_id}"
                    )
                if settled == "unknown":
                    # A game: insert returned an id, so keep it rather than upload the whole
                    # game again as a likely duplicate.
                    settled = "present"
                if settled == "discarded":
                    logger.error(
                        "YouTube accepted and then DISCARDED %s (ID: %s). "
                        "The video no longer exists and was not uploaded. "
                        "Not recording it; the game will be retried.",
                        title,
                        video_id,
                    )
                    return None
                if settled == "present":
                    logger.warning(
                        "Video %s still transcoding after %ds; recorded as uploaded, "
                        "and published only once YouTube says it plays.",
                        video_id,
                        UPLOAD_SETTLE_TIMEOUT_SECONDS,
                    )
                logger.info(f"Successfully uploaded video: {title} (ID: {video_id})")

                # Add to playlist only once we believe the video exists.
                if playlist_id:
                    self.add_video_to_playlist(video_id, playlist_id)

                return video_id
            else:
                logger.error("Upload completed but no response received")
                return None

        except YouTubeQuotaError:
            # MUST propagate. YouTubeQuotaError is an Exception, so the broad
            # handler below used to swallow it and return None -- the caller
            # then saw a generic failure, the queue processor's quota-deferral
            # branch never ran, and the uploader retried every ~12s forever.
            # Measured 2026-08-04: ~300 rejected calls an hour, all day,
            # unaffected by adding 429 detection upstream because the raise
            # never escaped this method.
            raise
        except YouTubeUploadRejectedError:
            raise  # permanent: the queue fails the item instead of retrying
        except (UploadSessionUnknownError, UploadAbortedError):
            raise  # the upload may exist, or the caller stopped it: never go on on a guess
        except Exception as e:
            logger.error(f"Error uploading video {video_path}: {e}")
            return None

    def find_playlist_by_name(self, name: str) -> str | None:
        """Find a playlist by name.

        Args:
            name: Name of the playlist to find

        Returns:
            str: Playlist ID if found, None otherwise
        """
        if not self.youtube:
            if not self.authenticate():
                logger.error("Failed to authenticate with YouTube API")
                return None

        try:
            # Get all playlists for the authenticated user
            request = self.youtube.playlists().list(
                part="snippet", mine=True, maxResults=50
            )

            while request:
                response = request.execute()

                for playlist in response["items"]:
                    if playlist["snippet"]["title"] == name:
                        playlist_id = playlist["id"]
                        logger.info(f"Found playlist '{name}' with ID: {playlist_id}")
                        return playlist_id

                # Check if there are more results
                request = self.youtube.playlists().list_next(request, response)

            logger.info(f"Playlist '{name}' not found")
            return None

        except Exception as e:
            logger.error(f"Error searching for playlist '{name}': {e}")
            return None

    def create_playlist(
        self, name: str, description: str = "", privacy_status: str = "unlisted"
    ) -> str | None:
        """Create a new playlist.

        Args:
            name: Name of the playlist
            description: Description of the playlist
            privacy_status: Privacy status (private, unlisted, public)

        Returns:
            str: Playlist ID if created successfully, None otherwise
        """
        if not self.youtube:
            if not self.authenticate():
                logger.error("Failed to authenticate with YouTube API")
                return None

        try:
            request = self.youtube.playlists().insert(
                part="snippet,status",
                body={
                    "snippet": {"title": name, "description": description},
                    "status": {"privacyStatus": privacy_status},
                },
            )

            response = request.execute()
            playlist_id = response["id"]
            logger.info(f"Created playlist '{name}' with ID: {playlist_id}")
            return playlist_id

        except Exception as e:
            logger.error(f"Error creating playlist '{name}': {e}")
            return None

    def get_or_create_playlist(
        self, name: str, description: str = "", privacy_status: str = "unlisted"
    ) -> str | None:
        """Get an existing playlist by name or create a new one.

        Args:
            name: Name of the playlist
            description: Description for the playlist if it needs to be created
            privacy_status: Privacy status for the playlist if it needs to be created

        Returns:
            str: Playlist ID if found or created successfully, None otherwise
        """
        playlist_id = self.find_playlist_by_name(name)
        if playlist_id:
            logger.info(f"Found existing playlist: {name} (ID: {playlist_id})")
            return playlist_id

        # Playlist not found, create it
        return self.create_playlist(name, description, privacy_status)

    def add_video_to_playlist(self, video_id: str, playlist_id: str) -> bool:
        """Add a video to a playlist.

        Args:
            video_id: The ID of the video to add
            playlist_id: The ID of the playlist to add the video to

        Returns:
            bool: True if the video was added successfully, False otherwise
        """
        if not self.youtube:
            if not self.authenticate():
                logger.error("Failed to authenticate with YouTube API")
                return False

        try:
            # Add the video to the playlist
            request = self.youtube.playlistItems().insert(
                part="snippet",
                body={
                    "snippet": {
                        "playlistId": playlist_id,
                        "resourceId": {"kind": "youtube#video", "videoId": video_id},
                    }
                },
            )

            request.execute()
            logger.info(f"Added video {video_id} to playlist {playlist_id}")
            return True

        except HttpError as e:
            logger.error(f"Error adding video to playlist: {e}")
            return False


def format_video_title(match_info, file_path: str, group_dir: str) -> str:
    """Format the video title according to the specified format.

    Args:
        match_info: MatchInfo object containing team names and location
        file_path: Path to the video file
        group_dir: Path to the group directory

    Returns:
        str: Formatted video title
    """
    # Extract date from group directory name (format: YYYY.MM.DD-HH.MM.SS)
    try:
        dir_name = os.path.basename(group_dir)
        date_part = dir_name.split("-")[0]  # YYYY.MM.DD
        date_obj = datetime.strptime(date_part, "%Y.%m.%d")
        formatted_date = date_obj.strftime("%m-%d-%Y")
    except Exception:
        # Fallback to current date if parsing fails
        formatted_date = datetime.now().strftime("%m-%d-%Y")

    # Base title format: "<my_team_name> vs <opponent_team_name> (<location>) MM-DD-YYYY"
    base_title = f"{match_info.my_team_name} vs {match_info.opponent_team_name} ({match_info.location}) {formatted_date}"

    # Check if this is a raw file
    if "-raw.mp4" in file_path:
        return f"{base_title} raw"

    return base_title


def get_playlist_name_from_mapping(
    team_name: str, config: configparser.ConfigParser
) -> str | None:
    """
    Get the base playlist name for a team from the config mapping.

    Args:
        team_name: The name of the team.
        config: The application config.

    Returns:
        The base playlist name, or None if not found.
    """
    if not config.has_section("YOUTUBE_PLAYLIST_MAPPING"):
        return None

    mapping = config["YOUTUBE_PLAYLIST_MAPPING"]
    return mapping.get(team_name) or mapping.get("Default")


def upload_group_videos(
    group_dir: str,
    credentials_file: str,
    token_file: str,
    processed_playlist_name: str | None = None,
    raw_playlist_name: str | None = None,
    privacy_status: str = "private",
) -> bool:
    """
    Uploads all videos in a group directory to YouTube.

    This function only handles the actual YouTube upload process.
    Playlist coordination and user interaction should be handled by the caller.

    Args:
        group_dir: The directory containing the videos and match_info.ini.
        credentials_file: Path to the YouTube API credentials file.
        token_file: Path to the YouTube API token file.
        processed_playlist_name: Name of playlist for processed videos (optional).
        raw_playlist_name: Name of playlist for raw videos (optional).
        privacy_status: Privacy status for uploaded videos.

    Returns:
        True if all uploads were successful, False otherwise.
    """
    match_info_path = os.path.join(group_dir, "match_info.ini")
    if not os.path.exists(match_info_path):
        logger.error(f"match_info.ini not found in {group_dir}")
        return False

    match_info = MatchInfo.from_file(match_info_path)
    if not match_info:
        logger.error(f"Could not load match info from {match_info_path}")
        return False

    uploader = YouTubeUploader(credentials_file, token_file)

    # Processed (trimmed) video
    processed_video_path = os.path.join(group_dir, "combined_trimmed.mp4")
    if os.path.exists(processed_video_path):
        logger.info(f"Uploading processed video: {processed_video_path}")
        title = match_info.get_youtube_title("processed")
        description = match_info.get_youtube_description("processed")
        playlist_id = None

        if processed_playlist_name:
            playlist_id = uploader.get_or_create_playlist(
                processed_playlist_name, description
            )

        success = uploader.upload_video(
            processed_video_path,
            title,
            description,
            privacy_status=privacy_status,
            playlist_id=playlist_id,
        )

        if not success:
            logger.error(f"Failed to upload processed video: {processed_video_path}")
            return False

    # Raw (untrimmed) video
    raw_video_path = os.path.join(group_dir, "combined.mp4")
    if os.path.exists(raw_video_path):
        logger.info(f"Uploading raw video: {raw_video_path}")
        title = match_info.get_youtube_title("raw")
        description = match_info.get_youtube_description("raw")
        playlist_id = None

        if raw_playlist_name:
            playlist_id = uploader.get_or_create_playlist(
                raw_playlist_name, description
            )

        success = uploader.upload_video(
            raw_video_path,
            title,
            description,
            privacy_status=privacy_status,
            playlist_id=playlist_id,
        )

        if not success:
            logger.error(f"Failed to upload raw video: {raw_video_path}")
            return False

    return True
