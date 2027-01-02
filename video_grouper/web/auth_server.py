"""Soccer-cam's local web app: dashboard, TTT sign-in, YouTube connect.

TTT sign-in is TTT's own browser flow; soccer-cam knows only TTT's API URL.
``/login`` sends the browser to ``{api}/api/device-auth/start`` with a PKCE
challenge and a loopback ``redirect_uri`` (``/ttt/callback`` on this server).
The user signs in on TTT's site and approves the device; TTT redirects back
with a one-time code, which ``/ttt/callback`` redeems for this install's own
session (``TTTApiClient.complete_sign_in``) and writes
an endpoint-specific session under ``shared_data/ttt/`` for the rest of the pipeline.

The dashboard at ``/`` shows auth state, pipeline queue sizes, camera
connectivity, and per-game progress. Live state (queues, cameras) comes
from a ``status_provider`` callable supplied by the orchestrator;
per-game state is read directly from disk so the dashboard works in
unit tests too.

Trust model: unauthenticated. Default bind is localhost; anyone who can
reach the port is treated as the signed-in TTT user.
"""

import contextlib
import html
import json
import logging
import re
import secrets
import sys
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from video_grouper.api_integrations.ttt_api import (
    TTTApiClient,
    TTTApiError,
    _decode_jwt_payload,
    read_saved_session,
    resolve_api_base_url,
    saved_session_path,
)
from video_grouper.models.directory_state import (
    DirectoryState,
    SkipDownloadError,
    list_stuck_downloads,
    skip_download,
)
from video_grouper.pipeline import field_outline, field_setup
from video_grouper.task_processors.services import split_recording
from video_grouper.task_processors.services.confirmed_games import ConfirmedGamesService
from video_grouper.utils import older_recordings
from video_grouper.utils.config import TTTConfig
from video_grouper.utils.private_files import write_private
from video_grouper.utils.service_access import cannot_save_in
from video_grouper.utils.tray_presence import tray_is_running, tray_lock_path
from video_grouper.web import (
    camera_edit,
    camera_names,
    field_page,
    folder_list,
    game_details,
    games_picker,
    outline_page,
    overview,
    stills,
    waiting_page,
)
from video_grouper.web import chrome as _chrome
from video_grouper.web.auth_status import clear_auth_needed, list_auth_needed
from video_grouper.web.same_origin import LOOPBACK_HOSTS, protect

logger = logging.getLogger(__name__)

# Game group directory format from camera_poller.py / DirectoryState.
_GAME_DIR_RE = re.compile(r"^\d{4}\.\d{2}\.\d{2}-\d{2}\.\d{2}\.\d{2}$")

# How long a dashboard result message (?flash=...) stays readable.
_FLASH_TTL_S = 120

_DASHBOARD_BODY = """\
<main class="shell shell--rail">

<aside class="rail">
  <h2>On this page</h2>
  <ul>
    <li><a href="#overview">Overview</a></li>
    <li><a href="#games">Games</a></li>
    <li><a href="#cameras">Cameras</a></li>
    <li><a href="#youtube">YouTube</a></li>
    <li><a href="#auth">Team Tech Tools</a></li>
    <li><a href="#updates">Updates</a></li>
    <li><a href="#advanced">Advanced</a></li>
  </ul>
</aside>

<div>
<div class="page-header">
  <div>
    <h1>Status</h1>
  </div>
</div>

__FLASH_BANNER__
__OVERVIEW__
__TEAM_GAME_NOTICE__

<section class="panel" id="games">
<h2>Games</h2>
__GAMES_LIST__
</section>

__STUCK_NOW__

<section class="panel" id="cameras">
<h2>Cameras</h2>
__CAMERAS_BLOCK__
</section>

<section class="panel" id="youtube">
<h2>YouTube</h2>
__YOUTUBE_BLOCK__
</section>

<section class="panel" id="auth">
<h2>Team Tech Tools</h2>
__AUTH_BLOCK__
</section>

<section class="panel" id="updates">
<h2>Updates</h2>
__UPDATES_BLOCK__
</section>

<details class="advanced" id="advanced">
<summary>Advanced</summary>
<p class="muted">Info for finding problems, and controls you rarely need.</p>
__AUTH_FLAGS_BANNER__
__DETECTION_CPU_BANNER__

<section class="panel" id="game-controls">
<h2>Process a game again</h2>
__GAMES_BLOCK__
</section>

__STUCK_NONE__

<section class="panel" id="pipeline">
<h2>Work in progress</h2>
__QUEUES_BLOCK__
</section>

<section class="panel" id="tray">
<h2>The icon by the clock</h2>
__TRAY_BLOCK__
</section>
</details>

</div>
</main>
"""

_STUCK_PANEL = """<section class="panel" id="downloads">
<h2>Downloads that keep failing</h2>
{}
</section>"""


def _fill_dashboard(parts: dict[str, str], stuck: list[dict]) -> str:
    """The Status page's body. Failing downloads are shown at once when there are
    any, and under Advanced when there are none."""
    panel = _STUCK_PANEL.format(_render_stuck_downloads_section(stuck))
    parts = {
        **parts,
        "STUCK_NOW": panel if stuck else "",
        "STUCK_NONE": "" if stuck else panel,
    }
    body = _DASHBOARD_BODY
    for name, value in parts.items():
        body = body.replace(f"__{name}__", value)
    return body


def _capture_state(status: dict | None) -> str:
    """Derive the tally state from live pipeline status.

    The tally claims the appliance is capturing, so it is derived from work
    actually in flight -- never from "a camera exists". Unknown status means
    ``idle``: a strip that cannot see the pipeline must not imply recording.
    """
    if not status:
        return "idle"

    cameras = status.get("cameras") or []
    if any(c.get("connected") is False for c in cameras):
        return "error"

    queue_sizes = status.get("queue_sizes") or {}
    in_flight = sum(
        count
        for name, count in queue_sizes.items()
        if isinstance(count, int) and "download" in str(name).lower()
    )
    if in_flight > 0:
        return "recording"

    if any(c.get("connected") is True for c in cameras):
        return "armed"
    return "idle"


def _error_page(message: str) -> str:
    """Render a sign-in failure. ``message`` is escaped by the caller."""
    return _chrome.notice_page(
        "Sign-in failed",
        "Sign-in failed",
        f'<p class="muted">{message}</p><p><a href="/">Back to status</a></p>',
        tone="bad",
    )


def auto_claim_camera_manager(client: TTTApiClient) -> None:
    """After a successful TTT sign-in, claim camera-manager for the user's teams.

    POSTs ``/api/internal/device-link/register-camera-manager``, which is
    idempotent on the server and creates any missing camera_managers rows: every
    team the signed-in user is approved on, including one approved since an
    earlier claim (an account already managing team A, now approved for B).

    All failures are swallowed and logged at WARNING -- this must never block
    sign-in. The setup wizard calls it again when it finds no managed teams, so
    a claim that failed here (TTT briefly unreachable) is retried there.
    """
    if not client.has_session():
        logger.debug("Skipping camera-manager auto-claim: client not authenticated")
        return
    try:
        rows = client.register_as_camera_manager()
    except TTTApiError as exc:
        logger.warning("Camera-manager auto-claim failed: %s", exc)
        return
    except Exception as exc:  # noqa: BLE001 -- best-effort
        logger.warning("Camera-manager auto-claim raised: %s", exc)
        return
    logger.info("Camera-manager auto-claim returned %d row(s)", len(rows))


# In-memory OAuth state store for the YouTube flow. Maps an
# unguessable random ``state`` token to the wizard's chosen
# ``storage_path`` (so the callback writes ``token.json`` to the
# right place even when the wizard's storage_path doesn't match the
# service's current config) and the URL to redirect to after success.
# Entries expire after 10 minutes to bound memory growth on abandoned
# attempts and prevent stale state-token replay.
_YT_STATE_TTL_SECONDS = 600
_yt_oauth_states: dict[str, dict] = {}


# TTT sign-in attempts: ``state`` -> PKCE verifier, redirect URI and where to
# land afterwards. Same TTL as the YouTube flow.
_ttt_sign_in_states: dict[str, dict] = {}


def _ttt_states_gc() -> None:
    cutoff = time.time() - _YT_STATE_TTL_SECONDS
    for k in [k for k, v in _ttt_sign_in_states.items() if v["created_at"] < cutoff]:
        _ttt_sign_in_states.pop(k, None)


def _yt_states_gc() -> None:
    """Drop OAuth state entries older than the TTL."""
    cutoff = time.time() - _YT_STATE_TTL_SECONDS
    stale = [k for k, v in _yt_oauth_states.items() if v["created_at"] < cutoff]
    for k in stale:
        _yt_oauth_states.pop(k, None)


def _read_youtube_status(token_file: Path) -> dict:
    """Summarize the current state of ``<storage>/youtube/token.json``.

    Mirrors :func:`_read_status` for the TTT case but pulls from
    google-auth's serialized credential format (``client_id``,
    ``client_secret``, ``refresh_token``, ``token``, ``expiry``,
    ``scopes``).
    """
    empty = {"authorized": False, "expires_at": None, "identity": None}
    if not token_file.exists():
        return empty
    try:
        data = json.loads(token_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read youtube token: %s", exc)
        return empty
    if not data.get("refresh_token"):
        return empty
    expiry_iso = data.get("expiry")
    expires_at: int | None = None
    if expiry_iso:
        try:
            # google-auth writes naive ISO timestamps in UTC.
            expires_at = int(
                datetime.fromisoformat(expiry_iso.replace("Z", "+00:00"))
                .replace(tzinfo=UTC if expiry_iso.endswith("Z") else None)
                .timestamp()
            )
        except (ValueError, TypeError):
            expires_at = None
    # token.json doesn't carry the user's email; ``client_id`` is the
    # nearest stable identifier and helps the user spot which OAuth
    # client they're authorized under (matters when comparing against
    # client_secret.json from a different GCP project).
    return {
        "authorized": True,
        "expires_at": expires_at,
        "identity": data.get("client_id"),
    }


def _read_status(token_file: Path, api_base_url: str) -> dict:
    """Read tokens.json from disk and summarize auth state.

    Returns ``identity`` (email when the JWT carries one, else ``sub``)
    alongside the raw fields so callers can show a readable label.
    """
    empty = {
        "authenticated": False,
        "user_id": None,
        "email": None,
        "identity": None,
        "expires_at": None,
    }
    data = read_saved_session(token_file, api_base_url)
    if data is None:
        return empty

    access_token = data.get("access_token")
    expires_at = data.get("expires_at")
    if not access_token or not expires_at:
        return empty

    user_id: str | None = None
    email: str | None = None
    try:
        payload = _decode_jwt_payload(access_token)
        user_id = payload.get("sub")
        email = payload.get("email")
    except (ValueError, KeyError) as exc:
        logger.warning("Failed to decode tokens.json JWT: %s", exc)

    # The access token lives an hour; a stored refresh token keeps the install
    # signed in (the client refreshes on its next call).
    authenticated = bool(data.get("refresh_token")) or time.time() < float(expires_at)
    return {
        "authenticated": authenticated,
        "user_id": user_id,
        "email": email,
        "identity": email or user_id,
        "expires_at": int(float(expires_at)),
    }


def _scan_games(storage_path: Path) -> list[dict]:
    """Walk storage_path for game directories and read their state.json."""
    if not storage_path.is_dir():
        return []
    games: list[dict] = []
    for child in storage_path.iterdir():
        if not child.is_dir() or not _GAME_DIR_RE.match(child.name):
            continue
        state_file = child / "state.json"
        if not state_file.exists():
            continue
        try:
            data = json.loads(state_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        current_strength: str | None = None
        reproc_path = child / "reprocess_request.json"
        if reproc_path.exists():
            try:
                rd = json.loads(reproc_path.read_text(encoding="utf-8"))
                if isinstance(rd, dict):
                    current_strength = rd.get("stabilization_strength")
            except (json.JSONDecodeError, OSError):
                pass
        from video_grouper.pipeline.reprocess import (
            is_pipeline_running,
            pipeline_step_statuses,
        )

        games.append(
            {
                "name": child.name,
                "status": data.get("status", "pending"),
                "error_message": data.get("error_message"),
                "files_count": len(data.get("files", {})),
                "current_strength": current_strength,
                "running": is_pipeline_running(child),
                "pipeline_steps": pipeline_step_statuses(child),
                "outline": field_outline.state(child),
                "needs_field_size": _needs_field_size(child, data.get("status")),
                "without_field_size": bool(
                    field_setup.read_answer(child).get("without_size")
                ),
                "has_schedule_choice": bool(data.get("ttt_shared_game")),
                "game_review_required": bool(data.get("ttt_game_review_required")),
                "match_info_populated": data.get("status") == "combined"
                and _match_info_populated(child, storage_path),
            }
        )
    games.sort(key=lambda g: g["name"], reverse=True)
    return games


def _needs_field_size(group: Path, status: str | None) -> bool:
    """It goes on once someone says how big the field is."""
    from video_grouper.pipeline.reprocess import QUEUED_REPROCESS_STATUS

    return status in ("trimmed", QUEUED_REPROCESS_STATUS) and field_setup.is_waiting(
        group
    )


def _match_info_populated(group: Path, storage_path: Path) -> bool:
    from video_grouper.models import MatchInfo
    from video_grouper.utils.paths import get_match_info_path

    path = get_match_info_path(str(group), str(storage_path))
    info = MatchInfo.from_file(path) if Path(path).exists() else None
    return bool(info and info.is_populated())


def _fmt_ts(ts: int | None) -> str:
    if not ts:
        return "—"
    return datetime.fromtimestamp(int(ts), tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _sign_in_again(storage: Path, provider: str) -> tuple[str, str] | None:
    """Where to sign in to *provider* again, and what the button says. Only YouTube
    has such a page; the others are only named."""
    if provider != "youtube":
        return None
    from video_grouper.web.youtube_connect import youtube_connection

    conn = youtube_connection(storage)
    if conn["connected"] and not conn["quota_project"]:
        return "/auth/youtube/quota", "Set up YouTube quota"
    if conn["connected"] or (
        conn["available"] and not (storage / "youtube" / "client_secret.json").exists()
    ):
        return "/auth/youtube/connect", "Reconnect YouTube"
    return "/auth/youtube/start", "Re-authenticate"


def _waiting_for_me(
    storage: Path, games: list[dict], *, shared_routing: bool
) -> dict[str, overview.Need]:
    """By name, the games that only go on once the person has answered."""
    size = {
        g["name"]: overview.Need(
            "tell Soccer-Cam how big the field is.",
            f"/recordings/{quote(g['name'])}/field",
            "Add the field size",
        )
        for g in games
        if g.get("needs_field_size")
    }
    if shared_routing:
        return size | {
            g["name"]: overview.Need(
                "choose which game this is.",
                f"/recordings/{quote(g['name'])}/game",
                "Choose game",
            )
            for g in games
            if g["status"] == "combined" and g.get("game_review_required")
        }
    return size | {
        name: overview.Need(
            "tell Soccer-Cam who played.",
            f"/recordings/{quote(name)}/details",
            "Say who played",
        )
        for name in game_details.waiting_games(storage)
    }


def _needs(
    storage: Path,
    *,
    waiting: dict[str, overview.Need],
    stuck: list[dict],
    sound_failed: list[str],
    youtube_problem: bool,
    signed_out: bool,
    update_ready: bool,
) -> list[overview.Need]:
    """Everything that waits for the person, for the top of the Status page."""
    needs = [
        overview.Need(f"{overview.when(name)}: {need.text}", need.href, need.label)
        for name, need in waiting.items()
    ]
    flagged = {str(f.get("provider")) for f in list_auth_needed(storage)}
    for provider in sorted(flagged):
        href, _ = _sign_in_again(storage, provider) or ("#advanced", "")
        name = {"youtube": "YouTube", "ttt": "Team Tech Tools"}.get(provider, provider)
        needs.append(
            overview.Need(f"{name} needs you to sign in again.", href, "Sign in")
        )
    if youtube_problem and "youtube" not in flagged:
        needs.append(
            overview.Need("YouTube needs your attention.", "#youtube", "Show it")
        )
    if signed_out and "ttt" not in flagged:
        needs.append(
            overview.Need("You're signed out of Team Tech Tools.", "/login", "Sign in")
        )
    if stuck:
        needs.append(
            overview.Need("A recording won't download.", "#downloads", "Show it")
        )
    for name in sound_failed:
        needs.append(
            overview.Need(
                "Soccer-Cam couldn't change your camera's sound setting. Change it "
                "in your camera's own app.",
                f"/config/camera?name={quote(name)}",
                "Show it",
            )
        )
    if update_ready:
        needs.append(
            overview.Need("A Soccer-Cam update is ready.", "#updates", "Show it")
        )
    return needs


def _render_auth_flags_banner(storage: Path) -> str:
    """Render a banner if any provider has flagged itself for re-auth."""
    flags = list_auth_needed(storage)
    if not flags:
        return ""
    rows = []
    for f in flags:
        provider_raw = f.get("provider", "?")
        provider = html.escape(provider_raw)
        msg = html.escape(f.get("last_error", ""))
        since = html.escape(f.get("since", ""))
        action = _sign_in_again(storage, provider_raw)
        cta = (
            f' <a class="btn btn-ghost" href="{action[0]}">{action[1]}</a>'
            if action
            else ""
        )
        rows.append(
            f"<li><strong>{provider}</strong> &mdash; "
            f"<code>{msg}</code> "
            f'<span class="muted">(since {since})</span>{cta}</li>'
        )
    return (
        '<div class="banner">'
        "<strong>One or more providers need interactive sign-in:</strong>"
        f'<ul style="margin: 0.5rem 0 0 1.2rem; padding: 0;">{"".join(rows)}</ul>'
        "</div>"
    )


def _render_detection_cpu_banner(storage: Path) -> str:
    """Render a banner while the latest ball detection ran on the CPU although a
    GPU provider was asked for (``ball_detect_execution.json``)."""
    from video_grouper.inference import execution_report

    status = execution_report.read(storage)
    if not status or not status.get("gpu_fallback"):
        return ""
    recording = html.escape(str(status.get("recording", "")))
    since = html.escape(str(status.get("at", "")))
    warning = html.escape(str(status.get("warning", "")))
    spf = status.get("seconds_per_detected_frame") or status.get("first_frame_seconds")
    speed = (
        f" Measured: {float(spf):.1f} s per detected frame."
        if isinstance(spf, int | float)
        else ""
    )
    return (
        '<div class="banner">'
        "<strong>The last ball detection ran on the CPU, not the GPU.</strong> "
        f"{warning}{speed} "
        f'<span class="muted">({recording}, {since})</span>'
        "</div>"
    )


_YT_UPLOAD_FORM = """
<details class="auth-details">
<summary>Upload a different client_secret.json</summary>
<form method="post" action="/auth/youtube/upload-credentials"
      enctype="multipart/form-data" class="auth-form">
<label>client_secret.json from your GCP OAuth Desktop client
<input type="file" name="client_secret" accept="application/json" required>
</label>
<button class="btn" type="submit">Upload</button>
</form>
</details>
"""

_YT_BOOTSTRAP_HELP = """
<p class="muted">YouTube uploads need a one-time setup: create your own
GCP project + OAuth Desktop client (so your daily upload quota is
yours, not shared) and drop the downloaded
<code>client_secret.json</code> here. The
<a href="/setup/youtube">setup wizard's YouTube step</a> walks through
the GCP Console clicks.</p>
"""


def _render_updates_section(snapshot: Any | None) -> str:
    """The dashboard's Updates panel: version, the auto-update setting, the
    last check, and a button that runs one check now.

    The button matters most when automatic updates are off: then no check
    runs unless the user asks for one here. ``snapshot`` is the update
    processor's ``UpdateStatus``; None when this process runs no update
    checks (tests, standalone runs)."""
    if snapshot is None:
        return '<p class="muted">Update checks are not running in this process.</p>'
    mode = (
        "on: checked at startup and every hour"
        if snapshot.auto_update
        else "off: checked only when you press the button below"
    )
    rows = [
        f"<p>Version <code>{html.escape(str(snapshot.current_version))}</code>. "
        f"Automatic updates are {mode} "
        '(change it in <a href="/config#APP.auto_update">Settings</a>).</p>'
    ]
    if snapshot.currently_checking:
        rows.append("<p>Checking for updates now.</p>")
    elif snapshot.last_check_at:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(snapshot.last_check_at))
        outcome = snapshot.last_check_outcome or "unknown"
        if outcome == "skipped":  # there was nothing newer
            outcome = "up to date"
        rows.append(
            f'<p class="muted">Last check: {html.escape(when)}, '
            f"{html.escape(outcome)}.</p>"
        )
    if snapshot.last_check_error:
        rows.append(
            f'<p class="warn">Last check failed: '
            f"{html.escape(str(snapshot.last_check_error))}</p>"
        )
    if snapshot.pending_version and not getattr(snapshot, "can_install", True):
        from video_grouper.task_processors.update_check_processor import (
            UPDATE_ELSEWHERE_HINT,
        )

        rows.append(
            f"<p>Version <code>{html.escape(str(snapshot.pending_version))}</code> "
            f"is available. {html.escape(UPDATE_ELSEWHERE_HINT)}</p>"
        )
    elif snapshot.pending_version and snapshot.pending_download_path:
        rows.append(
            f"<p>Version <code>{html.escape(str(snapshot.pending_version))}</code> "
            "is downloaded and ready. Install it from the tray icon's "
            "<em>Install Update</em>.</p>"
        )
    elif snapshot.pending_version:
        # Found while work was running, so not downloaded yet.
        rows.append(
            f"<p>Version <code>{html.escape(str(snapshot.pending_version))}</code> "
            "is available. It downloads once no work is running"
            + (
                "."
                if snapshot.auto_update
                else "; press <em>Check for updates now</em> again then."
            )
            + "</p>"
        )
    disabled = " disabled" if snapshot.currently_checking else ""
    rows.append(
        '<form method="post" action="/updates/check">'
        f'<button class="btn" type="submit"{disabled}>Check for updates now</button>'
        "</form>"
    )
    return "\n".join(rows)


def _render_tray_section(storage: Path, running: bool | None) -> str:
    """Render a "Tray" status section on the dashboard.

    ``running`` is what ``tray_is_running`` says; None when it cannot tell. The
    log is only shown: a tray with nothing to do writes nothing for hours, and
    so may one that is busy with a long job.

    The tray writes to ``<storage>/logs/video_grouper_tray.log``, beside the
    service's own log. There is none before the tray has taken over the storage
    folder, or if it could not write there (it then logs under LOCALAPPDATA).
    """
    log_path = storage / "logs" / "video_grouper_tray.log"
    start_it = (
        '<p class="muted">It starts when you sign in to Windows. To start it now, '
        "open Soccer-Cam from the Start menu.</p>"
    )
    if running:
        state = '<p><span class="status-dot on"></span>Running</p>'
    elif running is None:
        state = '<p><span class="status-dot off"></span>Last messages:</p>'
    else:
        state = (
            '<p><span class="status-dot bad"></span>The Soccer-Cam icon by the clock '
            f"isn't running.</p>{start_it}"
        )
    if not log_path.exists():
        if running:
            return state
        if sys.platform != "win32":
            return (
                '<p class="muted">The Soccer-Cam icon by the clock is only for '
                "Windows. Nothing is missing here.</p>"
            )
        return (
            '<p><span class="status-dot off"></span>The Soccer-Cam icon by the '
            f"clock hasn't started yet.</p>{start_it}"
        )
    try:
        # Last 20 lines is enough to spot recent activity / errors
        # without flooding the dashboard. Tail the file by reading
        # backwards rather than loading it all into memory — these
        # logs grow fast under DEBUG.
        with open(log_path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            chunk = 8192
            data = b""
            while size > 0 and data.count(b"\n") < 25:
                read = min(chunk, size)
                size -= read
                f.seek(size)
                data = f.read(read) + data
            lines = data.decode("utf-8", errors="replace").splitlines()[-20:]
    except OSError as exc:
        return (
            '<p class="warn"><span class="status-dot bad"></span>Could not '
            f"read tray log: {html.escape(str(exc))}</p>"
        )
    body = "\n".join(html.escape(line) for line in lines)
    return (
        f"{state}"
        f'<p class="muted">Log: <code>{html.escape(str(log_path))}</code></p>'
        f'<pre style="background:var(--color-bg-tertiary);padding:12px;'
        f"overflow-x:auto;font-size:0.78rem;line-height:1.35;max-height:280px;"
        f'overflow-y:auto;">{body}</pre>'
    )


def _render_team_game_notice(config_path: Path | None) -> str:
    """Explain, once, that team games now upload with their own visibility
    (set by the config upgrade on installs already sharing with a team)."""
    if config_path is None:
        return ""
    try:
        from video_grouper.utils.config import load_config

        youtube = load_config(config_path).youtube
    except Exception as exc:  # noqa: BLE001 -- the dashboard must still render
        logger.debug("could not read the team game notice: %s", exc)
        return ""
    if youtube.team_game_notice != "pending" or not youtube.enabled:
        # Shown once YouTube uploads are on, whenever that is.
        return ""
    from video_grouper.web.setup.router import team_sharing_note

    return (
        '<div class="banner">'
        "<strong>Team games now upload to YouTube as "
        f"{html.escape(youtube.team_game_privacy.capitalize())}.</strong> "
        + team_sharing_note(youtube.team_game_privacy, youtube.privacy_status)
        .removeprefix("<p>")
        .removesuffix("</p>")
        + " Videos already on YouTube keep their visibility."
        '<form method="post" action="/notices/team-game-privacy" class="inline">'
        '<button type="submit" class="btn btn-sm btn-ghost">Got it</button>'
        "</form></div>"
    )


def _youtube_uploads_enabled(config_path: Path | None) -> bool:
    """Is [YOUTUBE] enabled in config? False if it cannot be determined."""
    if config_path is None:
        return False
    try:
        from video_grouper.utils.config import load_config

        return bool(load_config(config_path).youtube.enabled)
    except Exception as exc:
        logger.debug("could not read youtube.enabled: %s", exc)
        return False


def _youtube_credentials_problem(storage: Path) -> str | None:
    """Why the stored credentials cannot be used, or None if they are fine.

    _read_youtube_status only inspects the token *file*, so a refresh token
    that Google has since expired or revoked still reads as "authorized".
    This actually attempts the refresh, which is the only way to know.
    """
    try:
        from video_grouper.utils.youtube_upload import ensure_valid_token

        yt_dir = storage / "youtube"
        ok, message = ensure_valid_token(
            str(yt_dir / "client_secret.json"), str(yt_dir / "token.json")
        )
        return None if ok else message
    except Exception as exc:
        return f"Could not validate the stored credentials: {exc}"


# The dashboard reloads every 10 s; probing YouTube on every load would spend
# quota all day for a value that changes about once in a channel's life.
_LONG_UPLOAD_STATUS_TTL_SECONDS = 15 * 60
_long_upload_status_cache: dict[str, tuple[float, float, str | None]] = {}


def _cached_long_uploads_status(storage: Path) -> str | None:
    """longUploadsStatus, re-read at most every 15 min or when the token file
    changes (a re-authorization may be a different channel)."""
    from video_grouper.utils.youtube_upload import YouTubeUploader

    yt_dir = storage / "youtube"
    token = yt_dir / "token.json"
    key = str(token)
    mtime = token.stat().st_mtime if token.exists() else 0.0
    hit = _long_upload_status_cache.get(key)
    if (
        hit
        and hit[1] == mtime
        and time.monotonic() - hit[0] < _LONG_UPLOAD_STATUS_TTL_SECONDS
    ):
        return hit[2]
    state = YouTubeUploader(
        credentials_file=str(yt_dir / "client_secret.json"),
        token_file=str(token),
    ).get_long_uploads_status()
    # Re-stat: the probe may have refreshed (rewritten) the token file.
    mtime = token.stat().st_mtime if token.exists() else 0.0
    _long_upload_status_cache[key] = (time.monotonic(), mtime, state)
    return state


def _render_long_upload_warning(storage: Path) -> str:
    """Warn if this channel cannot keep a full-length game.

    An unverified channel caps at 15 minutes, and YouTube does not refuse the
    upload -- it accepts it and then destroys the video. Uploads are held
    rather than lost (see YouTubeChannelNotVerifiedError), but the user has to
    know to go and verify, so surface it here rather than only in the log.
    """
    try:
        state = _cached_long_uploads_status(storage)
    except Exception as exc:  # never break the dashboard over a status probe
        logger.debug("long-upload status probe failed: %s", exc)
        return ""

    if state == "allowed":
        return (
            '<p class="muted"><span class="status-dot on"></span>'
            "Channel verified &mdash; full-length games can be uploaded.</p>"
        )
    if state is None:
        return (
            '<p class="warn"><span class="status-dot bad"></span>'
            "Could not read this channel&rsquo;s upload limit. If the Google "
            "account has no YouTube channel, create one at "
            '<a href="https://www.youtube.com" target="_blank" rel="noopener">'
            "youtube.com</a> before uploading.</p>"
        )
    return (
        '<p class="warn"><span class="status-dot bad"></span>'
        "<strong>Error &mdash; channel not verified. Uploads are blocked.</strong> "
        "YouTube will not accept videos longer than 15 minutes on an unverified "
        f"channel (<code>{html.escape(state)}</code>). soccer-cam is holding all "
        "uploads until this is fixed.</p>"
        "<p>To fix it:</p>"
        '<ol class="muted" style="line-height:1.7;">'
        '<li>Open <a href="https://www.youtube.com/verify" target="_blank" '
        'rel="noopener">youtube.com/verify</a> in a browser.</li>'
        "<li>Sign in as the <strong>same Google account</strong> this install "
        "is authorized under.</li>"
        "<li>Choose text message or voice call, and enter the code you are "
        "sent.</li>"
        "</ol>"
        '<p><a class="btn" href="https://www.youtube.com/verify" target="_blank" '
        'rel="noopener">Verify this channel</a> &mdash; held uploads resume '
        "automatically.</p>"
    )


def _render_youtube_section(storage: Path, config_path: Path | None = None) -> str:
    """Render the YouTube block: publisher client first, BYO as the fallback.

    With the publisher (TTT) client in this build, "Connect YouTube" is the
    primary action and the bring-your-own client sits behind a disclosure.
    Builds without it (source builds) show only the BYO flow.
    """
    from video_grouper.web.youtube_connect import (
        AGREE_HTML,
        CHECK_BOXES_HTML,
        FREE_PROJECT_HTML,
        LAST_STEP_HTML,
        youtube_connection,
    )

    conn = youtube_connection(storage)
    if conn["connected"]:
        if conn["quota_project"]:
            quota = (
                '<p><span class="status-dot on"></span>Connected'
                + (
                    f" as <code>{html.escape(conn['account'])}</code>"
                    if conn["account"]
                    else ""
                )
                + ".</p>"
                + FREE_PROJECT_HTML.format(html.escape(conn["quota_project"]))
            )
            if conn["no_channel"]:
                from video_grouper.web.youtube_connect import NO_CHANNEL_HTML

                quota += NO_CHANNEL_HTML
        elif conn["provisioning"]:
            quota = (
                '<p><span class="status-dot off"></span>Setting up your upload '
                'allowance&hellip; <a href="/auth/youtube/quota">Show progress</a></p>'
            )
        else:
            quota = (
                '<p class="warn"><span class="status-dot bad"></span>YouTube is '
                f"connected.</p>{LAST_STEP_HTML}"
                '<p><a class="btn" href="/auth/youtube/quota">Set up my allowance</a></p>'
            )
            # Same checks as the BYO panel: usable credentials, and a channel
            # verified for full-length games (#145).
            if _youtube_uploads_enabled(config_path):
                problem = _youtube_credentials_problem(storage)
                if problem:
                    quota += (
                        '<p class="warn"><span class="status-dot bad"></span>'
                        "<strong>Warning &mdash; YouTube uploads are enabled, but "
                        "the stored credentials are not usable.</strong> "
                        f"{html.escape(problem)}</p>"
                    )
                else:
                    quota += _render_long_upload_warning(storage)
        return quota + (
            '<p><a class="btn btn-ghost" href="/auth/youtube/connect">'
            "Connect a different account</a></p>"
        )
    byo = _render_byo_youtube_section(storage, config_path)
    if not conn["available"]:
        return byo
    return (
        '<p><span class="status-dot off"></span>YouTube not connected.</p>'
        f"{AGREE_HTML}{CHECK_BOXES_HTML}"
        '<p><a class="btn" href="/auth/youtube/connect">Connect YouTube</a></p>'
        '<details class="auth-details"><summary>Use my own Google Cloud client '
        f"instead</summary>{byo}</details>"
    )


def _render_byo_youtube_section(storage: Path, config_path: Path | None = None) -> str:
    """Render the bring-your-own-client YouTube block.

    Shows three states:
      - No client_secret yet: bootstrap help + upload form
      - client_secret present, no token: prompt to authorize + replace
      - Both present and valid refresh token: signed-in summary +
        re-authorize-different-account button + replace
    """
    yt_dir = storage / "youtube"
    has_secret = (yt_dir / "client_secret.json").exists()
    token_file = yt_dir / "token.json"
    status = _read_youtube_status(token_file)

    if not has_secret:
        return (
            '<p><span class="status-dot off"></span>YouTube not configured.</p>'
            f"{_YT_BOOTSTRAP_HELP}"
            '<form method="post" action="/auth/youtube/upload-credentials"'
            ' enctype="multipart/form-data" class="auth-form">'
            "<label>Upload client_secret.json"
            '<input type="file" name="client_secret" accept="application/json" required>'
            "</label>"
            '<button class="btn" type="submit">Upload</button>'
            "</form>"
        )
    if not status["authorized"]:
        return (
            '<p class="warn"><span class="status-dot bad"></span>'
            "client_secret.json is here, but no YouTube account is "
            "authorized yet.</p>"
            '<p><a class="btn" href="/auth/youtube/start">Authorize</a></p>'
            f"{_YT_UPLOAD_FORM}"
        )
    ident = html.escape(status.get("identity") or "?")
    creds_warning = ""
    channel_note = ""
    if _youtube_uploads_enabled(config_path):
        problem = _youtube_credentials_problem(storage)
        # Only ask YouTube about the channel when uploads are on and the
        # credentials work: otherwise the probe can only fail (or spend quota
        # for nothing).
        if not problem:
            channel_note = _render_long_upload_warning(storage)
        if problem:
            creds_warning = (
                '<p class="warn"><span class="status-dot bad"></span>'
                "<strong>Warning &mdash; YouTube uploads are enabled, but the "
                "stored credentials are not usable.</strong> "
                f"{html.escape(problem)}</p>"
                '<p><a class="btn" href="/auth/youtube/start">'
                "Re-authorize</a></p>"
            )
    return (
        creds_warning + '<p><span class="status-dot on"></span>Authorized under '
        f"<code>{ident}</code>"
        + (
            f" &mdash; token expires {_fmt_ts(status['expires_at'])}."
            if status["expires_at"]
            else "."
        )
        + "</p>"
        + channel_note
        + '<p><a class="btn btn-ghost" href="/auth/youtube/start">'
        "Re-authorize a different account</a></p>"
        f"{_YT_UPLOAD_FORM}"
    )


def _render_auth_section(
    token_file: Path, api_base_url: str, *, show_team_settings: bool = False
) -> str:
    s = _read_status(token_file, api_base_url)
    if s["authenticated"]:
        ident = html.escape(s["identity"] or "?")
        team = (
            '<a class="btn btn-ghost" href="/setup/ttt/team">Recording team</a>'
            if show_team_settings
            else ""
        )
        return (
            f'<p><span class="status-dot on"></span>Signed in as {ident}.</p>'
            f"{team}"
            '<form method="post" action="/logout" class="inline">'
            '<button type="submit" class="btn btn-ghost">Sign out</button></form>'
        )
    if s["expires_at"]:
        prefix = (
            f'<p class="warn"><span class="status-dot bad"></span>Session expired '
            f"on {_fmt_ts(s['expires_at'])}.</p>"
        )
    else:
        prefix = '<p><span class="status-dot off"></span>Not signed in.</p>'
    return (
        prefix + '<p><a class="btn" href="/login">Sign in to Team Tech Tools</a></p>'
        '<p class="muted">Opens Team Tech Tools in your browser. Sign in there '
        "however you normally do, then approve this camera.</p>"
    )


def _render_queues_section(status: dict | None) -> str:
    queue_sizes = (status or {}).get("queue_sizes")
    if not queue_sizes:
        return '<p class="muted">No live pipeline status available.</p>'
    rows = "".join(
        f"<tr><td>{html.escape(str(name))}</td><td>{html.escape(str(count))}</td></tr>"
        for name, count in queue_sizes.items()
    )
    return "<table><tr><th>Processor</th><th>Queue size</th></tr>" + rows + "</table>"


def _configured_cameras(config_path: Path | None) -> list[dict] | None:
    """Every ``[CAMERA.*]`` in config.ini, turned off ones included: name, type,
    IP and whether it is on. None without a readable config (the live status
    list is all there is then)."""
    if config_path is None or not Path(config_path).exists():
        return None
    try:
        from video_grouper.utils.config import load_config

        config = load_config(Path(config_path))
    except Exception as exc:  # noqa: BLE001 -- the dashboard must render
        logger.warning("dashboard: could not read cameras from config: %s", exc)
        return None
    return [
        {
            "name": cam.name,
            "type": cam.type,
            "ip": cam.device_ip,
            "enabled": cam.enabled,
        }
        for cam in config.cameras
    ]


def _render_cameras_section(
    status: dict | None, configured: list[dict] | None = None
) -> str:
    """The Cameras card. ``configured`` (every camera in config.ini) lists a
    turned off camera too, with a button to turn it back on: the service
    doesn't run a camera that is off, so the live status never mentions it,
    and without this the only way back was editing config.ini by hand."""
    live = {str(c.get("name")): c for c in ((status or {}).get("cameras") or [])}
    if configured is None:
        cameras = [dict(c, enabled=True) for c in live.values()]
    else:
        cameras = configured
    if not cameras:
        # An empty screen is an invitation to act, not a dead end.
        return (
            '<p class="muted">No cameras configured yet.</p>'
            '<p><a class="btn btn-sm" href="/setup/camera?add=1">Add a camera</a></p>'
        )
    toggles = configured is not None
    rows = []
    for c in cameras:
        name = str(c.get("name", "?"))
        enabled = c.get("enabled", True) is not False
        connected = live.get(name, {}).get("connected")
        if not enabled:
            dot = '<span class="status-dot off"></span>Off'
        elif connected is True:
            dot = '<span class="status-dot on"></span>Connected'
        elif connected is False:
            # As it is between games: unplugged.
            dot = '<span class="status-dot off"></span>Not connected'
        else:
            dot = '<span class="status-dot off"></span>Unknown'
        action = ""
        if toggles:
            verb, label = ("disable", "Turn off") if enabled else ("enable", "Turn on")
            action = (
                f'<td><form method="post" action="/cameras/{html.escape(quote(name, safe=""))}/{verb}">'
                f'<button type="submit" class="btn btn-sm btn-secondary">{label}</button>'
                "</form></td>"
            )
        kind = c.get("type") or live.get(name, {}).get("type")
        rows.append(
            "<tr>"
            f"<td>{html.escape(camera_names.shown(name))}"
            f'<div class="hint">{html.escape(str(kind or "").capitalize())} '
            f"{html.escape(str(c.get('ip', '?')))}</div></td>"
            f"<td>{dot}</td>" + action + "</tr>"
        )
    head = (
        "<tr><th>Name</th><th>Status</th><th></th></tr>"
        if toggles
        else "<tr><th>Name</th><th>Status</th></tr>"
    )
    # Seam calibration is a camera job, so it is launched from the cameras --
    # not from a global menu where it would sit unused between remounts.
    return (
        "<table>" + head + "".join(rows) + "</table>"
        '<p class="btn-row" style="margin-top:16px">'
        '<a class="btn btn-sm btn-secondary" href="/stitch">Line up the picture</a>'
        '<span class="hint">If the camera was bumped or mounted again.</span>'
        '<a class="btn btn-sm btn-secondary" href="/setup/camera?add=1">Add a camera</a>'
        "</p>"
    )


_STRENGTH_OPTIONS = ("light", "standard", "heavy", "extreme")


def _render_reprocess_form(
    game_name: str, current_strength: str | None, running: bool
) -> str:
    """Per-row reprocess form: pick a stabilization strength + cheap-detect
    flag, POST writes ``reprocess_request.json`` into the group dir.

    When the pipeline is currently running for this group, the form is
    replaced by a Cancel button — one run at a time, with explicit
    user-driven cancellation if they want to change settings mid-flight.
    """
    name_esc = html.escape(game_name)
    if running:
        return (
            f'<form method="post" action="/recordings/{name_esc}/cancel" '
            'class="reproc reproc-cancel">'
            '<span class="muted">Pipeline running. </span>'
            '<button type="submit" class="btn btn-sm btn-secondary">Cancel</button>'
            "</form>"
        )
    options_html = "".join(
        f'<option value="{s}"{" selected" if s == current_strength else ""}>'
        f"{s}</option>"
        for s in _STRENGTH_OPTIONS
    )
    action = f"/recordings/{name_esc}/reprocess"
    current_label = (
        f' <span class="muted">(current: {html.escape(current_strength)})</span>'
        if current_strength
        else ""
    )
    return (
        f'<form method="post" action="{action}" class="reproc">'
        "<label>Strength: "
        f'<select name="stabilization_strength">{options_html}</select>'
        "</label> "
        '<label><input type="checkbox" name="skip_detect" value="1" checked> '
        "skip detect (reuse existing detections)</label> "
        '<button type="submit" class="btn btn-sm btn-secondary">Reprocess</button>'
        f"{current_label}"
        "</form>"
    )


#: Group statuses that mean "this recording stopped on an error", and the
#: restart point that retries the stage that failed. ``pipeline_failed``
#: resolves to the manifest's first failed step instead (see ``_retry_step``).
_FAILED_STAGE_RETRY = {"combine_failed": "combine", "trim_failed": "trim"}

#: Per-step manifest status -> badge variant. Anything else is neutral.
_STEP_BADGE = {"complete": "badge--on", "failed": "badge--bad"}


def _configured_pipeline_steps(config_path: Path | None) -> list[str]:
    """Step ids from ``[PIPELINE]`` in config.ini, or ``[]`` if unknown."""
    if config_path is None or not Path(config_path).exists():
        return []
    try:
        from video_grouper.utils.config import load_config

        pipeline = load_config(config_path).pipeline
    except Exception as exc:  # noqa: BLE001 -- the dashboard must still render
        logger.debug("could not read pipeline steps from %s: %s", config_path, exc)
        return []
    ids = list(pipeline.steps)
    ids.extend(sid for sid in pipeline.step_specs if sid not in ids)
    return ids


def _asks_field_size(config_path: Path | None) -> bool:
    """Games are processed in a way that needs the field size from someone."""
    if config_path is None or not Path(config_path).exists():
        return False
    try:
        from video_grouper.utils.config import load_config

        pipeline = load_config(config_path).pipeline
        return pipeline.is_active() and field_setup.asks(pipeline.ordered_steps())
    except Exception as exc:  # noqa: BLE001 -- the page must still render
        logger.debug("could not read the pipeline from %s: %s", config_path, exc)
        return False


def _pipeline_step_choices(
    manifest_steps: list[dict], configured_steps: list[str]
) -> list[str]:
    """Pipeline step ids to offer as restart points for one recording.

    The steps that actually ran for it come first, then any configured step it
    has not reached. With neither known, every preset's steps are offered.
    """
    from video_grouper.pipeline.reprocess import preset_step_ids

    ids = [s["step_id"] for s in manifest_steps]
    ids.extend(sid for sid in configured_steps if sid not in ids)
    return ids or preset_step_ids()


def _retry_step(status: str, manifest_steps: list[dict]) -> str | None:
    """The restart point that retries a failed recording, or None if it
    has not failed (or the failed step cannot be told)."""
    if status in _FAILED_STAGE_RETRY:
        return _FAILED_STAGE_RETRY[status]
    if status != "pipeline_failed":
        return None
    for step in manifest_steps:
        if step["status"] == "failed":
            return step["step_id"]
    # Failed with no step marked failed: retry from the first unfinished one.
    for step in manifest_steps:
        if step["status"] not in ("complete", "skipped"):
            return step["step_id"]
    return None


def _render_pipeline_steps(steps: list[dict]) -> str:
    """One badge per pipeline step, with the first failure's error below."""
    if not steps:
        return ""
    badges = []
    for step in steps:
        variant = _STEP_BADGE.get(step["status"], "")
        cls = f"badge {variant}".strip()
        badges.append(
            f'<span class="{cls}">{html.escape(step["step_id"])}: '
            f"{html.escape(step['status'])}</span>"
        )
    failed = next((s for s in steps if s["status"] == "failed" and s["error"]), None)
    err_html = ""
    if failed is not None:
        err = str(failed["error"])
        if len(err) > 300:
            err = err[:300] + "…"
        err_html = (
            f'<div class="hint wrap-anywhere"><span class="err">'
            f"{html.escape(failed['step_id'])}: {html.escape(err)}</span></div>"
        )
    return f'<div class="row hint">{"".join(badges)}</div>{err_html}'


def _time_left(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes <= 1:
        return "about a minute left"
    if minutes < 60:
        return f"about {minutes} min left"
    hours, rest = divmod(5 * round(minutes / 5), 60)
    return f"about {hours} h {rest} min left" if rest else f"about {hours} h left"


def _render_detection_progress(recording: str) -> str:
    """How far a running ball detection is; empty when none runs."""
    from video_grouper.inference import detection_progress

    progress = detection_progress.read(recording)
    if progress is None:
        return ""
    left = progress.seconds_left
    text = f"Finding the ball: {progress.percent}% done"
    if left is not None:
        text += f", {_time_left(left)}"
    return f'<div class="hint">{text}</div>'


def _render_restart_controls(
    game_name: str, status: str, manifest_steps: list[dict], configured: list[str]
) -> str:
    """Retry-from-failed-step button (failed recordings only) and the general
    restart form: a restart point plus an optional provider preset."""
    from video_grouper.pipeline.presets import list_presets
    from video_grouper.pipeline.reprocess import (
        COMBINE_STEP,
        DOWNLOAD_STEP,
        TRIM_STEP,
        UPLOAD_STEP,
    )

    name_esc = html.escape(game_name)
    action = f"/recordings/{name_esc}/restart"
    parts = []

    retry = _retry_step(status, manifest_steps)
    if retry is not None:
        parts.append(
            f'<form method="post" action="{action}">'
            f'<input type="hidden" name="from_step" value="{html.escape(retry)}">'
            '<button type="submit" class="btn btn-sm">'
            "Retry from failed step</button>"
            f'<div class="hint">Runs again from <code>{html.escape(retry)}</code>.'
            "</div></form>"
        )

    labels = {
        DOWNLOAD_STEP: "download (does not fetch from the camera again yet; "
        "re-runs combine from the files on disk)",
        COMBINE_STEP: "combine",
        TRIM_STEP: "trim",
        UPLOAD_STEP: "upload",
    }
    steps = [
        DOWNLOAD_STEP,
        COMBINE_STEP,
        TRIM_STEP,
        *_pipeline_step_choices(manifest_steps, configured),
        UPLOAD_STEP,
    ]
    step_opts = "".join(
        f'<option value="{html.escape(s)}">{html.escape(labels.get(s, s))}</option>'
        for s in steps
    )
    preset_opts = '<option value="" selected>Keep current settings</option>' + "".join(
        f'<option value="{html.escape(p)}">{html.escape(p)}</option>'
        for p in list_presets()
    )
    parts.append(
        f'<form method="post" action="{action}" class="col">'
        f'<label>Restart from <select name="from_step">{step_opts}</select></label>'
        f'<label>Provider <select name="config_preset">{preset_opts}</select></label>'
        '<div class="hint">A provider applies only when restarting from a '
        "processing step.</div>"
        '<div><button type="submit" class="btn btn-sm btn-secondary">'
        "Restart</button></div>"
        "</form>"
    )
    return "".join(parts)


def _render_games_section(
    games: list[dict],
    configured_steps: list[str] | None = None,
    *,
    shared_routing: bool = False,
    uploads_on: bool = True,
    asks_size: bool = False,
) -> str:
    if not games:
        return '<p class="muted">No game groups in storage yet.</p>'
    configured = configured_steps or []
    rows = []
    for g in games:
        err = g.get("error_message")
        err_html = (
            f' <span class="err">&mdash; {html.escape(err)}</span>' if err else ""
        )
        running = bool(g.get("running"))
        manifest_steps = g.get("pipeline_steps") or []
        actions = _render_reprocess_form(g["name"], g.get("current_strength"), running)
        status = str(g["status"])
        if shared_routing and status == "combined" and not g.get("has_schedule_choice"):
            state_label = (
                "Choose game"
                if g.get("game_review_required")
                else "Review scheduled games"
            )
            link = f"/recordings/{html.escape(g['name'])}/game"
            actions = f'<a class="btn btn-sm" href="{link}">{state_label}</a>' + actions
        elif (
            not shared_routing
            and status == "combined"
            and not g.get("match_info_populated")
        ):
            # No game was found for it: ask who played, or take it as a test.
            actions = (
                f'<a class="btn btn-sm" href="/recordings/{html.escape(g["name"])}'
                '/details">Process this game</a>'
                f'<form method="post" action="/recordings/{html.escape(g["name"])}'
                '/test-recording" class="inline">'
                '<button type="submit" class="btn btn-sm btn-ghost" title="No game was '
                "scheduled for this recording. Process it from its first frame "
                'as a camera test.">Process as a test</button></form>' + actions
            )
        if asks_size and status not in ("archived", "skipped", "not_a_game"):
            actions = (
                f'<a class="btn btn-sm btn-ghost" href="/recordings/'
                f'{html.escape(g["name"])}/field">Field size</a>' + actions
            )
        if g.get("outline") and status != "archived":
            actions = (
                f'<a class="btn btn-sm btn-ghost" href="/recordings/'
                f'{html.escape(g["name"])}/outline">Field outline</a>' + actions
            )
        if not running:
            actions += _render_restart_controls(
                g["name"], str(g["status"]), manifest_steps, configured
            )
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(g['name'])}</code></td>"
            f"<td>{_render_group_status(g, uploads_on)}"
            f"{_render_pipeline_steps(manifest_steps)}"
            f"{_render_detection_progress(g['name'])}</td>"
            f"<td>{g['files_count']} files{err_html}</td>"
            f'<td><div class="col">{actions}</div></td>'
            "</tr>"
        )
    return (
        '<table class="stack"><tr><th>Group</th>'
        "<th>Status</th><th>Files</th>"
        "<th>Reprocess</th></tr>" + "".join(rows) + "</table>"
    )


#: What each group status means, in words. The raw status stays available
#: as a tooltip (and in state.json) for troubleshooting.
GROUP_STATUS_LABELS = {
    "pending": "Waiting to download",
    "downloading": "Downloading",
    "downloaded": "Downloaded",
    "download_failed": "Download failed",
    "combined": "Waiting for game details",
    "trimmed": "Trimmed, waiting to process",
    "pipeline_queued_reprocess": "Queued to process again",
    "pipeline_failed": "Processing failed",
    "pipeline_cancelled": "Processing cancelled",
    "ball_tracking_complete": "Ready to upload",
    "pipeline_complete": "Ready to upload",
    "upload_blocked": "Uploaded, but YouTube won't play it",
    "complete": "Uploaded",
    "archived": "Uploaded and archived",
    "skipped": "Skipped",
    "not_a_game": "Not a game",
}


def _status_labels(uploads_on: bool) -> dict[str, str]:
    if uploads_on:
        return GROUP_STATUS_LABELS
    here = "Saved on this computer"  # nothing is going to upload it
    return {
        **GROUP_STATUS_LABELS,
        "ball_tracking_complete": here,
        "pipeline_complete": here,
    }


def _render_group_status(game: dict, uploads_on: bool = True) -> str:
    label = overview.label(game, _status_labels(uploads_on))
    return (
        f'<span title="{html.escape(str(game["status"]))}">{html.escape(label)}</span>'
    )


def _fmt_recorded(start: str | None, end: str | None) -> str:
    """``2026-07-01 10:00–10:30`` from two ISO timestamps; ``—`` if unknown."""
    try:
        s = datetime.fromisoformat(str(start))
    except (TypeError, ValueError):
        return "&mdash;"
    out = s.strftime("%Y-%m-%d %H:%M")
    try:
        e = datetime.fromisoformat(str(end))
    except (TypeError, ValueError):
        return out
    if e.date() == s.date():
        # Date, then the time range kept on one line, so a narrow column
        # breaks between them rather than inside either.
        return (
            f"{s.strftime('%Y-%m-%d')} "
            f'<span class="nowrap">{s.strftime("%H:%M")}&ndash;'
            f"{e.strftime('%H:%M')}</span>"
        )
    return f"{out}&ndash;{e.strftime('%Y-%m-%d %H:%M')}"


def _fmt_when(iso: str | None) -> str:
    try:
        return datetime.fromisoformat(str(iso)).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return ""


def _scheduled_game_form(path: str, games: list[dict]) -> str:
    options = []
    for game in games:
        value = html.escape(f"{game['ttt_team_id']}/{game['game_id']}")
        team = html.escape(game["team_name"])
        opponent = html.escape(game["opponent_name"] or "Opponent unspecified")
        kickoff = html.escape(_fmt_when(game["start_time"]))
        location = game["location"]
        place = f" &middot; {html.escape(location)}" if location else ""
        options.append(
            f'<option value="{value}">{team} vs {opponent} &middot; {kickoff}{place}</option>'
        )
    return (
        f'<form method="post" action="{path}" class="col">'
        '<label for="scheduled-game">Game</label>'
        '<select id="scheduled-game" name="destination" required>'
        f'<option value="">Select a game</option>{"".join(options)}</select>'
        '<button class="btn" type="submit">Save game</button></form>'
    )


def _stuck_where(item: dict) -> str:
    """``group · camera`` line under a stuck file's name."""
    parts = [html.escape(str(item["group"]))]
    if item.get("camera"):
        parts.append(html.escape(str(item["camera"])))
    return " &middot; ".join(parts)


def _render_stuck_downloads_section(stuck: list[dict]) -> str:
    """The files that keep failing to download, each with a Skip button.

    Skip is the first of two steps: it opens a confirmation page (the
    dashboard reloads every 10s, so a confirm control in this table would be
    reset under the person's cursor). Nothing changes until they confirm.
    """
    if not stuck:
        return (
            '<p class="muted">Nothing is stuck. Every download has finished or '
            "is still being tried.</p>"
        )
    rows = []
    for item in stuck:
        attempts = int(item.get("failed_attempts") or 0)
        failed = (
            [f"Failed {attempts} round{'s' if attempts != 1 else ''}"]
            if attempts
            else []
        )
        when = _fmt_when(item.get("last_failed_at"))
        if when:
            failed.append(f"last {html.escape(when)}")
        err = item.get("last_error")
        err_html = (
            f'<span class="err">{html.escape(str(err))}</span>'
            if err
            else '<span class="faint">No error recorded</span>'
        )
        # Two data columns: everything about the recording stacks in the
        # first. A phone has room for little more, and a table wider than
        # the screen widens the whole page with it.
        rows.append(
            "<tr>"
            f'<td class="wrap-anywhere"><code>{html.escape(str(item["file_name"]))}'
            f'</code><div class="hint mono">{_stuck_where(item)}</div>'
            '<div class="hint">'
            f"{_fmt_recorded(item.get('start_time'), item.get('end_time'))}</div>"
            + (f'<div class="hint">{", ".join(failed)}</div>' if failed else "")
            + "</td>"
            f'<td class="wrap-anywhere">{err_html}</td>'
            '<td><form method="post" action="/downloads/skip">'
            f'<input type="hidden" name="group" value="{html.escape(str(item["group"]))}">'
            f'<input type="hidden" name="file" value="{html.escape(str(item["file_name"]))}">'
            '<button type="submit" class="btn btn-sm btn-secondary">Skip</button>'
            "</form></td>"
            "</tr>"
        )
    return (
        '<p class="hint">Soccer-Cam keeps retrying these. Newer games from that '
        "camera stay in their folder until each one downloads or you skip it. Only skip "
        "recordings you don&rsquo;t need.</p>"
        "<table><tr><th>Recording</th><th>Last error</th><th></th></tr>"
        + "".join(rows)
        + "</table>"
    )


def _render_skip_confirm_page(item: dict) -> str:
    """Step two of Skip: say what is being given up, then ask once more."""
    group = html.escape(str(item["group"]))
    file_name = html.escape(str(item["file_name"]))
    attempts = int(item.get("failed_attempts") or 0)
    err = item.get("last_error")
    facts = [
        f"<dt>Recording</dt><dd><code>{file_name}</code></dd>",
        f'<dt>Game</dt><dd class="mono">{_stuck_where(item)}</dd>',
        "<dt>Recorded</dt>"
        f"<dd>{_fmt_recorded(item.get('start_time'), item.get('end_time'))}</dd>",
        f"<dt>Failed</dt><dd>{attempts} retry round{'s' if attempts != 1 else ''}</dd>",
    ]
    if err:
        facts.append(f'<dt>Last error</dt><dd class="err">{html.escape(str(err))}</dd>')
    body = (
        '<main class="shell shell--narrow">'
        '<section class="panel panel--warn">'
        "<h1>Skip this download?</h1>"
        f'<dl class="facts">{"".join(facts)}</dl>'
        "<p>Skipping gives up on this recording for good. It will not be "
        "downloaded, and the rest of its game is processed without it. The "
        "camera&rsquo;s watermark can then move past it, so later games are "
        "archived again.</p>"
        '<form method="post" action="/downloads/skip">'
        f'<input type="hidden" name="group" value="{group}">'
        f'<input type="hidden" name="file" value="{file_name}">'
        '<input type="hidden" name="confirm" value="1">'
        '<div class="field">'
        '<label class="form-label" for="skip-reason">Reason (optional)</label>'
        '<input type="text" id="skip-reason" name="reason" maxlength="200" '
        'placeholder="e.g. corrupt on the SD card">'
        "</div>"
        '<p class="btn-row">'
        '<button type="submit" class="btn btn-danger">Confirm skip</button>'
        '<a class="btn btn-secondary" href="/#downloads">Cancel</a>'
        "</p>"
        "</form>"
        "</section></main>"
    )
    return _chrome.page("Skip download", body, active="/", crumb="Skip download")


def _older_recording_rows(files: list[dict]) -> str:
    rows = []
    for recording in reversed(older_recordings.recordings_of(files)):
        first = recording[0]
        start = older_recordings.parse_time(first["startTime"])
        end = older_recordings.parse_time(recording[-1].get("endTime"))
        known = start is not None and end is not None and end > start
        when = _fmt_recorded(str(start), str(end) if known else None)
        minutes = round((end - start).total_seconds() / 60) if known else 0
        length = (
            '<span class="faint">Unknown</span>'
            if not known
            else f"{minutes // 60} h {minutes % 60:02d} min"
            if minutes >= 60
            else f"{max(minutes, 1)} min"
        )
        sizes = [f.get("size") or f.get("listed_size") for f in recording]
        size = (
            f"{sum(sizes) / 1024**3:.1f} GB"
            if all(sizes)
            else '<span class="faint">Unknown</span>'
        )
        if any(f["status"] == older_recordings.AVAILABLE for f in recording):
            when = (
                '<label><input type="checkbox" name="recording" '
                f'value="{html.escape(first["path"])}"> {when}</label>'
            )
        else:
            when += '<div class="hint">Chosen</div>'
        rows.append(f"<tr><td>{when}</td><td>{length}</td><td>{size}</td></tr>")
    return "".join(rows)


def _render_older_recordings_page(
    listed: dict[str, list[dict]], flash_html: str = ""
) -> str:
    """What each camera held before it was set up here, to choose from."""
    panels = []
    for camera, files in listed.items():
        if not files:
            continue
        panels.append(
            f'<section class="panel"><h2>{html.escape(camera_names.shown(camera))}</h2>'
            '<form method="post" action="/older-recordings">'
            f'<input type="hidden" name="camera" value="{html.escape(camera)}">'
            "<table><tr><th>Recorded</th><th>Length</th><th>Size</th></tr>"
            f"{_older_recording_rows(files)}</table>"
            '<p class="btn-row"><button type="submit" class="btn">'
            'Download selected</button><a class="btn btn-secondary" '
            'href="/#cameras">Back</a></p></form></section>'
        )
    body = (
        '<main class="shell shell--narrow"><h1>Older recordings</h1>'
        f"{flash_html}"
        "<p>These were on the camera before you set it up here, or before an "
        "earlier video folder was lost. They won&rsquo;t download unless you "
        "choose them. New recordings download automatically.</p>"
        + (
            "".join(panels)
            or '<section class="panel"><p class="muted">No older recordings are '
            "listed. The list is read from the camera when it is connected.</p>"
            "</section>"
        )
        + "</main>"
    )
    return _chrome.page("Older recordings", body, active="/", crumb="Older recordings")


def _render_older_recordings_link(listed: dict[str, list[dict]]) -> str:
    count = sum(
        any(f["status"] == older_recordings.AVAILABLE for f in recording)
        for files in listed.values()
        for recording in older_recordings.recordings_of(files)
    )
    if not count:
        return ""
    what, they = (
        ("1 older recording is", "It")
        if count == 1
        else (f"{count} older recordings are", "They")
    )
    return (
        f"<p>{what} on the camera. {they} won&rsquo;t download automatically. "
        '<a href="/older-recordings">Choose which to download</a></p>'
    )


def create_app(
    ttt_config: TTTConfig,
    storage_path: str,
    status_provider: Callable[[], dict[str, Any]] | None = None,
    config_path: Path | None = None,
    node_role: str = "standalone",
    update_processor: Any | None = None,
    resume_recording: Callable[[str], Awaitable[None]] | None = None,
    cancel_questions: Callable[[str], None] | None = None,
    on_local_action: Callable[[], None] | None = None,
    tag_clips: Any | None = None,
    confirmed_games: ConfirmedGamesService | None = None,
) -> FastAPI:
    """Build the FastAPI app for the headless auth server.

    TTT URL resolution: ``[TTT].api_base_url`` when set, otherwise the
    build-time ``_ttt_config.TTT_API_BASE_URL``, otherwise the fallback above.
    The documented user path is "leave it blank"; the override is for dev and
    self-hosted TTT.

    ``status_provider``: called on each dashboard render to surface live
    state from the orchestrator. Returns a dict with optional keys
    ``queue_sizes`` (dict[str, int]) and ``cameras`` (list of
    ``{name, ip, connected}``). The dashboard renders ``—`` /
    "not available" when ``None`` (used by tests and standalone runs).

    ``resume_recording`` goes on with a recording whose game details were just
    given here; ``cancel_questions`` first drops the phone questions about it.
    ``confirmed_games`` tells Team Tech Tools about several games set here.

    ``on_local_action``: called after every change made here that went
    through (a state-changing request, or a completed TTT sign-in), so the
    device link checks in at once instead of at its next idle tick.
    """
    client = TTTApiClient(
        api_base_url=resolve_api_base_url(ttt_config.api_base_url),
        storage_path=storage_path,
    )
    storage = Path(storage_path)
    token_file = saved_session_path(storage, client.api_base_url)

    # No API reference pages: nobody who uses Soccer-Cam needs them.
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    # The shared stylesheet every page links. One sheet, one place to change
    # what Soccer-Cam looks like -- see video_grouper/web/chrome.py.
    app.mount(
        "/static",
        StaticFiles(directory=str(_chrome.STATIC_DIR)),
        name="static",
    )

    # Mount the schema-driven config editor at /config when we know the
    # path on disk (the orchestrator passes it in; tests can opt in).
    if config_path is not None:
        from video_grouper.web.config_editor import build_router as _build_config

        app.include_router(_build_config(config_path))
        app.include_router(camera_edit.build_router(config_path))

        # And the onboarding wizard at /setup/*. Same trigger as the config
        # editor — both need a writable config path.
        from video_grouper.web.setup.router import build_router as _build_setup

        app.include_router(
            _build_setup(
                config_path, storage_path, client.api_base_url, ttt_client=client
            )
        )

        # And the stitch-seam calibration tool at /stitch/*. Same trigger
        # again -- it reads the camera credentials out of config.ini and
        # writes the calibration profile next to it.
        from video_grouper.web.stitch_calibration import (
            build_router as _build_stitch,
        )

        app.include_router(_build_stitch(config_path, storage))

    app.include_router(folder_list.build_router())

    if tag_clips is not None:
        from video_grouper.web import tag_clips as tag_pages

        app.include_router(tag_pages.build_router(tag_clips))
        app.add_exception_handler(tag_pages.Gone, tag_pages.gone)

    # Connect YouTube through the publisher (TTT) client + a quota project
    # the user owns. Routes explain themselves when the build has no client.
    from video_grouper.web.youtube_connect import build_router as _build_yt_connect

    app.include_router(_build_yt_connect(storage_path))

    # Phase 4: master nodes expose the worker-coordination API.
    if node_role == "master":
        from video_grouper.web.worker_api import build_router as _build_worker

        app.include_router(_build_worker(storage_path))

    # Auto-upgrade API. Only mounted when the orchestrator passes a
    # processor reference -- tests and standalone runs (no
    # SoccerCamApp) skip it.
    if update_processor is not None:
        from video_grouper.web.update_api import build_router as _build_update

        app.include_router(_build_update(update_processor))

    protect(app, ttt_config.auth_server_bind)

    if on_local_action is not None:

        @app.middleware("http")
        async def check_in_after_local_action(request: Request, call_next):
            response = await call_next(request)
            changed = request.method in ("POST", "PUT", "PATCH", "DELETE") or (
                request.url.path == "/ttt/callback"
            )
            if changed and response.status_code < 400:
                try:
                    on_local_action()
                except Exception:
                    logger.debug("check-in request failed", exc_info=True)
            return response

    # One-shot result messages for the dashboard, keyed by an unguessable
    # token in the redirect URL. Carrying the token rather than the text keeps
    # a crafted link from putting words on this page. Not popped on read: the
    # dashboard reloads itself every 10s, and the message should survive a
    # reload or two -- it expires instead.
    flashes: dict[str, tuple[str, str, float]] = {}

    def _add_flash(tone: str, message: str) -> str:
        now = time.time()
        for key in [k for k, v in flashes.items() if now - v[2] > _FLASH_TTL_S]:
            flashes.pop(key, None)
        token = secrets.token_urlsafe(12)
        flashes[token] = (tone, message, now)
        return token

    def _render_flash(token: str | None) -> str:
        entry = flashes.get(token or "")
        if entry is None or time.time() - entry[2] > _FLASH_TTL_S:
            return ""
        tone, message, _ = entry
        return f'<div class="banner banner--{tone}">{html.escape(message)}</div>'

    def _update_snapshot() -> Any | None:
        if update_processor is None:
            return None
        try:
            return update_processor.build_status()
        except Exception as exc:  # noqa: BLE001 -- the dashboard must render
            logger.warning("update status unavailable: %s", exc)
            return None

    @app.post("/notices/team-game-privacy")
    def dismiss_team_game_notice() -> Response:
        """The camera manager read the team game visibility notice."""
        if config_path is None:
            raise HTTPException(status_code=404, detail="no config")
        from video_grouper.utils.config import load_config, save_config

        config = load_config(config_path)
        if config.youtube.team_game_notice:
            config.youtube.team_game_notice = ""
            save_config(config, config_path)
        return RedirectResponse(url="/#youtube", status_code=303)

    @app.post("/updates/check")
    def check_for_updates_now() -> Response:
        """Run one update check now, from the dashboard's Updates panel. Works
        with automatic updates off; a newer release is downloaded and waits
        for the user to install it."""
        if update_processor is None:
            raise HTTPException(status_code=404, detail="update checks are not running")
        update_processor.request_immediate_check()
        token = _add_flash(
            "ok", "Checking for updates. The result shows here in a few seconds."
        )
        return RedirectResponse(url=f"/?flash={token}#updates", status_code=303)

    @app.get(waiting_page.STATUS_PATH)
    def video_folder_status() -> dict[str, str]:
        """For the tray, which tells the person when nothing can be saved."""
        return waiting_page.status(storage, cannot_save_in(storage))

    @app.get("/")
    def dashboard(flash: str | None = None) -> Response:
        # Phase 2 done-criterion: when shared_data has no real config yet
        # (or onboarding wasn't finished), bounce the user to the wizard
        # so the headless flow matches the tray's auto-launch behavior.
        if config_path is not None:
            from video_grouper.utils.config import config_needs_onboarding

            if config_needs_onboarding(config_path):
                return RedirectResponse(url="/setup/welcome", status_code=303)
        try:
            status = status_provider() if status_provider else None
        except Exception as exc:
            logger.warning("status_provider raised: %s", exc)
            status = None
        games = _scan_games(storage)
        stuck = list_stuck_downloads(storage_path)
        shared_routing = bool(
            config_path and ttt_config.enabled and ttt_config.shared_team_ids
        )
        waiting = _waiting_for_me(storage, games, shared_routing=shared_routing)
        cameras = _configured_cameras(config_path)
        live = {str(c.get("name")): c for c in (status or {}).get("cameras") or []}
        seen = [
            {**c, "connected": live.get(str(c["name"]), {}).get("connected")}
            for c in (live.values() if cameras is None else cameras)
        ]
        youtube = _render_youtube_section(storage, config_path)
        uploads_on = _youtube_uploads_enabled(config_path)
        youtube_linked = (storage / "youtube" / "token.json").exists()
        # The section marks what is wrong with a "bad" dot.
        youtube_problem = uploads_on and (
            not youtube_linked or 'status-dot bad"' in youtube
        )
        signed_in = _read_status(token_file, client.api_base_url)["authenticated"]
        updates = _update_snapshot()
        needs = _needs(
            storage,
            waiting=waiting,
            stuck=stuck,
            sound_failed=[name for name, c in live.items() if c.get("sound_failed")],
            youtube_problem=youtube_problem,
            signed_out=ttt_config.enabled and not signed_in,
            update_ready=bool(
                updates
                and updates.pending_version
                and updates.pending_download_path
                and getattr(updates, "can_install", True)
            ),
        )
        parts = {
            "OVERVIEW": overview.render(
                [
                    overview.camera(seen),
                    overview.last_game(games, uploads_on, waiting, youtube_problem),
                    overview.needs_me(needs),
                ],
                needs,
            ),
            "AUTH_FLAGS_BANNER": _render_auth_flags_banner(storage),
            "DETECTION_CPU_BANNER": _render_detection_cpu_banner(storage),
            "TEAM_GAME_NOTICE": _render_team_game_notice(config_path),
            "FLASH_BANNER": _render_flash(flash),
            "AUTH_BLOCK": _render_auth_section(
                token_file,
                client.api_base_url,
                show_team_settings=config_path is not None,
            ),
            "YOUTUBE_BLOCK": youtube,
            "TRAY_BLOCK": _render_tray_section(
                storage,
                tray_is_running(tray_lock_path(config_path)) if config_path else None,
            ),
            "UPDATES_BLOCK": _render_updates_section(updates),
            "QUEUES_BLOCK": _render_queues_section(status),
            "CAMERAS_BLOCK": _render_cameras_section(status, cameras)
            + _render_older_recordings_link(
                older_recordings.older_recordings(storage_path)
            ),
            "GAMES_LIST": overview.games_list(
                games, _status_labels(uploads_on), waiting
            )
            + (overview.TAG_FILE_LINK if tag_clips is not None else ""),
            "GAMES_BLOCK": _render_games_section(
                games,
                _configured_pipeline_steps(config_path),
                shared_routing=shared_routing,
                uploads_on=uploads_on,
                asks_size=_asks_field_size(config_path),
            ),
        }
        body = _fill_dashboard(parts, stuck)
        return HTMLResponse(
            _chrome.page(
                "Status",
                body,
                active="/",
                capture_state=_capture_state(status),
                refresh=10,
                extra_js=_chrome.KEEP_OPEN_JS,
            )
        )

    @app.get("/older-recordings")
    def older_recordings_page(flash: str | None = None) -> Response:
        return HTMLResponse(
            _render_older_recordings_page(
                older_recordings.older_recordings(storage_path), _render_flash(flash)
            )
        )

    @app.post("/older-recordings")
    def pick_older_recordings(
        camera: str = Form(...), recording: list[str] = Form(default=[])
    ) -> Response:
        """Mark the chosen recordings (each named by its first file); the
        camera's next poll queues them."""
        files = older_recordings.older_recordings(storage_path).get(camera, [])
        chosen = [
            r
            for r in older_recordings.recordings_of(files)
            if r[0]["path"] in recording
        ]
        if not chosen:
            token = _add_flash("bad", "Nothing was selected.")
            return RedirectResponse(
                url=f"/older-recordings?flash={token}", status_code=303
            )
        try:
            older_recordings.set_status(
                storage_path,
                camera,
                {f["path"] for r in chosen for f in r},
                older_recordings.PICKED,
            )
        except OSError as exc:
            token = _add_flash("bad", f"Could not save your choice: {exc}")
        else:
            what = "1 recording" if len(chosen) == 1 else f"{len(chosen)} recordings"
            token = _add_flash(
                "ok", f"{what} will download while the camera is connected."
            )
        return RedirectResponse(url=f"/older-recordings?flash={token}", status_code=303)

    @app.get("/login")
    def login(request: Request, return_to: str = "") -> Response:
        """Start TTT sign-in: hand the browser to TTT with a PKCE challenge."""
        from video_grouper.web.youtube_connect import _safe_return

        proto = request.headers.get("x-forwarded-proto") or request.url.scheme
        host = request.headers.get("host") or request.url.netloc
        hostname = (request.url.hostname or host.split(":")[0]).strip("[]").lower()
        if hostname not in LOOPBACK_HOSTS and not hostname.startswith("127."):
            # TTT only returns sign-in codes to a loopback address on the
            # camera's own machine, so a dashboard opened over the LAN can't
            # finish sign-in. Say so instead of failing on TTT's side.
            port = request.url.port or 8765
            return HTMLResponse(
                _error_page(
                    message=(
                        "Sign in from the computer soccer-cam runs on: open "
                        f"<code>http://localhost:{port}/</code> there (or tunnel "
                        f"the port: <code>ssh -L {port}:localhost:{port} ...</code>). "
                        "Team Tech Tools only sends sign-in codes back to that "
                        "computer's own address."
                    )
                ),
                status_code=400,
            )
        redirect_uri = f"{proto}://{host}/ttt/callback"
        url, state, verifier = client.begin_sign_in(redirect_uri)
        destination = _safe_return(return_to) if return_to else None
        wizard_storage = ""
        if destination == "/setup/ttt" and config_path is not None:
            from video_grouper.web.setup.state import cookie_name, get

            wizard = get(request.cookies.get(cookie_name()))
            if wizard:
                wizard_storage = wizard.storage_path
        _ttt_states_gc()
        _ttt_sign_in_states[state] = {
            "verifier": verifier,
            "redirect_uri": redirect_uri,
            "return_to": destination,
            "wizard_storage": wizard_storage,
            "created_at": time.time(),
        }
        logger.info("Starting TTT sign-in")
        return RedirectResponse(url=url, status_code=302)

    @app.get("/ttt/callback", response_class=HTMLResponse)
    def ttt_callback(
        code: str | None = None, state: str | None = None, error: str | None = None
    ) -> Response:
        """TTT sends the browser back here with a one-time code."""
        from video_grouper.web.youtube_connect import _safe_return

        headers = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}
        _ttt_states_gc()
        entry = _ttt_sign_in_states.pop(state or "", None)
        if error == "access_denied":
            return HTMLResponse(
                _error_page(message="Sign-in was cancelled. Nothing was changed."),
                status_code=400,
                headers=headers,
            )
        if error or not code or entry is None:
            return HTMLResponse(
                _error_page(
                    message=(
                        "This sign-in attempt expired or didn't come from this "
                        'camera. Start again from the <a href="/">dashboard</a>.'
                    )
                ),
                status_code=400,
                headers=headers,
            )
        sign_in_storage = Path(entry.get("wizard_storage") or storage)
        sign_in_client = client
        if sign_in_storage.resolve() != storage.resolve():
            sign_in_client = TTTApiClient(client.api_base_url, str(sign_in_storage))
        try:
            sign_in_client.complete_sign_in(
                code, entry["verifier"], entry["redirect_uri"]
            )
            auto_claim_camera_manager(sign_in_client)
        except (OSError, TTTApiError) as exc:
            logger.error("TTT sign-in failed: %s", exc)
            return HTMLResponse(
                _error_page(
                    message="Start a fresh sign-in from the Soccer-Cam dashboard."
                ),
                status_code=400,
                headers=headers,
            )
        finally:
            if sign_in_client is not client:
                sign_in_client.close()
        return RedirectResponse(
            _safe_return(entry["return_to"]), status_code=303, headers=headers
        )

    @app.post("/auth/youtube/upload-credentials", response_class=HTMLResponse)
    async def youtube_upload_credentials(
        request: Request, client_secret: UploadFile
    ) -> Response:
        """Save a user-uploaded ``client_secret.json`` to disk.

        Reachable from the dashboard's YouTube section and from the
        wizard's YouTube step (the wizard has its own per-session
        endpoint that writes to its in-progress storage_path; this one
        writes to the running service's configured storage_path so it
        works after onboarding too).
        """
        try:
            raw = await client_secret.read()
            data = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            return HTMLResponse(
                _error_page(
                    message=f"Uploaded file is not valid JSON: {html.escape(str(exc))}"
                ),
                status_code=400,
            )
        installed = data.get("installed") or data.get("web") or {}
        if not installed.get("client_id") or not installed.get("client_secret"):
            return HTMLResponse(
                _error_page(
                    message=(
                        "client_secret.json missing client_id/client_secret. "
                        "Make sure you downloaded it from a Google Cloud "
                        "OAuth 2.0 Client (Desktop app type)."
                    )
                ),
                status_code=400,
            )
        target = storage / "youtube" / "client_secret.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        write_private(target, raw)
        logger.info("YouTube client_secret.json uploaded to %s", target)
        # Send the user back to the dashboard so they can immediately
        # click Authorize next.
        return RedirectResponse(url="/", status_code=303)

    @app.get("/auth/youtube/start")
    def youtube_start(request: Request, return_to: str = "/") -> Response:
        """Kick off YouTube OAuth using the user's BYO client_secret.json.

        Reads ``<storage>/youtube/client_secret.json`` (the file the
        wizard's upload step or the /config page wrote earlier),
        generates an unguessable state token, and redirects the user's
        browser to Google's authorize URL with our local callback URL.
        Honors ``return_to`` so the wizard can land back at
        ``/setup/youtube`` and the dashboard banner can land back at
        ``/``.
        """
        # Reject open-redirect attempts: ``return_to`` must be a local
        # absolute path so the only landing target is this server.
        if not return_to.startswith("/") or return_to.startswith("//"):
            return_to = "/"
        secret_file = storage / "youtube" / "client_secret.json"
        if not secret_file.exists():
            return HTMLResponse(
                _error_page(
                    message=(
                        "No YouTube <code>client_secret.json</code> on disk. "
                        'Run the <a href="/setup/youtube">setup wizard\'s '
                        "YouTube step</a> to upload one, then retry."
                    )
                ),
                status_code=400,
            )
        try:
            from video_grouper.utils.youtube_upload import make_youtube_flow
        except ImportError as exc:
            logger.error("YouTube upload module unavailable: %s", exc)
            return HTMLResponse(
                _error_page(message=f"YouTube upload module not available: {exc}"),
                status_code=500,
            )
        # Use the same Host the user is hitting us on for the redirect
        # URI. Loopback Desktop OAuth clients accept any port on
        # localhost / 127.0.0.1, so this works without pre-registering
        # in GCP. The Host check middleware already validates raw_host.
        proto = request.headers.get("x-forwarded-proto") or request.url.scheme
        host = request.headers.get("host") or request.url.netloc
        callback_uri = f"{proto}://{host}/auth/youtube/callback"
        try:
            flow = make_youtube_flow(str(secret_file), callback_uri)
            authorize_url, state = flow.authorization_url(
                access_type="offline",
                # Exactly what is asked for: a client that once also had
                # ``youtube.upload`` would get it back, and the sign-in library
                # refuses an answer with other permissions than it asked for.
                include_granted_scopes="false",
                prompt="consent",
            )
        except Exception as exc:
            logger.error("Failed to build YouTube OAuth URL: %s", exc)
            return HTMLResponse(
                _error_page(
                    message=f"Could not start YouTube OAuth: {html.escape(str(exc))}"
                ),
                status_code=500,
            )
        _yt_states_gc()
        _yt_oauth_states[state] = {
            "return_to": return_to,
            "callback_uri": callback_uri,
            "created_at": time.time(),
        }
        logger.info("Starting YouTube OAuth, state=%s return_to=%s", state, return_to)
        return RedirectResponse(url=authorize_url, status_code=302)

    @app.get("/auth/youtube/callback", response_class=HTMLResponse)
    def youtube_callback(
        code: str | None = None,
        state: str | None = None,
        error: str | None = None,
    ) -> Response:
        """Receive Google's OAuth redirect, persist the user's token."""
        if error:
            return HTMLResponse(
                _error_page(message=f"Google reported an error: {html.escape(error)}"),
                status_code=400,
            )
        if not code or not state:
            return HTMLResponse(
                _error_page(message="Callback missing code or state parameter."),
                status_code=400,
            )
        _yt_states_gc()
        entry = _yt_oauth_states.pop(state, None)
        if entry is None:
            return HTMLResponse(
                _error_page(
                    message=(
                        "OAuth state mismatch. The sign-in attempt expired or "
                        "was tampered with — please start over from the "
                        '<a href="/">dashboard</a>.'
                    )
                ),
                status_code=400,
            )
        secret_file = storage / "youtube" / "client_secret.json"
        try:
            from video_grouper.utils.youtube_upload import make_youtube_flow
        except ImportError as exc:
            return HTMLResponse(
                _error_page(message=f"YouTube upload module not available: {exc}"),
                status_code=500,
            )
        try:
            flow = make_youtube_flow(str(secret_file), entry["callback_uri"])
            flow.fetch_token(code=code)
            creds = flow.credentials
        except Exception as exc:
            logger.error("YouTube OAuth callback failed: %s", exc)
            return HTMLResponse(
                _error_page(message=f"OAuth exchange failed: {html.escape(str(exc))}"),
                status_code=400,
            )
        token_path = storage / "youtube" / "token.json"
        token_path.parent.mkdir(parents=True, exist_ok=True)
        write_private(token_path, creds.to_json())
        clear_auth_needed(storage_path, "youtube")
        logger.info("YouTube OAuth complete, token saved to %s", token_path)
        return RedirectResponse(url=entry["return_to"], status_code=303)

    def _shared_schedule(name: str):
        from video_grouper.task_processors.services.schedule_service import (
            ScheduleService,
        )
        from video_grouper.utils.config import load_config

        if not _GAME_DIR_RE.fullmatch(name):
            raise HTTPException(status_code=400, detail="Invalid recording name.")
        group = (storage / name).resolve()
        if group.parent != storage.resolve() or not group.is_dir():
            raise HTTPException(status_code=404, detail="Recording folder not found.")
        running_teams = ttt_config.shared_team_ids
        if config_path is None or not config_path.is_file() or not running_teams:
            raise HTTPException(
                status_code=404,
                detail="Set up shared camera teams to review recordings.",
            )
        config = load_config(config_path)
        if (
            not config.ttt.enabled
            or config.ttt.shared_team_ids != running_teams
            or Path(config.storage.path).resolve() != storage.resolve()
            or resolve_api_base_url(config.ttt.api_base_url) != client.api_base_url
        ):
            raise HTTPException(
                status_code=409, detail="Wait for Soccer Cam to reload its settings."
            )
        return group, ScheduleService(storage, config, client)

    @app.get("/recordings/{name}/game")
    def review_scheduled_games(name: str) -> Response:
        group, schedule = _shared_schedule(name)
        state = DirectoryState(str(group), str(storage), strict=True)
        title = "Choose a game"
        path = f"/recordings/{html.escape(name)}/game"
        status_code = 200
        if state.ttt_shared_game:
            body = "<p>The game for this recording is saved.</p>"
        elif state.status != "combined":
            body = "<p>Review will be available after Soccer Cam combines the recording.</p>"
        else:
            games = schedule.shared_games_for_review(str(group))
            if games is None:
                body = '<p class="warn">Could not check every schedule and verify the recording. Try again when Team Tech Tools is available.</p>'
                status_code = 503
            elif not games:
                body = "<p>There are no scheduled games during this recording. Check the team schedules in Team Tech Tools and try again.</p>"
            else:
                body = _scheduled_game_form(path, games)
        body = (
            f"<p>Recording <code>{html.escape(name)}</code></p>{body}"
            f'<div class="row"><a class="btn btn-ghost" href="/">Back to status</a>'
            f'<a class="btn btn-ghost" href="{path}">Check schedules again</a></div>'
        )
        return HTMLResponse(
            _chrome.notice_page("Soccer Cam", title, body), status_code=status_code
        )

    @app.post("/recordings/{name}/game")
    async def pick_scheduled_game(name: str, destination: str = Form(...)) -> Response:
        import asyncio

        group, schedule = _shared_schedule(name)
        team_id, _, game_id = destination.partition("/")
        if not team_id or not game_id:
            raise HTTPException(status_code=422, detail="Choose a scheduled game.")
        chosen = await asyncio.to_thread(
            schedule.select_shared_game,
            str(group),
            reviewed_team=team_id,
            reviewed_game=game_id,
        )
        if chosen is None:
            path = f"/recordings/{html.escape(name)}/game"
            return HTMLResponse(
                _chrome.notice_page(
                    "Soccer Cam",
                    "Check the schedule",
                    '<p class="warn">The game choice could not be saved. Check the current schedule and recording status.</p>'
                    f'<a class="btn" href="{path}">Review scheduled games</a>',
                ),
                status_code=409,
            )
        if resume_recording:
            await resume_recording(str(group))
        return RedirectResponse("/", status_code=303)

    def _shares_teams() -> bool:
        return bool(config_path and ttt_config.enabled and ttt_config.shared_team_ids)

    def _recording(name: str) -> Path:
        if not game_details.GROUP_NAME.fullmatch(name):
            raise HTTPException(status_code=400, detail="bad recording name")
        group_dir = (storage / name).resolve()
        if not group_dir.is_dir() or storage.resolve() not in group_dir.parents:
            raise HTTPException(status_code=404, detail="recording not found")
        return group_dir

    app.include_router(outline_page.build_router(storage, _recording, _add_flash))

    async def _go_on(
        group_dir: Path, save: Callable[[], None], others: Sequence[Path] = ()
    ) -> Response:
        """Save the details of a waiting recording and process it. Saving and
        dropping the phone question happen without a pause between them, so no
        schedule or phone answer gets in. *others*: the folders of the other games
        in it."""
        import configparser

        try:
            save()
        except configparser.Error as exc:
            raise HTTPException(
                status_code=422,
                detail="This recording's match_info.ini could not be read "
                f"({exc}). Fix or remove it, then try again.",
            ) from exc
        if cancel_questions:
            cancel_questions(str(group_dir))
        if resume_recording:
            for folder in (group_dir, *others):
                await resume_recording(str(folder))
        if not others:
            return RedirectResponse("/#games", status_code=303)
        token = _add_flash(
            "ok",
            f"Soccer-Cam is making {len(others) + 1} videos from this recording, one "
            "for each game.",
        )
        return RedirectResponse(f"/?flash={token}#games", status_code=303)

    @app.get("/api/waiting-games")
    def waiting_games() -> dict[str, list[str]]:
        """For the tray. With shared teams, "Choose game" is the way instead."""
        return {
            "waiting": [] if _shares_teams() else game_details.waiting_games(storage),
            "field_size": sorted(
                g["name"] for g in _scan_games(storage) if g["needs_field_size"]
            ),
        }

    def _not_waiting() -> Response:
        return HTMLResponse(
            _chrome.notice_page(
                "Soccer Cam",
                "This recording isn't waiting for details",
                "<p>Check the Status page to see its progress.</p>"
                '<a class="btn" href="/#games">Back to Status</a>',
            ),
            status_code=409,
        )

    def _details_page(
        group_dir: Path,
        spans: list[split_recording.Span],
        values: dict[str, str],
        error: str = "",
    ) -> Response:
        return HTMLResponse(
            _chrome.notice_page(
                "Soccer Cam",
                "Process this game",
                game_details.render_form(
                    group_dir.name,
                    spans,
                    values,
                    error,
                    ask_size=_asks_field_size(config_path),
                    note=game_details.why_held(group_dir),
                ),
                extra_css=games_picker.CSS if spans else "",
                extra_js=games_picker.JS if spans else "",
            ),
            status_code=422 if error else 200,
        )

    @app.get("/recordings/{name}/details")
    async def ask_for_details(name: str) -> Response:
        group_dir = _recording(name)
        if _shares_teams() or not game_details.is_waiting(group_dir, storage):
            return _not_waiting()
        return _details_page(
            group_dir,
            await split_recording.spans_of(group_dir, storage),
            game_details.known_details(group_dir, storage),
        )

    @app.get("/recordings/{name}/still")
    def recording_still(name: str, at: float = 0.0) -> Response:
        """The picture at a moment of a recording that waits for its details."""
        from video_grouper.utils.paths import get_combined_video_path

        group_dir = _recording(name)
        if _shares_teams() or not game_details.is_waiting(group_dir, storage):
            raise HTTPException(409, "This recording isn't waiting for details.")
        video = Path(get_combined_video_path(str(group_dir), str(storage)))
        return stills.response(video, lambda: stills.still_at(video, at))

    @app.post("/recordings/{name}/details")
    async def process_game(
        name: str,
        my_team: str = Form(""),
        opponent: str = Form(""),
        location: str = Form("Home"),
        kickoff: str = Form(""),
        games: str = Form(""),
        field_length: str = Form(""),
        field_width: str = Form(""),
        field_unit: str = Form(""),
        field_kind: str = Form(""),
        field_remember: str = Form(""),
    ) -> Response:
        """Process a waiting recording as the game, or the games, someone describes
        here."""
        group_dir = _recording(name)
        values = {
            "my_team": " ".join(my_team.split())[:100],
            "opponent": " ".join(opponent.split())[:100],
            "location": " ".join(location.split())[:200] or "Home",
            "kickoff": kickoff.strip(),
            "games": games[:10_000],
            "field_length": field_length.strip()[:10],
            "field_width": field_width.strip()[:10],
            "field_unit": field_unit,
            "field_kind": field_kind,
            "field_remember": field_remember,
        }
        size: dict | None = None
        spans = await split_recording.spans_of(group_dir, storage)
        error, offset = "", "00:00:00"
        found_games: list[split_recording.Game] = []
        if games.strip():
            try:
                found_games = split_recording.read_games(
                    values["games"], split_recording.length_of(spans)
                )
            except split_recording.SplitError as exc:
                error = str(exc)
                values["games"] = games_picker.shown_again(values["games"])
            if values["my_team"].lower() in ("", "unknown"):
                error = "Enter your team."
        elif any(v.lower() in ("", "unknown") for v in list(values.values())[:2]):
            error = "Enter your team and the opponent."
        elif values["kickoff"]:
            try:
                at = datetime.strptime(values["kickoff"][:5], "%H:%M").time()
            except ValueError:
                error = "Enter the kickoff time like 10:00."
            else:
                found = game_details.start_offset(spans, at)
                if found is None:
                    error = (
                        "That kickoff time isn't in this recording. Check the time, "
                        "or leave it empty to process the whole recording."
                    )
                offset = found or offset
        if not error:
            try:
                size = field_page.size_of(values)
            except field_setup.SizeError as exc:
                error = str(exc)
        times = split_recording.times_of(spans, found_games)
        with contextlib.ExitStack() as alone:
            if found_games and not error:
                try:
                    alone.enter_context(split_recording.working_on(group_dir))
                except split_recording.Busy:
                    error = (
                        "Soccer-Cam is already processing this recording. "
                        "Check the Status page in a minute."
                    )
            return await _process(
                group_dir, spans, values, error, offset, size, found_games, times
            )

    async def _process(
        group_dir: Path,
        spans: list[split_recording.Span],
        values: dict[str, str],
        error: str,
        offset: str,
        size: dict | None,
        games: list[split_recording.Game],
        times: list[tuple[datetime, datetime]],
    ) -> Response:
        import asyncio

        from video_grouper.integrations.recordings.base import SplitConflict
        from video_grouper.models.match_info import enter_match_info

        others: list[Path] = []
        held = split_recording.held(group_dir).get("why")
        if not error and (
            held == split_recording.CONFIRMED
            or (
                confirmed_games
                and not games
                and held not in split_recording.UNUSABLE
                and await confirmed_games.holds_several(group_dir)
            )
        ):
            error = game_details.CONFIRMED_THERE
        if not error and games and game_details.is_waiting(group_dir, storage):
            games = [
                replace(
                    game, my_team_name=values["my_team"], location=values["location"]
                )
                for game in games
            ]
            try:
                others = await asyncio.to_thread(
                    split_recording.prepare,
                    group_dir,
                    storage,
                    [start for start, _ in times[1:]],
                )
                # Games that don't fit are still confirmed there, and would be refused.
                if (
                    confirmed_games
                    and len(games) > 1
                    and held not in split_recording.UNUSABLE
                ):
                    games = await confirmed_games.report(
                        group_dir, games, others, times
                    )
            except SplitConflict:
                split_recording.discard(others)
                error = game_details.CONFIRMED_THERE
            except OSError as exc:
                logger.warning("could not split %s: %s", group_dir, exc)
                error = (
                    "Soccer-Cam could not make a folder for each game. Check that the "
                    "drive with your videos has room, then try again."
                )
        # Looked up last: from here to the saved details nothing else runs.
        if _shares_teams() or not game_details.is_waiting(group_dir, storage):
            split_recording.discard(others)
            return _not_waiting()
        if error:
            return _details_page(group_dir, spans, values, error)

        def save() -> None:
            if games:
                try:
                    split_recording.finish(group_dir, storage, games, others, times)
                except Exception:
                    split_recording.discard(others)
                    raise
            else:
                enter_match_info(
                    str(group_dir),
                    str(storage),
                    my_team_name=values["my_team"],
                    opponent_team_name=values["opponent"],
                    location=values["location"],
                    start_time_offset=offset,
                )
            for folder in (group_dir, *others) if size else ():
                field_setup.save_answer(
                    folder, storage, size, remember=bool(values["field_remember"])
                )

        return await _go_on(group_dir, save, others)

    def _field_page(
        group_dir: Path, values: dict[str, str], error: str = ""
    ) -> Response:
        """The size of one recording's field, or why it can't be changed now."""
        from video_grouper.pipeline.reprocess import REQUEUE_TERMINAL_STATUSES

        status = DirectoryState(str(group_dir), str(storage)).status
        reason = ""
        if status in ("archived", "skipped", "not_a_game"):
            reason = (
                "<p>This recording can't be processed anymore, so its field size "
                "can't be changed.</p>"
            )
        if reason:
            return HTMLResponse(
                _chrome.notice_page(
                    "Soccer Cam",
                    "Field size",
                    f'{reason}<a class="btn" href="/#games">Back to Status</a>',
                ),
                status_code=409,
            )
        answer = field_setup.read_answer(group_dir)
        return HTMLResponse(
            _chrome.notice_page(
                "Soccer Cam",
                "Field size",
                field_page.render_page(
                    group_dir.name,
                    overview.when(group_dir.name),
                    answer,
                    values,
                    finished=status in REQUEUE_TERMINAL_STATUSES,
                    error=error,
                ),
            ),
            status_code=422 if error else 200,
        )

    @app.get("/recordings/{name}/field")
    def field_size_page(name: str) -> Response:
        group_dir = _recording(name)
        size = field_setup.read_answer(group_dir).get("field_size_m")
        return _field_page(group_dir, field_page.values_of(size))

    @app.post("/recordings/{name}/field")
    def save_field_size(
        name: str,
        field_length: str = Form(""),
        field_width: str = Form(""),
        field_unit: str = Form(""),
        field_kind: str = Form(""),
        field_remember: str = Form(""),
    ) -> Response:
        """Keep the size, and make the video again when it was made with another."""
        from video_grouper.pipeline.reprocess import make_video_again

        group_dir = _recording(name)
        values = {
            "field_length": field_length.strip()[:10],
            "field_width": field_width.strip()[:10],
            "field_unit": field_unit,
            "field_kind": field_kind,
            "field_remember": field_remember,
        }
        try:
            size = field_page.size_of(values)
            error = "" if size else "Enter a length or a width, or choose the kind."
        except field_setup.SizeError as exc:
            size, error = None, str(exc)
        page = _field_page(group_dir, values, error)
        if page.status_code != 200:
            return page
        known = field_setup.read_answer(group_dir).get("field_size_m")
        if field_setup.same_size(known, size):
            size = known
            then = "It's the same as before, so the video stays as it is."
        else:
            then = ""
        field_setup.save_answer(group_dir, storage, size, remember=bool(field_remember))
        if not then:
            again = make_video_again(group_dir, requested_by="dashboard:field")
            then = (
                "The game is being processed again."
                if again
                else "If Soccer-Cam is working on this game, it will finish the "
                "step it's on, then use the new size."
            )
        token = _add_flash("ok", f"The field size is saved. {then}")
        return RedirectResponse(f"/?flash={token}#games", status_code=303)

    @app.post("/recordings/{name}/field/skip")
    def go_on_without_size(name: str) -> Response:
        group_dir = _recording(name)
        page = _field_page(group_dir, {})
        if page.status_code != 200:
            return page
        if not field_setup.read_answer(group_dir):
            field_setup.save_answer(group_dir, storage, None)
        token = _add_flash(
            "ok",
            "Soccer-Cam will go on and treat the field as full size. Add the field size "
            "here when you know it to process the game again.",
        )
        return RedirectResponse(f"/?flash={token}#games", status_code=303)

    @app.post("/recordings/{name}/test-recording")
    async def process_as_test(name: str) -> Response:
        """Fill in game details for a recording no game was found for, so a
        test recording processes from its first frame. Keeps any details
        already set; only blank or Unknown ones are filled."""
        from video_grouper.models.match_info import fill_test_match_info

        group_dir = _recording(name)
        if _shares_teams() or not game_details.is_waiting(group_dir, storage):
            raise HTTPException(
                status_code=409,
                detail="Only a recording waiting for game details can be "
                "processed as a test.",
            )
        if split_recording.held(group_dir).get("why") == split_recording.CONFIRMED:
            raise HTTPException(409, game_details.CONFIRMED_THERE)
        return await _go_on(
            group_dir, lambda: fill_test_match_info(str(group_dir), str(storage))
        )

    @app.post("/recordings/{name}/reprocess")
    async def reprocess_recording(name: str, request: Request) -> Response:
        """Write ``reprocess_request.json`` to the named recording's group
        dir. The pipeline runner picks it up on the next run and patches
        the stabilize step (and optionally swaps detect for the cheap
        ``transform_detections`` step).

        Path traversal defense: ``name`` must match the canonical group
        dir naming pattern (YYYY.MM.DD-HH.MM.SS) and the resolved path
        must stay under ``storage``.
        """
        if not _GAME_DIR_RE.match(name):
            raise HTTPException(status_code=400, detail="bad recording name")
        group_dir = (storage / name).resolve()
        if not group_dir.is_dir() or storage.resolve() not in group_dir.parents:
            raise HTTPException(status_code=404, detail="recording not found")
        # One pipeline run per group at a time. If something is already
        # running here, the user must Cancel first — the runner can't
        # mid-flight swap configs cleanly and a queued "next config"
        # would silently shadow whatever the in-flight run produces.
        from video_grouper.pipeline.reprocess import is_pipeline_running

        if is_pipeline_running(group_dir):
            raise HTTPException(
                status_code=409,
                detail=(
                    "a pipeline run is already in progress for this "
                    "recording; cancel it first to change settings"
                ),
            )
        # Pull form fields; tolerate missing skip_detect (checkbox unchecked).
        form = await request.form()
        strength = form.get("stabilization_strength", "")
        if strength not in _STRENGTH_OPTIONS:
            raise HTTPException(status_code=400, detail="invalid strength")
        skip_detect = bool(form.get("skip_detect"))
        payload = {
            # Binds the requested render to its own upload (see
            # pipeline/stabilization_publication.py).
            "request_id": f"local-{uuid.uuid4().hex}",
            "stabilization_strength": strength,
            "skip_detect": skip_detect,
            "requested_at": datetime.now(UTC).isoformat(),
            "requested_by": "tray",
        }
        (group_dir / "reprocess_request.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
        # Also nudge the group's state.json so the orchestrator's discovery
        # loop re-queues it. The runner's fingerprint check is what
        # ultimately drives the re-run, but the discovery loop only looks
        # at groups whose state.json isn't terminal. Finished, failed and
        # cancelled runs are all rolled back; statuses still moving through
        # the lifecycle are left alone.
        from video_grouper.pipeline.reprocess import nudge_to_reprocess

        nudge_to_reprocess(group_dir)
        logger.info(
            "reprocess: queued %s (strength=%s, skip_detect=%s)",
            name,
            strength,
            skip_detect,
        )
        return RedirectResponse(url="/", status_code=303)

    # {name:path}: a camera's name is free text from setup, and Starlette decodes an
    # encoded "/" before routing.
    @app.post("/cameras/{name:path}/{action}")
    def set_camera_enabled(name: str, action: str) -> Response:
        """Turn a camera on or off: flips only its ``enabled`` in config.ini and
        keeps everything else, its stored sign-in included. The service sees
        config.ini change and restarts itself, as a Settings save does."""
        if action not in ("enable", "disable") or config_path is None:
            raise HTTPException(status_code=404, detail="not found")
        from video_grouper.utils.config import load_config, save_config

        try:
            config = load_config(Path(config_path))
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=500, detail="could not read config.ini"
            ) from exc
        camera = next((c for c in config.cameras if c.name == name), None)
        if camera is None:
            raise HTTPException(status_code=404, detail="camera not found")
        enabled = action == "enable"
        shown = camera_names.shown(name)
        if camera.enabled != enabled:
            camera.enabled = enabled
            try:
                save_config(config, Path(config_path))
            except OSError as exc:
                logger.error("dashboard: could not save camera %s: %s", name, exc)
                token = _add_flash("bad", f"Could not save config.ini: {exc}")
                return RedirectResponse(url=f"/?flash={token}#cameras", status_code=303)
            logger.info(
                "dashboard: camera %s turned %s", name, "on" if enabled else "off"
            )
        message = (
            f"{shown} is on. It can take a minute to connect."
            if enabled
            else f"{shown} is off. A file being downloaded now is finished "
            "first; the rest wait until you turn the camera on again."
        )
        token = _add_flash("ok", message)
        return RedirectResponse(url=f"/?flash={token}#cameras", status_code=303)

    @app.post("/recordings/{name}/cancel")
    async def cancel_recording(name: str) -> Response:
        """Drop a cancel marker the runner sees between steps. The
        in-flight step keeps going to completion (PyAV/ONNX can't be
        torn down mid-frame cleanly), but no subsequent steps run; the
        pipeline_processor marks the group ``pipeline_cancelled`` and
        clears any pending reprocess request."""
        if not _GAME_DIR_RE.match(name):
            raise HTTPException(status_code=400, detail="bad recording name")
        group_dir = (storage / name).resolve()
        if not group_dir.is_dir() or storage.resolve() not in group_dir.parents:
            raise HTTPException(status_code=404, detail="recording not found")
        from video_grouper.pipeline.reprocess import (
            is_pipeline_running,
            write_cancel_request,
        )

        if not is_pipeline_running(group_dir):
            raise HTTPException(
                status_code=409,
                detail="no pipeline run is currently in progress",
            )
        write_cancel_request(group_dir)
        logger.info("cancel: requested for %s", name)
        return RedirectResponse(url="/", status_code=303)

    @app.post("/recordings/{name}/restart")
    def restart_recording(
        name: str,
        from_step: str = Form(""),
        config_preset: str = Form(""),
    ) -> Response:
        """Process the named recording again from ``from_step``.

        ``from_step`` is ``download``, ``combine``, ``trim``, ``upload`` or a
        pipeline step id; ``config_preset`` (optional, pipeline steps only)
        re-runs the processing under a built-in provider preset. The reset
        itself is :func:`video_grouper.pipeline.reprocess.apply_restart`.
        """
        if not _GAME_DIR_RE.match(name):
            raise HTTPException(status_code=400, detail="bad recording name")
        group_dir = (storage / name).resolve()
        if not group_dir.is_dir() or storage.resolve() not in group_dir.parents:
            raise HTTPException(status_code=404, detail="recording not found")
        from video_grouper.pipeline.presets import list_presets
        from video_grouper.pipeline.reprocess import (
            LIFECYCLE_RESTART_STEPS,
            QUEUED_REPROCESS_STATUS,
            apply_restart,
            is_pipeline_running,
            pipeline_step_statuses,
            preset_step_ids,
        )

        if is_pipeline_running(group_dir):
            raise HTTPException(
                status_code=409,
                detail=(
                    "a pipeline run is already in progress for this "
                    "recording; cancel it first to restart it"
                ),
            )
        step = from_step.strip()
        preset = config_preset.strip() or None
        pipeline_steps = {
            *(s["step_id"] for s in pipeline_step_statuses(group_dir)),
            *_configured_pipeline_steps(config_path),
            *preset_step_ids(),
        }
        if step not in LIFECYCLE_RESTART_STEPS and step not in pipeline_steps:
            known = ", ".join([*LIFECYCLE_RESTART_STEPS, *sorted(pipeline_steps)])
            raise HTTPException(
                status_code=400,
                detail=f"unknown step {step!r}; choose one of: {known}",
            )
        if preset is not None:
            if preset not in list_presets():
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"unknown provider preset {preset!r}; choose one of: "
                        + ", ".join(list_presets())
                    ),
                )
            if step in LIFECYCLE_RESTART_STEPS:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "a provider preset applies only when restarting from "
                        f"a processing step, not {step!r}"
                    ),
                )
        try:
            apply_restart(
                group_dir,
                step,
                preset,
                storage_path=storage_path,
                requested_by=f"dashboard:restart:{step}",
            )
        except (ValueError, OSError) as exc:
            logger.warning("restart: %s from %r failed: %s", name, step, exc)
            token = _add_flash("bad", f"{name} was not restarted. {exc}")
            return RedirectResponse(url=f"/?flash={token}#games", status_code=303)
        logger.info("restart: %s from_step=%r preset=%r", name, step, preset)

        tone, message = "ok", f"Restarting {name} from {step}."
        if step not in LIFECYCLE_RESTART_STEPS:
            try:
                status = json.loads(
                    (group_dir / "state.json").read_text(encoding="utf-8")
                ).get("status")
            except (OSError, json.JSONDecodeError):
                status = None
            if status not in (QUEUED_REPROCESS_STATUS, "trimmed"):
                tone, message = (
                    "warn",
                    f"{step} will run again for {name} once the recording "
                    f"reaches processing (it is at {status or 'an unknown stage'}).",
                )
        token = _add_flash(tone, message)
        return RedirectResponse(url=f"/?flash={token}#games", status_code=303)

    @app.post("/downloads/skip")
    def skip_failing_download(
        group: str = Form(""),
        file: str = Form(""),
        confirm: str = Form(""),
        reason: str = Form(""),
    ) -> Response:
        """Give up on a download that keeps failing, in two steps.

        Without ``confirm`` this only shows what would be given up and asks
        again -- it changes nothing. With ``confirm=1`` it calls
        ``skip_download`` (the same function the TTT command uses) and
        redirects back to the dashboard with the outcome.
        """
        if confirm != "1":
            item = next(
                (
                    s
                    for s in list_stuck_downloads(storage_path)
                    if s["group"] == group and s["file_name"] == file
                ),
                None,
            )
            if item is None:
                token = _add_flash(
                    "warn",
                    f"{file or 'That file'} is not a failing download any more "
                    "-- it may have downloaded or been skipped since the page "
                    "loaded. Nothing was changed.",
                )
                return RedirectResponse(
                    url=f"/?flash={token}#downloads", status_code=303
                )
            return HTMLResponse(_render_skip_confirm_page(item))

        try:
            result = skip_download(
                storage_path, group, file, by="dashboard", reason=reason
            )
        except SkipDownloadError as exc:
            token = _add_flash("bad", f"Not skipped. {exc}")
        else:
            token = _add_flash(
                "ok",
                (
                    f"Skipped {result.file_name} from {result.group}. It will "
                    "not be downloaded; the rest of the game carries on without it."
                )
                if result.changed
                else f"{result.file_name} was already skipped. Nothing changed.",
            )
        return RedirectResponse(url=f"/?flash={token}#downloads", status_code=303)

    @app.post("/logout")
    def logout() -> Response:
        try:
            client.clear_session()
        except OSError as exc:
            logger.warning("Failed to delete the stored Team Tech Tools session")
            raise HTTPException(
                status_code=500, detail="Could not delete tokens"
            ) from exc
        # Send the user back to the dashboard so the new state is visible.
        return RedirectResponse(url="/", status_code=303)

    return app
