"""FastAPI router for the onboarding wizard."""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import shutil
import string
from dataclasses import replace
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import (
    HTMLResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)

from video_grouper.api_integrations.ttt_api import (
    TTTApiClient,
    managed_team_choices,
    read_saved_session,
    resolve_api_base_url,
    saved_session_path,
    select_recording_team,
)
from video_grouper.pipeline import tracking_choice
from video_grouper.utils.config import (
    CameraConfig,
    Config,
    StorageConfig,
    load_config,
    save_config,
)
from video_grouper.utils.older_recordings import remember_setup
from video_grouper.utils.private_files import write_private
from video_grouper.utils.service_access import allow_command, cannot_save_in
from video_grouper.web import chrome
from video_grouper.web.setup.getting_started import render_getting_started
from video_grouper.web.setup.state import (
    cookie_name,
    discard,
    get,
    get_or_create,
)

logger = logging.getLogger(__name__)


def _sse(event: str, payload: dict) -> str:
    """Format one server-sent event. The blank line terminates the frame."""
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


_PAGE_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
__CHROME_HEAD__
<style>
/* Page-specific: the step tracker, the settings summary and the storage
   path picker. Everything else comes from static/soccer-cam.css. */

.shell { max-width: 720px; }

.steps {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 24px;
  font-family: var(--font-mono);
  font-size: 10px;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--color-text-muted);
}
.steps .step {
  padding: 6px 10px;
  border: 1px solid var(--color-border);
  border-radius: 2px;
}
.steps .step.now {
  color: var(--color-accent);
  border-color: var(--color-accent);
}

.headline {
  font-family: var(--font-headline);
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  font-size: clamp(32px, 5vw, 48px);
  line-height: 0.95;
  margin: 0 0 8px;
}
.lede { max-width: 56ch; margin: 0 0 24px; }

.summary {
  padding: 18px 22px;
  border: 1px solid var(--color-border);
  border-radius: var(--radius-sm);
  background: var(--color-bg-card);
}
.summary dt {
  font-family: var(--font-mono);
  font-size: 10px;
  font-weight: 600;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--color-text-muted);
  margin-top: 10px;
}
.summary dt:first-child { margin-top: 0; }
.summary dd {
  margin: 0 0 6px;
  font-family: var(--font-mono);
  font-size: 13px;
}
.summary code { color: var(--color-accent); }

/* Each field in this wizard is a bare <label> wrapping its input. Labels are
   inline by default, so a trailing hint and the next label share a line --
   which is how "Make" ended up printed after the hint before it. */
form label {
  display: block;
  margin-bottom: 16px;
  font-size: 14px;
  font-weight: 500;
}
form label .hint,
form label .muted {
  display: block;
  margin-top: 4px;
  font-weight: 400;
}
form label input,
form label select {
  margin-top: 6px;
}
form label input[type='radio'] { margin: 0 8px 0 0; vertical-align: -2px; }
.autocam-only { display: none; padding-left: 24px; }
form:has(input[value='autocam']:checked) .autocam-only { display: block; }

.path-list { max-height: 280px; overflow-y: auto; }
.path-chip {
  display: block;
  width: 100%;
  text-align: left;
  padding: 8px 12px;
  background: var(--color-bg-input);
  border: 1px solid var(--color-border);
  border-radius: var(--radius-sm);
  cursor: pointer;
  font-family: var(--font-mono);
  font-size: 12px;
  color: var(--color-text-primary);
  transition:
    background-color var(--transition-fast),
    border-color var(--transition-fast),
    color var(--transition-fast);
}
.path-chip:hover {
  background: var(--color-bg-hover);
  border-color: var(--color-accent);
  color: var(--color-accent);
}
/* A picked camera, not merely hovered. */
.path-chip.active {
  border-color: var(--color-accent);
  background: var(--color-accent-light);
  color: var(--color-text-primary);
}
.path-chip strong { font-weight: 600; }
.path-chip .faint { margin-left: 8px; }

/* Advanced entry, folded away. */
details.panel > summary {
  cursor: pointer;
  font-family: var(--font-headline);
  font-weight: 700;
  font-size: 18px;
  list-style: none;
  display: flex;
  align-items: center;
  gap: 8px;
}
details.panel > summary::-webkit-details-marker { display: none; }
details.panel > summary::before {
  content: "+";
  color: var(--color-accent);
  font-family: var(--font-mono);
  font-size: 16px;
}
details.panel[open] > summary::before { content: "−"; }
details.panel[open] > summary { margin-bottom: 12px; }
</style>
</head>
<body>
__CHROME_TOPBAR__
<main class="shell shell--narrow">
<__STEPS__>
<h1 class="headline">__TITLE__</h1>
<p class="lede">__LEDE__</p>
__BODY__
</main>
</body>
</html>
"""

_STORAGE_PICKER_JS = """
<script>
(function () {
  const browseBtn = document.getElementById("browse-btn");
  const modal = document.getElementById("browse-modal");
  const input = document.getElementById("storage-input");
  if (!browseBtn || !modal || !input) return;

  function showModal(html) { modal.style.display = "block"; modal.innerHTML = html; }
  function closeModal() { modal.style.display = "none"; modal.innerHTML = ""; }

  browseBtn.addEventListener("click", () => openBrowser(input.value || ""));

  function openBrowser(at) {
    showModal('<div class="muted">Loading…</div>');
    fetch("/setup/storage/browse?at=" + encodeURIComponent(at || ""))
      .then((r) => r.text())
      .then((html) => {
        modal.innerHTML = html;
        modal.querySelectorAll(".path-chip").forEach((b) => {
          b.addEventListener("click", (e) => {
            openBrowser(e.currentTarget.dataset.path);
          });
        });
        const useBtn = modal.querySelector("#use-this-path");
        if (useBtn) {
          useBtn.addEventListener("click", (e) => {
            input.value = e.currentTarget.dataset.path;
            closeModal();
          });
        }
        const goForm = modal.querySelector("#browse-go-form");
        if (goForm) {
          goForm.addEventListener("submit", (e) => {
            e.preventDefault();
            const goInput = modal.querySelector("#browse-go-input");
            openBrowser(goInput.value.trim());
          });
        }
        const closeBtn = modal.querySelector("#browse-close");
        if (closeBtn) {
          closeBtn.addEventListener("click", closeModal);
        }
      })
      .catch((err) => {
        modal.innerHTML = '<div class="banner banner--bad">Browse failed: ' + err + "</div>";
      });
  }
})();
</script>
"""

_CAMERA_SCAN_JS = """
<script>
(function () {
  const btn = document.getElementById("scan-btn");
  const out = document.getElementById("scan-result");
  const list = document.getElementById("scan-list");
  if (!btn || !out || !list) return;

  const ipField = document.getElementById("camera-ip");
  const nameField = document.getElementById("camera-name");
  const typeField = document.getElementById("camera-type");

  // Default the config section name from the model, so most people never
  // have to invent one. Sanitised to what an INI section key allows.
  function suggestName(device) {
    const raw = device.name || device.hardware || ("cam-" + device.ip.split(".").pop());
    return raw.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
  }

  function select(device, card) {
    list.querySelectorAll(".path-chip").forEach((c) => c.classList.remove("active"));
    card.classList.add("active");
    ipField.value = device.ip;
    if (device.vendor === "Reolink") typeField.value = "reolink";
    else if (device.vendor === "Dahua") typeField.value = "dahua";
    if (!nameField.value) nameField.value = suggestName(device);
    out.textContent = "Selected " + device.ip + ". Enter the username and password, then Test connection.";
  }

  function render(devices) {
    list.innerHTML = "";
    devices.forEach((d) => {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "path-chip";
      const detail = d.label || "Unrecognised device";
      card.innerHTML =
        '<strong>' + d.ip + '</strong> <span class="faint">' + detail + '</span>';
      card.addEventListener("click", () => select(d, card));
      list.appendChild(card);
    });
  }

  const bar = document.getElementById("scan-bar");
  const fill = document.getElementById("scan-bar-fill");

  function showProgress(done, total) {
    // Only claim a percentage while there is a real count behind it.
    if (!total) return;
    bar.hidden = false;
    bar.classList.remove("progress--indeterminate");
    const pct = Math.round((done / total) * 100);
    fill.style.width = pct + "%";
    if (done >= total) {
      // The sweep is finished but the ONVIF listen window has not closed.
      // Say so rather than let a full bar sit there looking stuck.
      out.textContent = "Listening for ONVIF replies…";
      // Clear the inline width so the indeterminate rule can take over.
      fill.style.width = "";
      bar.classList.add("progress--indeterminate");
    } else {
      out.textContent = "Scanning… " + pct + "%";
    }
  }

  function hideProgress() {
    bar.hidden = true;
    bar.classList.remove("progress--indeterminate");
    fill.style.width = "0%";
  }

  function finish(devices) {
    hideProgress();
    if (devices.length === 0) {
      out.textContent =
        "No cameras answered. They may be on another network, or blocked by " +
        "this machine's firewall. Enter the camera manually below.";
      const manual = document.querySelector("details.panel");
      if (manual) manual.open = true;
    } else {
      out.textContent =
        devices.length === 1 ? "Found 1 camera." : "Found " + devices.length + " cameras.";
      render(devices);
    }
    btn.disabled = false;
  }

  function scanStreaming() {
    // EventSource gives progress as it happens. The count is real: the sweep
    // knows every address it intends to check before it starts.
    const src = new EventSource("/setup/camera/scan/stream");
    let settled = false;

    src.addEventListener("progress", (e) => {
      const d = JSON.parse(e.data);
      showProgress(d.done, d.total);
    });
    src.addEventListener("done", (e) => {
      settled = true;
      src.close();
      finish(JSON.parse(e.data).devices || []);
    });
    src.addEventListener("failed", (e) => {
      settled = true;
      src.close();
      hideProgress();
      out.textContent = JSON.parse(e.data).message || "Scan failed.";
      btn.disabled = false;
    });
    src.onerror = () => {
      if (settled) return;
      // The stream died. Fall back to the plain request rather than leaving
      // the user with a stalled bar.
      src.close();
      scanPlain();
    };
  }

  async function scanPlain() {
    bar.hidden = false;
    fill.style.width = "";
    bar.classList.add("progress--indeterminate");
    out.textContent = "Looking for cameras on this network…";
    try {
      const r = await fetch("/setup/camera/scan", { method: "POST" });
      const data = await r.json();
      if (!data.ok) {
        hideProgress();
        out.textContent = data.message || "Scan failed.";
        btn.disabled = false;
        return;
      }
      finish(data.devices || []);
    } catch (e) {
      hideProgress();
      out.textContent = "Scan failed: " + e;
      btn.disabled = false;
    }
  }

  btn.addEventListener("click", () => {
    btn.disabled = true;
    list.innerHTML = "";
    hideProgress();
    if (window.EventSource) scanStreaming();
    else scanPlain();
  });

})();
</script>
"""

_CAMERA_TEST_JS = """
<script>
(function () {
  const btn = document.getElementById("test-btn");
  const out = document.getElementById("test-result");
  if (!btn || !out) return;
  const typeField = document.getElementById("camera-type");

  btn.addEventListener("click", async () => {
    const form = new FormData();
    form.set("camera_ip", document.getElementById("camera-ip").value);
    form.set("camera_username", document.getElementById("camera-username").value);
    form.set("camera_password", document.getElementById("camera-password").value);
    btn.disabled = true;
    out.textContent = "Testing…";
    out.style.color = "";
    try {
      // Identify rather than test against a chosen make: the camera can say
      // what it is, which keeps the make dropdown out of the common path.
      const r = await fetch("/setup/camera/identify", { method: "POST", body: form });
      const data = await r.json();
      if (data.ok && data.camera_type) typeField.value = data.camera_type;
      out.textContent = (data.ok ? "\\u2713 " : "\\u2717 ")
        + (data.message || "The test didn't finish. Try again.");
      out.style.color = data.ok
        ? "var(--color-success)"
        : "var(--color-danger)";
    } catch (e) {
      out.textContent = "\\u2717 Soccer-Cam didn't answer. Try again in a minute.";
      out.style.color = "var(--color-danger)";
    } finally {
      btn.disabled = false;
    }
  });
})();
</script>
"""

_STEPS = ("welcome", "storage", "camera", "tracking", "ttt", "youtube", "summary")
_STEP_LABELS = {
    "welcome": "Welcome",
    "storage": "Storage",
    "camera": "Camera",
    "tracking": "Ball tracking",
    "ttt": "Team Tech Tools",
    "youtube": "YouTube",
    "summary": "Review & save",
}


def _default_storage_path() -> str:
    """Return an OS-appropriate default for the storage path field.

    Windows: a path under %ProgramData%, which the installer opened to the
    service's limited account.
    Other platforms (Linux/Docker mostly) keep the historical
    /shared_data convention since that's the documented in-container
    mount point.
    """
    if os.name == "nt":
        program_data = os.environ.get("ProgramData", r"C:\ProgramData")
        return os.path.join(program_data, "SoccerCam", "storage")
    return "/shared_data"


def storage_problem_html(path: str, problem: str) -> str:
    """Say why the service cannot use *path*, and how to let it."""
    return (
        '<div class="banner banner--bad"><strong>'
        f"{html.escape(problem)}</strong> Choose another folder. Or let the "
        "Soccer-Cam service use this one: create the folder if it isn't there, open "
        "Command Prompt (as an administrator if the folder isn't yours), run "
        f"<code>{html.escape(allow_command(path))}</code> and save again.</div>"
    )


def _free_space(path: str) -> str:
    """ "C: has 812 GB free." for the drive the folder is, or will be, on."""
    folder = Path(path)
    for there in (folder, *folder.parents):
        try:
            free = shutil.disk_usage(there).free
        except OSError:
            continue
        drive = html.escape(folder.drive or str(there))
        return f" {drive} has {free // 10**9} GB free."
    return ""


def _list_drives() -> list[str]:
    """Enumerate drive letters that currently have mounted volumes."""
    drives = []
    for letter in string.ascii_uppercase:
        path = f"{letter}:\\"
        if os.path.exists(path):
            drives.append(path)
    return drives


def _list_subdirs(path: str) -> list[str]:
    """Return immediate subdirectories under ``path``, sorted, hidden filtered."""
    try:
        entries = os.listdir(path)
    except (PermissionError, OSError):
        return []
    subdirs = []
    for name in entries:
        if name.startswith(".") or name.startswith("$"):
            continue
        full = os.path.join(path, name)
        try:
            if os.path.isdir(full):
                subdirs.append(name)
        except OSError:
            continue
    subdirs.sort(key=str.lower)
    return subdirs


def _youtube_long_uploads_status(storage_path: str | None) -> str | None:
    """Channel upload capability, or None if it cannot be determined.

    Never raises: a status probe must not be able to break the wizard.
    """
    if not storage_path:
        return None
    try:
        from video_grouper.utils.youtube_upload import (
            YouTubeUploader,
            get_youtube_paths,
        )

        credentials_file, token_file = get_youtube_paths(storage_path)
        return YouTubeUploader(
            credentials_file=credentials_file, token_file=token_file
        ).get_long_uploads_status()
    except Exception:
        return None


def long_uploads_blocked(status: str | None) -> bool:
    """True when the channel is known to be unable to keep a full game."""
    return status is not None and status != "allowed"


def _unverified_channel_body(other_account_href: str, footer: str) -> str:
    """Hold setup on a channel capped at 15 minutes until it is verified."""
    return (
        "<p><span style='color:var(--signal-on);'>&#10003;</span> "
        "Authorized &mdash; but this channel is not ready yet.</p>"
        '<p class="warn"><strong>YouTube will not accept videos longer '
        "than 15 minutes on an unverified channel.</strong> Verify this "
        "channel to lift the limit. It takes a minute and needs a phone "
        "that can receive a text or call.</p>"
        '<ol class="muted" style="line-height:1.7;">'
        '<li>Open <a href="https://www.youtube.com/verify" target="_blank" '
        'rel="noopener">youtube.com/verify</a>, signed in as the same '
        "Google account you just authorized.</li>"
        "<li>Choose text message or voice call and enter the code.</li>"
        "<li>Come back here and re-check.</li>"
        "</ol>"
        '<div class="row">'
        '<a class="btn" href="/setup/youtube">I&rsquo;ve verified &mdash; '
        "re-check</a>"
        f'<a class="btn-ghost btn" href="{other_account_href}">'
        "Use a different account</a>"
        "</div>"
        f"{footer}"
    )


def _render_youtube_body(
    has_secret: bool,
    has_token: bool,
    long_uploads_status: str | None = None,
    nav: bool = True,
) -> str:
    """Render the wizard body for the YouTube step.

    Four states:
      - No client_secret yet: show GCP setup instructions + file upload
      - client_secret uploaded, not authorized yet: show "Authorize" button
      - Authorized but the channel is capped at 15 minutes: block Continue and
        send them to youtube.com/verify. A game is 60-90 minutes and YouTube
        does not refuse an over-length upload -- it accepts it and then deletes
        the video -- so finishing setup here would mean every game silently
        disappears.
      - Authorized and verified: "Continue"

    Skip is always available — YouTube is optional.
    """
    setup_steps = (
        '<ol class="muted" style="line-height:1.7;">'
        "<li>Open the "
        '<a href="https://console.cloud.google.com/" target="_blank" '
        'rel="noopener">Google Cloud Console</a> and create (or pick) '
        "a project.</li>"
        "<li>In the project, open <strong>APIs &amp; Services &rsaquo; "
        "Library</strong>, find <em>YouTube Data API v3</em>, click "
        "<strong>Enable</strong>.</li>"
        "<li>Open <strong>APIs &amp; Services &rsaquo; OAuth consent "
        "screen</strong>, configure as <em>External</em>, and add these "
        "scopes:"
        '<pre style="margin:0.4rem 0;font-size:11px;">'
        "https://www.googleapis.com/auth/youtube.upload\n"
        "https://www.googleapis.com/auth/youtube"
        "</pre>"
        "Add your own Google account as a Test user.</li>"
        "<li>Under <strong>Audience</strong>, click <strong>Publish app</strong> "
        "to move it from <em>Testing</em> to <em>In production</em>. While it is "
        "in Testing, Google ends the sign-in after 7 days and uploads stop until "
        "you authorize again. Google may first ask for a home page, a privacy "
        "policy link and an authorized domain under <strong>Branding</strong>; "
        "a page you own (such as your GitHub profile) will do. When you "
        "authorize, Google says it hasn&rsquo;t verified the app: that is "
        "expected for your own project, so choose <strong>Advanced</strong>, "
        "then <strong>Go to</strong> your app, then <strong>Allow</strong>.</li>"
        "<li>Open <strong>APIs &amp; Services &rsaquo; Credentials</strong>, "
        "click <strong>Create credentials &rsaquo; OAuth client ID</strong>, "
        "pick <em>Desktop app</em>, and authorize "
        "<code>http://127.0.0.1:8765/auth/youtube/callback</code> as a "
        "redirect URI.</li>"
        "<li>Download the JSON file and upload it below.</li>"
        "</ol>"
    )
    why_byo = (
        '<p class="muted">Why your own GCP project? '
        "YouTube counts API usage per project, so if every soccer-cam install "
        "shared one client they would all draw on the same daily allowance. "
        "With your own project that allowance is yours alone, and normal use "
        "stays well inside it. (Separately, YouTube caps how many videos an "
        "account may upload in a day. That limit follows your channel rather "
        "than the project, so no project setup changes it.)</p>"
    )
    upload_form = (
        '<form method="post" action="/setup/youtube/upload" '
        'enctype="multipart/form-data" '
        'style="display:flex;flex-direction:column;gap:8px;'
        'border:1px solid var(--rule);padding:14px;">'
        '<label style="font-family:var(--mono);font-size:11px;'
        "letter-spacing:0.12em;text-transform:uppercase;"
        'color:var(--text-mute);">Upload client_secret.json'
        '<input type="file" name="client_secret" accept="application/json" '
        'required style="font-family:var(--mono);"></label>'
        '<button class="btn" type="submit" style="align-self:flex-start;">'
        "Upload</button>"
        "</form>"
    )
    skip_form = (
        '<form method="post" action="/setup/youtube/skip" '
        'style="display:inline;">'
        '<button class="btn-ghost btn" type="submit">'
        "Skip &mdash; set up later</button></form>"
    )
    # Nested inside the publisher step's disclosure, that step owns Back/Skip.
    nav_row = (
        '<div class="row" style="margin-top:18px;">'
        '<a class="btn-ghost btn" href="/setup/ttt">Back</a>'
        f"{skip_form}"
        "</div>"
        if nav
        else ""
    )
    if not has_secret:
        body = (
            "<p>Soccer-cam can upload your finished games to <strong>your own"
            " YouTube channel</strong>. This step is optional and can also "
            'be set up later from the <a href="/">dashboard</a>.</p>'
            f"{why_byo}"
            "<h3>One-time setup</h3>"
            f"{setup_steps}"
            f"{upload_form}"
            f"{nav_row}"
        )
        return body
    if not has_token:
        body = (
            "<p><span style='color:var(--signal-on);'>&#10003;</span> "
            "<code>client_secret.json</code> uploaded. Now sign into the "
            "Google account whose YouTube channel should receive the "
            "uploads.</p>"
            "<p>The browser will redirect you to Google, you'll sign in, "
            "Google will redirect you back here, and the resulting token "
            "will be saved to <code>&lt;storage&gt;/youtube/token.json</code>."
            "</p>"
            '<div class="row">'
            '<a class="btn" href="/auth/youtube/start?return_to=/setup/youtube">'
            "Authorize with YouTube</a>"
            "</div>"
            f"{nav_row}"
        )
        return body
    if long_uploads_blocked(long_uploads_status):
        # Do not let them finish. Every game would be accepted and then
        # silently deleted by YouTube.
        return _unverified_channel_body(
            "/auth/youtube/start?return_to=/setup/youtube",
            f'<div class="row" style="margin-top:18px;">{skip_form}</div>',
        )
    verified_note = (
        '<p class="muted"><span style="color:var(--signal-on);">&#10003;</span> '
        "Channel verified &mdash; full-length games can be uploaded.</p>"
        if long_uploads_status == "allowed"
        else ""
    )
    body = (
        "<p><span style='color:var(--signal-on);'>&#10003;</span> "
        "Authorized &mdash; soccer-cam can upload to this YouTube channel.</p>"
        f"{verified_note}"
        '<div class="row">'
        '<a class="btn-ghost btn" href="/auth/youtube/start?return_to=/setup/youtube">'
        "Re-authorize a different account</a>"
        '<a class="btn" href="/setup/summary">Continue</a>'
        "</div>"
    )
    return body


def team_sharing_note(team_privacy: str = "unlisted", usual: str = "private") -> str:
    """Who can watch the uploads, for the current settings."""
    team_privacy = (team_privacy or "unlisted").lower()
    who = {
        "unlisted": "anyone with the link can watch",
        "public": "anyone can find and watch them",
    }.get(team_privacy, "teammates can't play them")
    return (
        "<p>Finished games upload by themselves. Team games are "
        f"{html.escape(team_privacy.capitalize())}: {who}. Others are "
        f"{html.escape((usual or 'private').capitalize())}. Goal clips follow your "
        'team&rsquo;s own setting. Change this in <a href="/config#YOUTUBE">Settings'
        "</a> under YouTube.</p>"
    )


def _render_ttt_body(
    status: dict,
    choices: dict[str, str] | None,
    configured_id: str,
    *,
    manage: bool = False,
    message: str = "",
    shared_team_ids: list[str] | None = None,
    sharing_note: str | None = None,
) -> str:
    note = team_sharing_note() if sharing_note is None else sharing_note
    path = "/setup/ttt/team" if manage else "/setup/ttt"
    nav = (
        '<a class="btn-ghost btn" href="/">Back to status</a>'
        if manage
        else '<a class="btn-ghost btn" href="/setup/tracking">Back</a>'
        '<form method="post" action="/setup/ttt/skip" class="inline">'
        '<button type="submit" class="btn-ghost btn">Choose a team later</button></form>'
    )
    alert = f'<p class="warn">{html.escape(message)}</p>' if message else ""
    if status.get("authenticated"):
        ident = html.escape(status.get("identity") or "?")
        content = f"<p class='ok'>Signed in as <code>{ident}</code>.</p>"
        if choices:
            chosen = select_recording_team(choices, configured_id)
            if chosen is None:
                content += '<p class="warn">Choose an available team to report new recordings.</p>'
            options = ['<option value="">Choose a team</option>']
            for team_id, name in sorted(
                choices.items(), key=lambda item: item[1].casefold()
            ):
                selected = " selected" if team_id == chosen else ""
                options.append(
                    f'<option value="{html.escape(team_id)}"{selected}>'
                    f"{html.escape(name or team_id)}</option>"
                )
            label = "Use one team" if shared_team_ids else "Save recording team"
            if not manage:
                label = "Use this team and continue"
            content += (
                "<p>Choose which team receives recordings from this installation "
                "and provides the schedule for game matching.</p>"
                f'<form method="post" action="{path}">'
                '<label for="ttt-team">Recording team</label> '
                f'<select id="ttt-team" name="team_id" required>{"".join(options)}</select> '
                f'<button type="submit" class="btn">{label}</button></form>'
            )
            if manage and (len(choices) > 1 or shared_team_ids):
                sharing = set(shared_team_ids or [])
                boxes = []
                for team_id, name in sorted(
                    choices.items(), key=lambda item: item[1].casefold()
                ):
                    checked = " checked" if team_id in sharing else ""
                    boxes.append(
                        '<label><input type="checkbox" name="team_ids" '
                        f'value="{html.escape(team_id)}"{checked}> '
                        f"{html.escape(name or team_id)}</label>"
                    )
                if not sharing.issubset(choices):
                    content += '<p class="warn">Some saved teams are unavailable. Select the teams this camera should use.</p>'
                content += (
                    '<form method="post" action="/setup/ttt/shared-teams" class="col">'
                    "<fieldset><legend>Share this camera across teams</legend>"
                    '<p class="muted">Select at least two teams. Soccer Cam checks their '
                    "schedules and asks you to choose a game when they overlap.</p>"
                    f'<div class="col">{"".join(boxes)}</div></fieldset>'
                    '<button type="submit" class="btn">Save shared teams</button></form>'
                )
        elif choices is None:
            content += (
                '<p class="warn">Team choices are unavailable. Try again when Team Tech Tools is reachable.</p>'
                f'<p><a class="btn btn-ghost" href="/login?return_to={path}">Sign in again</a></p>'
            )
        else:
            content += '<p class="warn">This account has no managed teams. Ask a team admin to give you camera access.</p>'
        if choices and manage:
            content += note
        return f"{content}{alert}<div class='row'>{nav}</div>"
    return (
        "<p>Sign in to <strong>Team Tech Tools</strong> to link this camera to "
        "your team. Signing in makes you camera manager for your teams.</p>"
        + (note if manage else "")
        + f'<p><a class="btn" href="/login?return_to={path}">'
        "Sign in to Team Tech Tools</a></p>"
        "<p class='muted'>Opens Team Tech Tools in your browser. Sign in there "
        "however you normally do, approve this camera, and you'll come back "
        "here.</p>"
        f"{alert}<div class='row'>"
        + (
            nav
            if manage
            else '<a class="btn-ghost btn" href="/setup/tracking">Back</a>'
            '<a class="btn-ghost btn" href="/setup/youtube">Skip &mdash; sign in later</a>'
        )
        + "</div>"
    )


def _render_publisher_youtube_body(
    conn: dict,
    byo_body: str,
    long_uploads_status: str | None = None,
    *,
    sharing_note: str | None = None,
) -> str:
    """YouTube step when the build carries the publisher (TTT) client."""
    from video_grouper.web.youtube_connect import (
        FREE_PROJECT_HTML,
        LAST_STEP_HTML,
        NO_CHANNEL_HTML,
    )

    note = team_sharing_note() if sharing_note is None else sharing_note
    back = "/setup/youtube"
    nav_back = '<a class="btn-ghost btn" href="/setup/ttt">Back</a>'
    skip = (
        '<form method="post" action="/setup/youtube/skip" class="inline">'
        '<button class="btn-ghost btn" type="submit">Skip &mdash; set up later'
        "</button></form>"
    )
    if conn["connected"] and conn["quota_project"]:
        if long_uploads_blocked(long_uploads_status):
            return _unverified_channel_body(
                f"/auth/youtube/connect?return_to={back}",
                f'<div class="row" style="margin-top:18px;">{nav_back}{skip}</div>',
            )
        return (
            "<p class='ok'>YouTube connected.</p>"
            + note
            + FREE_PROJECT_HTML.format(html.escape(conn["quota_project"]))
            + (NO_CHANNEL_HTML if conn["no_channel"] else "")
            + '<div class="row">'
            + nav_back
            + '<a class="btn-ghost btn" '
            f'href="/auth/youtube/connect?return_to={back}">'
            "Use a different account</a>"
            '<a class="btn" href="/setup/summary">Continue</a></div>'
        )
    if conn["connected"]:
        label = "Show progress" if conn["provisioning"] else "Set up my allowance"
        return (
            f"<p class='ok'>YouTube connected.</p>{LAST_STEP_HTML}"
            f'<div class="row">{nav_back}'
            f'<a class="btn" href="/auth/youtube/quota?return_to={back}">{label}</a>'
            f"{skip}</div>"
        )
    return (
        f"{note}"
        "<p>Google asks which account and channel to use. It shows the name "
        "<strong>Team Tech Tools</strong>: that is Soccer-Cam&rsquo;s sign-in.</p>"
        f'<p><a class="btn" href="/auth/youtube/connect?return_to={back}">'
        "Connect YouTube</a></p>"
        '<details class="auth-details"><summary>Use my own Google Cloud client '
        f"instead</summary>{byo_body}</details>"
        f'<div class="row">{nav_back}{skip}</div>'
    )


def _carry_ttt_tokens(
    service_storage: str | None, wizard_storage: str, api_base_url: str
) -> None:
    """Move the TTT sign-in to the storage folder the wizard just configured.

    The TTT step signs in through the running service, which writes
    ``ttt/tokens.json`` under *its* storage folder. When the wizard picked a
    different folder, the restarted service would otherwise come up signed
    out. An existing file for the selected endpoint takes precedence.

    A move, not a copy, under the session's refresh lock: TTT rotates refresh
    tokens, so two copies would let one install spend the token the other
    still holds and be signed out on its next refresh. Called once the config
    is saved, so the service switches to the new folder right after.
    """
    if not service_storage or not wizard_storage:
        return
    from video_grouper.utils.locking import FileLock

    src = saved_session_path(service_storage, api_base_url)
    dst = saved_session_path(wizard_storage, api_base_url)
    if dst.exists() or src.resolve() == dst.resolve():
        return
    try:
        with FileLock(str(src), timeout=30):
            session = read_saved_session(src, api_base_url)
            if session is None:
                return
            dst.parent.mkdir(parents=True, exist_ok=True)
            with dst.open("x", encoding="utf-8") as output:
                json.dump(session, output)
            src.unlink(missing_ok=True)
    except FileExistsError:
        return
    except (OSError, TimeoutError) as exc:
        logger.warning("SETUP: could not move TTT sign-in to %s: %s", dst, exc)


def _render_steps(active: str) -> str:
    parts = []
    for step in _STEPS:
        cls = "step now" if step == active else "step"
        parts.append(f'<span class="{cls}">{html.escape(_STEP_LABELS[step])}</span>')
    return '<div class="steps">' + " &rsaquo; ".join(parts) + "</div>"


def _page(
    active: str,
    title: str,
    lede: str,
    body: str,
    onboarding_complete: bool = False,
) -> str:
    # Defaults to False: this is the wizard, so assume setup is unfinished
    # unless the caller knows better. Status is dropped from the nav while
    # that holds, because "/" would redirect straight back here.
    return (
        _PAGE_TEMPLATE.replace("__CHROME_HEAD__", chrome.head(f"Setup · {title}"))
        .replace(
            "__CHROME_TOPBAR__",
            chrome.tally()
            + chrome.topbar("/setup", onboarding_complete=onboarding_complete),
        )
        .replace("<__STEPS__>", _render_steps(active))
        .replace("__TITLE__", title)
        .replace("__LEDE__", lede)
        .replace("__BODY__", body)
    )


def _redirect_with_cookie(target: str, token: str) -> RedirectResponse:
    resp = RedirectResponse(url=target, status_code=303)
    resp.set_cookie(
        key=cookie_name(),
        value=token,
        max_age=3600,  # 1 hour is plenty for any onboarding session
        httponly=True,
        samesite="lax",
    )
    return resp


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


# ── Camera settings step (Reolink): what setup will set, Apply, the result ──

# Owner-facing names for the setting groups. A group not listed here (a later
# addition) is shown under its own name rather than dropped.
_GROUP_LABELS = {
    "encoder": "Video quality",
    "recording": "Recording",
    "time": "Clock",
    "image": "Picture",
    "network": "Network address",
}

# status -> (badge text, badge modifier, panel modifier)
_STATUS_LOOK = {
    "would apply": ("Will set", "", "panel--accent"),
    "already set": ("Already set", "badge--on", "panel--ok"),
    "applied": ("Done", "badge--on", "panel--ok"),
    "skipped": ("Left as is", "", ""),
    "needs owner": ("Needs you", "badge--warn", "panel--warn"),
    "refused": ("Refused", "badge--bad", "panel--bad"),
    "not applied": ("Did not take", "badge--bad", "panel--bad"),
    "unreachable": ("No answer", "badge--bad", "panel--bad"),
}


# The camera's address is left as the router gives it unless the owner opts in:
# soccer-cam finds the camera again when it changes (cameras/relocate.py), and a
# fixed address collides with another device unless it is reserved in the
# router, and cannot be reached on any other network.
NETWORK_LEFT_ALONE = (
    "The camera keeps the address your router gives it. If the router gives it a "
    "new one, soccer-cam finds the camera again by itself."
)


def _network_opt_in(result) -> str:
    """The network card's plan text and its opt-in (off unless ticked)."""
    mac = html.escape(str(result.after.get("mac") or "unknown"))
    return (
        f"<p>{html.escape(NETWORK_LEFT_ALONE)}</p>"
        '<label class="row"><input type="checkbox" name="network" value="1"> '
        "Keep this address fixed (advanced)</label>"
        '<p class="hint">Only if you also reserve this address for the camera in '
        f"your router (MAC {mac}): otherwise the router can give it to another "
        "device. With a fixed address the camera cannot be reached on any other "
        "network, and changing it back needs the camera's own network settings.</p>"
    )


# What each group's settings mean for the owner, once they are (to be) set. The
# values themselves are folded away beneath.
_GROUP_MEANINGS = {
    "encoder": "The best quality your camera offers.",
    "recording": "Records all the time, and makes room by deleting the oldest.",
    "time": "Keeps the right time by itself.",
    "image": "Colours and light for outdoor games.",
}


def _settings_text(result) -> str:
    meaning = _GROUP_MEANINGS.get(result.group)
    summary = html.escape(result.summary)
    if not meaning or result.status not in ("would apply", "already set", "applied"):
        return f"<p>{summary}</p>"
    return (
        f"<p>{meaning}</p><details><summary>Details</summary><p>{summary}</p></details>"
    )


def _nothing_to_set(results) -> bool:
    """Whether the camera already has everything setup would set. The fixed
    address is an extra, so an offer of it does not count; recording is skipped
    only for a camera that switches it by itself."""
    return bool(results) and all(
        r.status == "already set"
        or (r.group, r.status) in (("network", "would apply"), ("recording", "skipped"))
        for r in results
    )


def _settings_outcome(results) -> list[dict]:
    """What the review step says about each group."""
    return [
        {"group": r.group, "status": r.status, "summary": r.summary} for r in results
    ]


def _settings_card(result, *, plan: bool) -> str:
    """One setting group as a panel: name, status, what it sets, and why not."""
    label = _GROUP_LABELS.get(result.group, result.group.title())
    text, badge, panel = _STATUS_LOOK.get(result.status, (result.status, "", ""))
    network_offer = (
        plan and result.group == "network" and result.status == "would apply"
    )
    if network_offer:
        text, badge, panel = "Optional", "", ""
    parts = [
        f'<section class="panel {panel}">',
        '<div class="row row--between">',
        f"<h2>{html.escape(label)}</h2>",
        f'<span class="badge {badge}">{html.escape(text)}</span>',
        "</div>",
        _network_opt_in(result) if network_offer else _settings_text(result),
    ]
    if result.group == "network" and result.status in ("would apply", "applied"):
        if network_offer:
            parts.append('<p class="hint">If ticked, the address is fixed at:</p>')
        values = result.after
        rows = "".join(
            f'<span class="k">{k}</span><span class="v">{html.escape(str(values.get(key) or ""))}</span>'
            for k, key in (
                ("Address", "ip"),
                ("Mask", "mask"),
                ("Gateway", "gateway"),
                ("DNS", "dns1"),
            )
        )
        parts.append(f'<div class="kv">{rows}</div>')
    if result.detail:
        parts.append(f'<p class="hint">{html.escape(result.detail)}</p>')
    if plan and result.group == "image" and result.status == "would apply":
        parts.append(
            '<input type="hidden" name="image_offered" value="1">'
            '<label class="row"><input type="checkbox" name="image" value="1" checked> '
            "Use this picture profile</label>"
        )
    parts.append("</section>")
    return "".join(parts)


def _camera_settings_body(results, *, plan: bool, known_as: str = "") -> str:
    """The camera-settings step: the plan (``plan=True``) with Apply, or the
    outcome of applying it. ``known_as`` names the configured camera this one
    turned out to be."""
    # After Apply the page's own lede ("What the camera reports now.") says it.
    ready = plan and _nothing_to_set(results)
    lines = []
    if ready:
        lines.append(
            '<div class="banner banner--ok"><strong>Your camera is ready for games'
            "</strong></div>"
        )
    elif plan:
        lines.append(
            '<p class="muted">Setup reads the camera and sets what it can. Anything '
            "already right is left as it is.</p>"
        )
    if known_as:
        lines.append(
            '<div class="banner banner--ok">This is your camera '
            f"<strong>{html.escape(known_as)}</strong>; setup updates it rather than "
            "adding another.</div>"
        )
    if results and all(r.status == "unreachable" for r in results):
        lines.append(
            '<div class="banner banner--bad">Could not reach the camera. Check it is '
            "powered and on this network, then try again, or carry on and set it up "
            "later from the dashboard.</div>"
        )
    lines.extend(_settings_card(r, plan=plan) for r in results)
    to_apply = plan and not ready and any(r.status != "unreachable" for r in results)
    retry = (not plan) and any(not r.ok for r in results)
    buttons = ['<a class="btn-ghost btn" href="/setup/camera">Back</a>']
    # Trying again re-reads the camera first, so the owner sees what is there now.
    if retry or (plan and results and all(r.status == "unreachable" for r in results)):
        buttons.append(
            '<a class="btn btn-secondary" href="/setup/camera/configure">Try again</a>'
        )
    if to_apply:
        buttons.append('<a class="btn-ghost btn" href="/setup/tracking">Skip</a>')
        buttons.append('<button class="btn" type="submit">Apply</button>')
    else:
        if ready and any(r.status == "would apply" for r in results):
            buttons.append(
                '<button class="btn btn-secondary" type="submit">Fix the address</button>'
            )
        buttons.append('<a class="btn" href="/setup/tracking">Continue</a>')
    lines.append(f'<div class="row">{"".join(buttons)}</div>')
    return (
        '<form method="post" action="/setup/camera/configure">'
        + "".join(lines)
        + "</form>"
    )


def _camera_page(body: str) -> str:
    return _page(
        "camera",
        "Camera",
        "Find the camera on your network, or enter it yourself.",
        body,
    )


def _camera_body(state, message: str = "") -> str:
    """Return the camera step's form markup for a wizard state.

    Split out from the route so it can be rendered without a request --
    the preview harness and tests both build this page directly.
    """
    # Scanning is the primary path: most people do not know their camera's
    # address, and the camera can simply be asked. Typing a name and address
    # is still here, folded away, for a camera on another subnet or with
    # ONVIF discovery turned off.
    manual_open = " open" if state.camera_ip else ""
    kept = bool(state.camera_password)
    password_hint = (
        '<span class="hint">Password kept. Leave empty to use it.</span>'
        if kept
        else ""
    )
    alert = f'<p class="warn">{html.escape(message)}</p>' if message else ""
    return (
        f"{alert}"
        '<form method="post" action="/setup/camera" id="camera-form">'
        '<section class="panel">'
        '<div class="btn-row">'
        '<button type="button" class="btn" id="scan-btn">'
        "Scan for cameras</button>"
        '<span id="scan-result" class="hint" role="status" aria-live="polite">'
        "</span>"
        "</div>"
        '<div class="progress" id="scan-bar" hidden>'
        '<div class="progress-fill" id="scan-bar-fill"></div>'
        "</div>"
        '<div id="scan-list" class="path-list" style="margin-top:12px"></div>'
        "</section>"
        "<label>Username"
        f'<input name="camera_username" id="camera-username" type="text" value="{html.escape(state.camera_username)}" required></label>'
        "<label>Password"
        '<input name="camera_password" id="camera-password" type="password" value="" '
        'placeholder="The password you set in the camera&#x27;s own app"'
        f"{'' if kept else ' required'}>{password_hint}"
        "</label>"
        f'<details class="panel"{manual_open}>'
        "<summary>Enter the camera manually</summary>"
        '<p class="hint">For a camera on a different network, or one with '
        "ONVIF discovery switched off.</p>"
        "<label>IP address"
        f'<input name="camera_ip" id="camera-ip" type="text" value="{html.escape(state.camera_ip)}" placeholder="192.168.1.100" required>'
        "</label>"
        "<label>Name"
        f'<input name="camera_name" id="camera-name" type="text" value="{html.escape(state.camera_name)}" required>'
        '<span class="hint">Anything you like, such as <code>field</code>.</span>'
        "</label>"
        "<label>Make"
        '<select name="camera_type" id="camera-type" required>'
        f'<option value="dahua" {"selected" if state.camera_type == "dahua" else ""}>Dahua</option>'
        f'<option value="reolink" {"selected" if state.camera_type == "reolink" else ""}>Reolink</option>'
        "</select>"
        '<span class="hint">Set for you when you pick a scanned camera.</span>'
        "</label>"
        "</details>"
        '<div class="row">'
        '<button type="button" class="btn btn-secondary" id="test-btn">'
        "Test connection</button>"
        '<span id="test-result" class="hint"></span>'
        "</div>"
        '<div class="row">'
        '<a class="btn-ghost btn" href="/setup/storage">Back</a>'
        '<button class="btn-ghost btn" type="submit" form="camera-skip-form" '
        "formnovalidate>Skip &mdash; add a camera later</button>"
        '<button class="btn" type="submit">Next</button>'
        "</div></form>"
        # Its own form: the camera form's fields are required, and a skip
        # must not submit (or be blocked by) them.
        '<form method="post" action="/setup/camera/skip" id="camera-skip-form">'
        "</form>" + _CAMERA_SCAN_JS + _CAMERA_TEST_JS
    )


def build_router(
    config_path: Path,
    service_storage: str | None = None,
    ttt_api_base_url: str = "",
    ttt_client: TTTApiClient | None = None,
) -> APIRouter:
    """Build the wizard router. Persists to ``config_path`` on submit.

    ``service_storage`` is the running service's storage folder, where the
    TTT sign-in writes ``ttt/tokens.json``. ``None`` hides TTT status.
    """
    router = APIRouter(prefix="/setup")
    api_base_url = resolve_api_base_url(ttt_api_base_url)

    def _get_or_create(request: Request):
        """The wizard state for this browser, seeded from a finished setup.

        A fresh state on a configured install starts from its storage path:
        the dashboard's "Add a camera" link enters at the camera step, past
        the storage step, and finishing must not then fail as incomplete or
        write the storage step's default over the real path.
        """
        token, state = get_or_create(request.cookies.get(cookie_name()))
        if not state.storage_path:
            existing = _finished_config()
            if existing is not None:
                state.storage_path = existing.storage.path
        return token, state

    def _existing_config() -> Config | None:
        """Read the config that setup will merge into, if available."""
        if not config_path.exists():
            return None
        try:
            return load_config(config_path)
        except Exception as exc:
            logger.warning("SETUP: could not read %s (%s)", config_path, exc)
            return None

    def _sharing_note() -> str:
        existing = _existing_config()
        if existing is None:
            return team_sharing_note()
        return team_sharing_note(
            existing.youtube.team_game_privacy, existing.youtube.privacy_status
        )

    def _finished_config() -> Config | None:
        existing = _existing_config()
        return existing if existing and existing.setup.onboarding_completed else None

    @router.get("/", response_class=HTMLResponse)
    def setup_root(request: Request) -> RedirectResponse:
        return RedirectResponse(url="/setup/welcome", status_code=303)

    @router.get("/welcome", response_class=HTMLResponse)
    def welcome(request: Request) -> HTMLResponse:
        token, _ = _get_or_create(request)
        first_recording_link = (
            '<a class="btn btn-ghost" href="/setup/getting-started">'
            "First recording guide</a>"
            if _finished_config() is not None
            else ""
        )
        body = (
            "<p>Choose where videos are saved and connect your camera. You can "
            "add phone notifications and team calendars later.</p>"
            '<p class="row"><a class="btn" href="/setup/storage">Get started</a>'
            f"{first_recording_link}</p>"
        )
        resp = HTMLResponse(
            _page(
                "welcome",
                "Welcome to Soccer-Cam",
                "First-time setup.",
                body,
            )
        )
        resp.set_cookie(
            key=cookie_name(),
            value=token,
            max_age=3600,
            httponly=True,
            samesite="lax",
        )
        return resp

    @router.get("/getting-started", response_class=HTMLResponse)
    def getting_started() -> Response:
        config = _finished_config()
        if config is None:
            return RedirectResponse(url="/setup/welcome", status_code=303)
        return HTMLResponse(render_getting_started(config))

    @router.get("/storage", response_class=HTMLResponse)
    def storage_get(request: Request) -> HTMLResponse:
        token, state = _get_or_create(request)
        resp = HTMLResponse(
            _storage_page(state.storage_path or _default_storage_path())
        )
        resp.set_cookie(
            key=cookie_name(),
            value=token,
            max_age=3600,
            httponly=True,
            samesite="lax",
        )
        return resp

    def _storage_page(path: str, problem_html: str = "") -> str:
        path_val = html.escape(path)
        is_windows = os.name == "nt"
        # On Windows, prefer the native tray-mediated picker (QFileDialog).
        # On Linux/Docker, the server-side browser is the only option since
        # no PyQt tray is running. The page-level JS picks the right one.
        if is_windows:
            help_html = (
                '<span class="muted">Games can take tens of GB. If you choose a USB '
                f"drive, keep it plugged in.{_free_space(path)}</span>"
            )
        else:
            help_html = (
                '<span class="muted">Games can take tens of GB. In Docker this is '
                "the folder inside the container (usually "
                f"<code>/app/shared_data</code>).{_free_space(path)}</span>"
            )
        body = (
            problem_html
            + '<form method="post" action="/setup/storage" id="storage-form">'
            "<label>Storage path"
            f'<input name="storage_path" id="storage-input" type="text" '
            f'value="{path_val}" required spellcheck="false" '
            'style="font-family: ui-monospace, Consolas, monospace;">'
            f"{help_html}"
            "</label>"
            '<div class="row">'
            '<button type="button" class="btn btn-ghost" id="browse-btn">'
            "Browse…</button>"
            "</div>"
            '<div id="browse-modal" style="display:none; margin-top:0.75rem; '
            "padding:12px; border:1px solid var(--color-border); "
            'border-radius:4px; background:var(--color-bg-card);"></div>'
            '<div class="row">'
            '<a class="btn-ghost btn" href="/setup/welcome">Back</a>'
            '<button class="btn" type="submit">Next</button>'
            "</div></form>" + _STORAGE_PICKER_JS
        )
        return _page("storage", "Storage", "Where do videos go?", body)

    @router.get("/storage/browse", response_class=HTMLResponse)
    def storage_browse(at: str | None = Query(None)) -> HTMLResponse:
        """Render a directory listing fragment for the in-page browse modal.

        ``at`` is the directory to list. Empty/missing → top level
        (drives on Windows, root on Unix). Accepts UNC paths
        (``\\\\server\\share``) so users can pick into network shares
        the service can reach.
        """
        # Persistent header lets users type any path (drive letter,
        # UNC, anywhere) and Go to it — useful for network shares
        # that aren't in the drive listing.
        current = at or ""
        header_html = (
            '<form id="browse-go-form" class="row" style="margin-bottom:0.5rem;">'
            f'<input id="browse-go-input" type="text" value="{html.escape(current)}" '
            'placeholder="C:\\path\\to\\folder or \\\\server\\share" '
            'spellcheck="false" '
            'style="flex:1; font-family: ui-monospace, Consolas, monospace;">'
            '<button type="submit" class="btn btn-ghost">Go</button>'
            '<button type="button" class="btn btn-ghost" id="browse-close">Close</button>'
            "</form>"
        )

        if not current:
            if os.name == "nt":
                drives = _list_drives()
                drive_buttons = "".join(
                    f'<button type="button" class="path-chip" '
                    f'data-path="{html.escape(p)}">{html.escape(p)}</button>'
                    for p in drives
                )
                network_help = (
                    '<div class="muted" style="margin-top:0.75rem;">'
                    "Network share? Type the UNC path "
                    "(<code>\\\\server\\share</code>) into the box above "
                    "and click Go. Per-user mapped letter drives won't "
                    "appear here — the service runs under an account of its own "
                    "and doesn't see your session's drive mappings."
                    "</div>"
                )
                return HTMLResponse(
                    header_html
                    + '<div class="muted">Local drives</div>'
                    + f'<div class="path-list">{drive_buttons}</div>'
                    + network_help
                )
            return HTMLResponse(
                header_html
                + '<div class="muted">Filesystem</div>'
                + '<div class="path-list">'
                + '<button type="button" class="path-chip" data-path="/">/</button>'
                + "</div>"
            )

        path_obj = Path(current)
        try:
            is_dir = path_obj.is_dir()
        except OSError as exc:
            return HTMLResponse(
                header_html
                + f'<div class="banner banner--bad">Cannot access: {html.escape(str(path_obj))} '
                + f"&mdash; {html.escape(str(exc))}</div>"
            )
        if not is_dir:
            return HTMLResponse(
                header_html
                + f'<div class="banner banner--bad">Not a directory: {html.escape(str(path_obj))}</div>'
            )

        # Parent navigation. Drive roots (C:\) and UNC share roots
        # (\\server\share) loop back on .parent — send those to the
        # top-level "Drives" view instead.
        parent = path_obj.parent
        s = str(path_obj)
        is_drive_root = os.name == "nt" and str(parent) == s
        is_unc_share_root = (
            os.name == "nt" and s.startswith("\\\\") and len(path_obj.parts) <= 2
        )
        if is_drive_root or is_unc_share_root:
            parent_html = (
                '<button type="button" class="path-chip" data-path="">← Drives</button>'
            )
        else:
            parent_html = (
                '<button type="button" class="path-chip" '
                f'data-path="{html.escape(str(parent))}">'
                f"← {html.escape(parent.name or str(parent))}</button>"
            )

        subdirs = _list_subdirs(str(path_obj))
        subdir_buttons = "".join(
            f'<button type="button" class="path-chip" '
            f'data-path="{html.escape(str(path_obj / name))}">'
            f"{html.escape(name)}/</button>"
            for name in subdirs
        )
        if not subdirs:
            subdir_buttons = '<span class="muted">(no subdirectories)</span>'

        return HTMLResponse(
            header_html
            + '<div class="row" style="justify-content:space-between;">'
            + f"<div>{parent_html}</div>"
            + '<button type="button" class="btn" id="use-this-path" '
            + f'data-path="{html.escape(str(path_obj))}">Use this folder</button>'
            + "</div>"
            + '<div class="muted" style="margin-top:0.5rem; '
            + 'font-family: ui-monospace, Consolas, monospace;">'
            + f"{html.escape(str(path_obj))}</div>"
            + '<div class="path-list" style="margin-top:0.5rem;">'
            + f"{subdir_buttons}</div>"
        )

    @router.post("/storage", response_class=HTMLResponse)
    def storage_post(request: Request, storage_path: str = Form(...)) -> Response:
        token = request.cookies.get(cookie_name())
        state = get(token)
        if state is None:
            return RedirectResponse(url="/setup/welcome", status_code=303)
        chosen = storage_path.strip()
        if os.name == "nt" and chosen:
            problem = cannot_save_in(chosen)
            if problem:
                return HTMLResponse(
                    _storage_page(chosen, storage_problem_html(chosen, problem)),
                    status_code=422,
                )
        state.storage_path = chosen
        return _redirect_with_cookie("/setup/camera", token)

    @router.get("/camera", response_class=HTMLResponse)
    def camera_get(request: Request, add: bool = Query(False)) -> HTMLResponse:
        token, state = _get_or_create(request)
        if add:
            # From the dashboard's "Add a camera". Saving upserts by name, so
            # a pre-filled name a configured camera already carries would
            # replace that camera rather than add one.
            existing = _finished_config()
            taken = {c.name.lower() for c in existing.cameras} if existing else set()
            if state.camera_name.lower() in taken:
                state.camera_name = _free_camera_name(taken)
        # No password echo on render (sensitive)
        resp = HTMLResponse(_camera_page(_camera_body(state)))
        resp.set_cookie(
            key=cookie_name(),
            value=token,
            max_age=3600,
            httponly=True,
            samesite="lax",
        )
        return resp

    @router.post("/camera/scan")
    async def camera_scan() -> dict:
        """Ask the local network which cameras are on it.

        Two methods at once, because neither is sufficient alone:

        * ONVIF WS-Discovery -- gives a model name without credentials, but
          only when the owner has enabled ONVIF. Reolink ships with it **off**
          (``GetNetPort`` reports ``onvifEnable: 0``), so on its own this finds
          nothing for most Reolink owners.
        * A sweep of the attached networks, fingerprinting whatever answers on
          port 80. Both vendors identify themselves in how they reject an
          unauthenticated request, so this works with ONVIF off.

        No credentials are involved either way. ``/camera/identify`` is what
        confirms the make once the user supplies them.
        """
        from video_grouper.cameras.discovery import discover_cameras

        try:
            devices = await discover_cameras(3.0)
        except Exception as exc:
            logger.warning("Camera scan failed: %s", exc)
            return {"ok": False, "devices": [], "message": f"Scan failed: {exc}"}

        return {
            "ok": True,
            "devices": [
                {
                    "ip": d.ip,
                    "name": d.name,
                    "hardware": d.hardware,
                    "vendor": d.vendor,
                    "label": d.label,
                }
                for d in devices
            ],
        }

    @router.get("/camera/scan/stream")
    async def camera_scan_stream() -> StreamingResponse:
        """Stream scan progress, then the result, as server-sent events.

        The progress is real, not a pacifier: the sweep knows every address it
        intends to check before it starts, and reports each one as it lands.
        The ONVIF probe cannot be measured that way -- it is a fixed listen
        window -- so once the sweep finishes the client is told it is waiting
        on ONVIF rather than being shown a bar that invents movement.

        GET because EventSource only issues GETs. Safe: the scan changes
        nothing on this machine, and the same-origin Host allowlist still
        applies (see auth_server's middleware).
        """
        from video_grouper.cameras.discovery import discover_cameras

        # Updated from the sweep callback, sampled by the generator. A shared
        # cell rather than a queue: 1270 addresses would mean 1270 events, and
        # the client only ever needs the latest number.
        state = {"done": 0, "total": 0}

        def on_progress(done: int, total: int) -> None:
            state["done"] = done
            state["total"] = total

        async def events():
            task = asyncio.create_task(discover_cameras(3.0, on_progress))
            try:
                while not task.done():
                    yield _sse("progress", state)
                    await asyncio.sleep(0.15)

                devices = await task
            except Exception as exc:
                logger.warning("Camera scan failed: %s", exc)
                yield _sse("failed", {"message": f"Scan failed: {exc}"})
                return

            yield _sse(
                "done",
                {
                    "devices": [
                        {
                            "ip": d.ip,
                            "name": d.name,
                            "hardware": d.hardware,
                            "vendor": d.vendor,
                            "label": d.label,
                        }
                        for d in devices
                    ]
                },
            )

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.post("/camera/identify")
    async def camera_identify(
        request: Request,
        camera_ip: str = Form(""),
        camera_username: str = Form(""),
        camera_password: str = Form(""),
    ) -> dict:
        """Confirm what the device at this address is, using credentials.

        Removes the type dropdown from the common path: the camera tells us
        whether it is Reolink or Dahua, and a successful authenticated probe
        is proof where an ONVIF scope was only a hint.
        """
        ip = camera_ip.strip()
        username = camera_username.strip() or "admin"
        password = camera_password or _kept_password(
            get(request.cookies.get(cookie_name())), ip, username
        )
        if not ip:
            return {"ok": False, "message": "Enter the camera's address first."}
        if not password:
            return {"ok": False, "message": _PASSWORD_FIRST}
        result = await _test_connection(ip, username, password)
        logger.info("SETUP: connection test of %r: %s", ip, result["message"])
        return result

    @router.post("/camera/test")
    async def camera_test(
        camera_type: str = Form(...),
        camera_ip: str = Form(...),
        camera_username: str = Form(...),
        camera_password: str = Form(...),
    ) -> dict:
        """Probe the camera with the user's typed credentials.

        Checks that anything answers there first, so a typo / wrong subnet
        gets a clear message; then runs the camera class's
        ``check_availability`` (HTTP Digest auth for Dahua, Reolink's
        login API for Reolink) for an end-to-end verdict.
        """
        from video_grouper.cameras.discovery import anything_answers

        ip = camera_ip.strip()
        if not ip:
            return {"ok": False, "message": "IP address is empty."}

        # Step 1: is anything there at all?
        if not await anything_answers(ip):
            return {"ok": False, "message": _nothing_answered(ip)}

        # Step 2: real auth check.
        try:
            cam_config = CameraConfig(
                name="setup-probe",
                type=camera_type,
                device_ip=ip,
                username=camera_username,
                password=camera_password,
            )
        except Exception as exc:
            return {"ok": False, "message": f"Bad camera config: {exc}"}

        if camera_type == "dahua":
            from video_grouper.cameras.dahua import DahuaCamera

            cam = DahuaCamera(cam_config, storage_path=str(config_path.parent))
        elif camera_type == "reolink":
            from video_grouper.cameras.reolink import ReolinkCamera

            cam = ReolinkCamera(cam_config, storage_path=str(config_path.parent))
        else:
            return {"ok": False, "message": f"Unknown camera type: {camera_type}"}

        try:
            ok = await cam.check_availability()
        except Exception as exc:
            return {
                "ok": False,
                "message": f"Connect failed: {exc}",
            }
        finally:
            # Ends the camera session (Reolink Logout): each test would
            # otherwise hold one of the camera's few sessions for an hour.
            await cam.close()
        if ok:
            return {"ok": True, "message": f"Connected to {camera_type} at {ip}."}
        return {"ok": False, "message": await _no_camera_message(ip)}

    @router.post("/camera", response_class=HTMLResponse)
    def camera_post(
        request: Request,
        camera_type: str = Form(...),
        camera_name: str = Form(...),
        camera_ip: str = Form(...),
        camera_username: str = Form(...),
        camera_password: str = Form(""),
    ) -> Response:
        token = request.cookies.get(cookie_name())
        state = get(token)
        if state is None:
            return RedirectResponse(url="/setup/welcome", status_code=303)
        entered = {
            "camera_type": camera_type,
            "camera_name": camera_name.strip() or "default",
            "camera_ip": camera_ip.strip(),
            "camera_username": camera_username.strip() or "admin",
        }
        password = camera_password or _kept_password(
            state, entered["camera_ip"], entered["camera_username"]
        )
        if not password:
            # What was typed is shown again but not remembered: the kept password
            # belongs to the address and user name it was entered with.
            shown = replace(state, **entered, camera_password="")
            return HTMLResponse(
                _camera_page(_camera_body(shown, _PASSWORD_FIRST)), status_code=422
            )
        for name, value in entered.items():
            setattr(state, name, value)
        state.camera_password = password
        state.camera_skipped = False
        state.camera_settings = []
        # A Reolink is configured through its own API next; other makes go on.
        nxt = (
            "/setup/camera/configure" if camera_type == "reolink" else "/setup/tracking"
        )
        return _redirect_with_cookie(nxt, token)

    def _reolink_for(state):
        from video_grouper.cameras.reolink import ReolinkCamera

        return ReolinkCamera(
            CameraConfig(
                name=state.camera_name,
                type="reolink",
                device_ip=state.camera_ip,
                username=state.camera_username,
                password=state.camera_password,
            ),
            storage_path=str(config_path.parent),
        )

    def _recognise(state, serial: str, mac: str) -> str:
        """The configured camera with this serial or MAC, by name, or ""."""
        if not config_path.exists() or not (serial or mac):
            return ""
        try:
            cameras = load_config(config_path).cameras
        except Exception:
            return ""
        for cam in cameras:
            if (serial and cam.serial == serial) or (
                mac and cam.mac.lower() == mac.lower()
            ):
                return cam.name
        return ""

    def _settings_step(state):
        """None (go on to the next step) unless this is a Reolink to configure."""
        if (
            state.camera_skipped
            or state.camera_type != "reolink"
            or not state.camera_ip
        ):
            return None
        return state

    @router.get("/camera/configure", response_class=HTMLResponse)
    async def camera_configure_get(request: Request) -> Response:
        """Read the camera and show what setup would set (writes nothing)."""
        from video_grouper.cameras.reolink_setup import configure_reolink

        token = request.cookies.get(cookie_name())
        state = get(token)
        if state is None:
            return RedirectResponse(url="/setup/welcome", status_code=303)
        if _settings_step(state) is None:
            return RedirectResponse(url="/setup/tracking", status_code=303)

        cam = _reolink_for(state)
        try:
            results = await configure_reolink(cam, apply=False)
            try:
                info = await cam.get_device_info()
            except Exception:
                info = {}
        finally:
            await cam.close()
        network = next((r for r in results if r.group == "network"), None)
        state.camera_serial = str(
            (info or {}).get("serial_number") or state.camera_serial
        )
        state.camera_mac = str(
            (network.before.get("mac") if network else "") or state.camera_mac
        )
        known_as = _recognise(state, state.camera_serial, state.camera_mac)
        if known_as:
            state.camera_name = known_as
        if _nothing_to_set(results):
            # There is no Apply to report on, so the review says this.
            state.camera_settings = _settings_outcome(
                [r for r in results if r.status != "would apply"]
            )
        return HTMLResponse(
            _page(
                "camera",
                "Camera settings",
                "Set the camera up for recording games.",
                _camera_settings_body(results, plan=True, known_as=known_as),
            )
        )

    @router.post("/camera/configure", response_class=HTMLResponse)
    async def camera_configure_post(
        request: Request,
        image: str = Form(""),
        image_offered: str = Form(""),
        network: str = Form(""),
    ) -> Response:
        """Apply the settings, then show what the camera reports for each."""
        from video_grouper.cameras.reolink_setup import (
            GROUP_ORDER,
            GroupResult,
            configure_reolink,
        )

        token = request.cookies.get(cookie_name())
        state = get(token)
        if state is None:
            return RedirectResponse(url="/setup/welcome", status_code=303)
        if _settings_step(state) is None:
            return RedirectResponse(url="/setup/tracking", status_code=303)

        # The picture profile is on unless its box was offered and unticked
        # (no box: it was already set, and Apply still reads it back); the
        # network address is changed only when the owner ticked it.
        groups = tuple(
            g
            for g in GROUP_ORDER
            if (g != "image" or image or not image_offered)
            and (g != "network" or network)
        )
        cam = _reolink_for(state)
        try:
            results = await configure_reolink(cam, apply=True, groups=groups)
            if not network:
                # Not changed, but still read: the owner sees what it is (already
                # fixed, an address that needs them, or no answer).
                (net,) = await configure_reolink(cam, apply=False, groups=("network",))
                if net.status == "would apply":
                    net = GroupResult("network", "skipped", NETWORK_LEFT_ALONE)
                results.append(net)
        finally:
            await cam.close()
        state.camera_settings = _settings_outcome(results)
        return HTMLResponse(
            _page(
                "camera",
                "Camera settings",
                "What the camera reports now.",
                _camera_settings_body(results, plan=False),
            )
        )

    @router.post("/camera/skip")
    def camera_skip(request: Request) -> RedirectResponse:
        """Go on without a camera. Finishing then leaves the configured
        cameras as they are (none, on a first run)."""
        token = request.cookies.get(cookie_name())
        state = get(token)
        if state is None:
            return RedirectResponse(url="/setup/welcome", status_code=303)
        state.camera_skipped = True
        state.camera_ip = ""
        state.camera_password = ""
        return _redirect_with_cookie("/setup/tracking", token)

    def _tracking_page(state, message: str = "", status_code: int = 200):
        existing = _existing_config()
        choice = state.tracking or (
            tracking_choice.HOMEGROWN
            if _should_seed_pipeline(existing)
            else tracking_choice.current_choice(existing.pipeline)
        )
        path = (
            state.autocam_path
            or (tracking_choice.configured_autocam(existing) if existing else "")
            or tracking_choice.find_autocam()
        )
        return HTMLResponse(
            _page(
                "tracking",
                "Ball tracking",
                "Make a video that follows the ball, beside the full-field one.",
                _tracking_body(choice, path or "", message),
            ),
            status_code=status_code,
        )

    @router.get("/tracking", response_class=HTMLResponse)
    def tracking_get(request: Request) -> HTMLResponse:
        token, state = _get_or_create(request)
        resp = _tracking_page(state)
        resp.set_cookie(
            key=cookie_name(),
            value=token,
            max_age=3600,
            httponly=True,
            samesite="lax",
        )
        return resp

    @router.post("/tracking", response_class=HTMLResponse)
    def tracking_post(
        request: Request,
        tracking: str = Form(...),
        autocam_path: str = Form(""),
    ) -> Response:
        token = request.cookies.get(cookie_name())
        state = get(token)
        if state is None:
            return RedirectResponse(url="/setup/welcome", status_code=303)
        if tracking not in (
            *(value for value, _, _ in tracking_choice.CHOICES),
            tracking_choice.CUSTOM,
        ):
            return _tracking_page(state, "Choose one of the options.", 422)
        state.tracking = tracking
        state.autocam_path = autocam_path.strip()
        if tracking == tracking_choice.AUTOCAM:
            problem = tracking_choice.autocam_problem(state.autocam_path)
            if problem:
                page = _tracking_page(state, problem, 422)
                # Not accepted: the wizard keeps its default until it is.
                state.tracking = ""
                return page
        return _redirect_with_cookie("/setup/ttt", token)

    def _ttt_status(storage: str | None) -> dict:
        if not storage:
            return {"authenticated": False}
        from video_grouper.web.auth_server import _read_status

        return _read_status(saved_session_path(storage, api_base_url), api_base_url)

    def _ttt_storage_for_wizard(storage_path: str) -> str | None:
        if storage_path and saved_session_path(storage_path, api_base_url).is_file():
            return storage_path
        return service_storage

    def _ttt_teams(storage: str | None, status: dict) -> dict[str, str] | None:
        if not storage or not status.get("authenticated"):
            return None
        use_shared = ttt_client is not None and storage == service_storage
        api = ttt_client if use_shared else TTTApiClient(api_base_url, storage)
        assert api is not None
        try:
            choices = managed_team_choices(api.get_team_assignments())
            if not choices:
                # The claim at sign-in may have failed (TTT briefly down): claim
                # now, then list again, so an approved manager can link a team.
                from video_grouper.web.auth_server import auto_claim_camera_manager

                auto_claim_camera_manager(api)
                choices = managed_team_choices(api.get_team_assignments())
            return choices
        except Exception as exc:
            logger.warning("SETUP: could not list managed teams: %s", exc)
            return None
        finally:
            if not use_shared:
                api.close()

    def _ttt_page(
        status: dict,
        choices: dict[str, str] | None,
        configured_id: str,
        *,
        manage: bool = False,
        status_code: int = 200,
        message: str = "",
        shared_team_ids: list[str] | None = None,
    ) -> HTMLResponse:
        body = _render_ttt_body(
            status,
            choices,
            configured_id,
            manage=manage,
            message=message,
            shared_team_ids=shared_team_ids,
            sharing_note=_sharing_note(),
        )
        page = (
            chrome.notice_page("Soccer Cam", "Recording team", body)
            if manage
            else _page(
                "ttt",
                "Team Tech Tools",
                "Link this camera to your team. Optional.",
                body,
            )
        )
        return HTMLResponse(page, status_code=status_code)

    @router.get("/ttt", response_class=HTMLResponse)
    def ttt_get(request: Request) -> HTMLResponse:
        token, state = _get_or_create(request)
        storage = _ttt_storage_for_wizard(state.storage_path)
        status = _ttt_status(storage)
        existing = _existing_config()
        configured_id = state.ttt_team_id or (existing.ttt.team_id if existing else "")
        resp = _ttt_page(status, _ttt_teams(storage, status), configured_id)
        resp.set_cookie(
            key=cookie_name(),
            value=token,
            max_age=3600,
            httponly=True,
            samesite="lax",
        )
        return resp

    @router.post("/ttt", response_class=HTMLResponse)
    def ttt_pick(request: Request, team_id: str = Form(...)) -> Response:
        token, state = _get_or_create(request)
        storage = _ttt_storage_for_wizard(state.storage_path)
        status = _ttt_status(storage)
        choices = _ttt_teams(storage, status)
        if choices is None or team_id not in choices:
            return _ttt_page(
                status,
                choices,
                state.ttt_team_id,
                status_code=422,
                message="Choose a team you manage to continue.",
            )
        state.ttt_team_id = team_id
        state.ttt_team_name = choices[team_id]
        return _redirect_with_cookie("/setup/youtube", token)

    @router.post("/ttt/skip")
    def ttt_skip(request: Request) -> RedirectResponse:
        token, state = _get_or_create(request)
        state.ttt_team_id = ""
        state.ttt_team_name = ""
        return _redirect_with_cookie("/setup/youtube", token)

    @router.get("/ttt/team", response_class=HTMLResponse)
    def ttt_team_get() -> HTMLResponse:
        config = _existing_config()
        if config is None:
            raise HTTPException(status_code=404, detail="Finish initial setup first.")
        if not _team_settings_ready(config):
            return _team_settings_reloading()
        status = _ttt_status(service_storage)
        return _ttt_page(
            status,
            _ttt_teams(service_storage, status),
            config.ttt.team_id,
            manage=True,
            shared_team_ids=config.ttt.shared_team_ids,
        )

    @router.post("/ttt/team", response_class=HTMLResponse)
    def ttt_team_save(team_id: str = Form(...)) -> Response:
        config = _existing_config()
        if config is None:
            raise HTTPException(status_code=404, detail="Finish initial setup first.")
        if not _team_settings_ready(config):
            return _team_settings_reloading()
        status = _ttt_status(service_storage)
        choices = _ttt_teams(service_storage, status)
        if choices is None or team_id not in choices:
            return _ttt_page(
                status,
                choices,
                config.ttt.team_id,
                manage=True,
                status_code=422,
                message="Choose a team you manage.",
                shared_team_ids=config.ttt.shared_team_ids,
            )
        config.ttt.team_id = team_id
        config.ttt.shared_team_ids = []
        return _save_team_settings(config, status, choices)

    @router.post("/ttt/shared-teams", response_class=HTMLResponse)
    def ttt_shared_teams_save(team_ids: list[str] | None = Form(None)) -> Response:
        config = _existing_config()
        if config is None:
            raise HTTPException(status_code=404, detail="Finish initial setup first.")
        if not _team_settings_ready(config):
            return _team_settings_reloading()
        status = _ttt_status(service_storage)
        choices = _ttt_teams(service_storage, status)
        selected = list(dict.fromkeys(team_ids or []))
        if choices is None or len(selected) < 2 or not set(selected).issubset(choices):
            return _ttt_page(
                status,
                choices,
                config.ttt.team_id,
                manage=True,
                status_code=422,
                message="Choose at least two teams you manage.",
                shared_team_ids=config.ttt.shared_team_ids,
            )
        config.ttt.shared_team_ids = selected
        return _save_team_settings(config, status, choices)

    def _save_team_settings(
        config: Config, status: dict, choices: dict[str, str]
    ) -> Response:
        config.ttt.enabled = True
        try:
            save_config(config, config_path)
        except OSError as exc:
            logger.error("SETUP: could not save the recording team: %s", exc)
            return _ttt_page(
                status,
                choices,
                config.ttt.team_id,
                manage=True,
                status_code=500,
                message="Could not save recording teams. Check storage access and try again.",
                shared_team_ids=config.ttt.shared_team_ids,
            )
        return RedirectResponse(url="/config?saved=1", status_code=303)

    def _team_settings_ready(config: Config) -> bool:
        return (
            bool(service_storage)
            and Path(service_storage or "").resolve()
            == Path(config.storage.path).resolve()
            and api_base_url == resolve_api_base_url(config.ttt.api_base_url)
        )

    def _team_settings_reloading() -> HTMLResponse:
        return HTMLResponse(
            chrome.notice_page(
                "Soccer Cam",
                "Configuration is reloading",
                "<p>Try choosing a recording team after the service has picked up the storage or Team Tech Tools change.</p>"
                '<p><a class="btn" href="/setup/ttt/team">Try again</a></p>',
            ),
            status_code=409,
        )

    @router.get("/youtube", response_class=HTMLResponse)
    def youtube_get(request: Request) -> HTMLResponse:
        token, state = _get_or_create(request)
        # State is read from disk: did the user already drop in a
        # client_secret, and have they completed OAuth? The OAuth
        # callback in auth_server.py writes to the same path we read
        # here.
        yt_dir = Path(state.storage_path or "") / "youtube"
        has_secret = (yt_dir / "client_secret.json").exists()
        has_token = (yt_dir / "token.json").exists()
        from video_grouper.web.youtube_connect import youtube_connection

        conn = youtube_connection(Path(state.storage_path or ""))
        if conn["available"] and not (has_token and not conn["connected"]):
            byo = _render_youtube_body(has_secret, False, nav=False)
            long_uploads = (
                _youtube_long_uploads_status(state.storage_path)
                if conn["connected"] and conn["quota_project"]
                else None
            )
            body = _render_publisher_youtube_body(
                conn, byo, long_uploads, sharing_note=_sharing_note()
            )
        else:
            long_uploads = (
                _youtube_long_uploads_status(state.storage_path) if has_token else None
            )
            body = _sharing_note() + _render_youtube_body(
                has_secret, has_token, long_uploads
            )
        resp = HTMLResponse(
            _page(
                "youtube",
                "YouTube uploads",
                "Upload your finished games to your own channel.",
                body,
            )
        )
        resp.set_cookie(
            key=cookie_name(),
            value=token,
            max_age=3600,
            httponly=True,
            samesite="lax",
        )
        return resp

    @router.post("/youtube/upload", response_class=HTMLResponse)
    async def youtube_upload(
        request: Request,
        client_secret: UploadFile,
    ) -> RedirectResponse:
        token = request.cookies.get(cookie_name())
        state = get(token)
        if state is None or not state.storage_path:
            return RedirectResponse(url="/setup/welcome", status_code=303)
        # Validate it's a JSON file with the expected shape before
        # writing — otherwise a typo file would leave the wizard stuck
        # at "OAuth fails with cryptic error".
        try:
            raw = await client_secret.read()
            data = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Uploaded file is not valid JSON: {exc}",
            ) from exc
        # Google's Desktop OAuth client_secret.json wraps everything
        # under a top-level "installed" key with client_id/client_secret.
        installed = data.get("installed") or data.get("web") or {}
        if not installed.get("client_id") or not installed.get("client_secret"):
            raise HTTPException(
                status_code=400,
                detail=(
                    "client_secret.json missing client_id/client_secret. "
                    "Make sure you downloaded it from a Google Cloud "
                    "OAuth 2.0 Client (Desktop app type)."
                ),
            )
        yt_dir = Path(state.storage_path) / "youtube"
        yt_dir.mkdir(parents=True, exist_ok=True)
        write_private(yt_dir / "client_secret.json", raw)
        return _redirect_with_cookie("/setup/youtube", token)

    @router.post("/youtube/skip")
    def youtube_skip(request: Request) -> RedirectResponse:
        token = request.cookies.get(cookie_name())
        if get(token) is None:
            return RedirectResponse(url="/setup/welcome", status_code=303)
        return _redirect_with_cookie("/setup/summary", token)

    @router.get("/summary", response_class=HTMLResponse)
    def summary_get(request: Request) -> HTMLResponse:
        token = request.cookies.get(cookie_name())
        state = get(token)
        if state is None or not state.is_complete:
            return RedirectResponse(url="/setup/welcome", status_code=303)
        # Reflect filesystem state for YouTube — token.json is the
        # source of truth for "did OAuth succeed". The /finish handler
        # uses the same check to decide whether to set
        # [YOUTUBE].enabled = true in config.ini.
        from video_grouper.web.youtube_connect import youtube_connection

        yt_token = Path(state.storage_path) / "youtube" / "token.json"
        conn = youtube_connection(Path(state.storage_path))
        uploads = False
        if conn["connected"] and not conn["quota_project"]:
            youtube = (
                "Connected. Uploads wait until your "
                '<a href="/setup/youtube">upload allowance</a> is set up'
            )
        elif conn["connected"] or yt_token.exists():
            uploads = True
            youtube = "Connected. Finished games upload by themselves"
        else:
            youtube = (
                "<span class='muted'>Not set up &mdash; you can do it later from "
                "the Status page</span>"
            )
        yt_line = f"<dt>YouTube</dt><dd>{youtube}</dd>"
        existing = _existing_config()
        if state.tracking:
            tracking = _tracking_summary(state.tracking)
        elif _should_seed_pipeline(existing):
            tracking = _tracking_summary(tracking_choice.HOMEGROWN)
        else:
            tracking = "Setup will keep your current video processing settings."
        camera_line = (
            "<dt>Camera</dt><dd><span class='muted'>Skipped &mdash; add one "
            "later from the dashboard</span></dd>"
            if state.camera_skipped
            else f"<dt>Camera</dt><dd>{html.escape(state.camera_type.title())} camera "
            f"at <code>{html.escape(state.camera_ip)}</code></dd>"
        )
        after_saving = (
            "Soccer-Cam starts once you add a camera from the Status page."
            if state.camera_skipped
            else "After you save, Soccer-Cam looks for new recordings on the camera "
            + (
                "and uploads your finished games to YouTube."
                if uploads
                else "and makes your game videos."
            )
        )
        settings_line = ""
        if state.camera_settings and not state.camera_skipped:
            items = "; ".join(
                f"{_GROUP_LABELS.get(s['group'], s['group'].title())}: "
                f"{_STATUS_LOOK.get(s['status'], (s['status'],))[0].lower()}"
                for s in state.camera_settings
            )
            settings_line = f"<dt>Camera settings</dt><dd>{html.escape(items)}</dd>"
        team_line = (
            f"<dt>Recording team</dt><dd>{html.escape(state.ttt_team_name or state.ttt_team_id)}</dd>"
            if state.ttt_team_id
            else ""
        )
        body = (
            '<div class="summary"><dl>'
            f"<dt>Videos are saved in</dt><dd><code>{html.escape(state.storage_path)}</code></dd>"
            f"{camera_line}"
            f"{settings_line}"
            f"{team_line}"
            f"<dt>Ball tracking</dt><dd>{tracking}</dd>"
            f"{yt_line}"
            "</dl></div>"
            f'<form method="post" action="/setup/finish">'
            f'<p class="muted">{after_saving} Phone notifications and team calendars '
            "are in Settings.</p>"
            '<div class="row">'
            '<a class="btn-ghost btn" href="/setup/youtube">Back</a>'
            '<button class="btn" type="submit">Save and start</button>'
            "</div></form>"
        )
        return HTMLResponse(_page("summary", "Review & save", "Almost done.", body))

    @router.post("/finish", response_class=HTMLResponse)
    def finish(request: Request) -> RedirectResponse:
        token = request.cookies.get(cookie_name())
        state = get(token)
        if state is None or not state.is_complete:
            raise HTTPException(
                status_code=400,
                detail="Wizard state missing or incomplete; restart the wizard.",
            )

        # Merge into whatever is already on disk. Re-running the wizard on a
        # configured install must not reset the integrations it never asks
        # about; a config that cannot be read is treated as absent rather than
        # blocking the user out of setup.
        existing = _existing_config()
        # Validate against the sign-in where it is now (the chosen folder's own,
        # else the service's); it moves to the chosen folder only once the
        # config is saved.
        ttt_storage = _ttt_storage_for_wizard(state.storage_path)
        status = _ttt_status(ttt_storage)
        signed_in = bool(status.get("authenticated"))
        if state.ttt_team_id:
            choices = _ttt_teams(ttt_storage, status)
            if choices is None or state.ttt_team_id not in choices:
                return RedirectResponse(url="/setup/ttt", status_code=303)
        config = _build_config(state, existing, signed_in=signed_in)
        if not state.camera_skipped:
            # Before the config: saving that restarts the service, whose first
            # poll must already know to leave out what the camera held.
            remember_setup(
                state.storage_path,
                config,
                state.camera_name,
                configured=list(existing.cameras) if existing is not None else [],
            )
        try:
            save_config(config, config_path)
        except OSError as exc:
            logger.error("SETUP: save failed: %s", exc)
            raise HTTPException(
                status_code=500,
                detail=f"Could not write {config_path}: {exc}",
            ) from exc
        _carry_ttt_tokens(service_storage, state.storage_path, api_base_url)

        discard(token)
        target = (
            "/config?saved=1"
            if existing is not None and existing.setup.onboarding_completed
            else "/setup/getting-started"
        )
        resp = RedirectResponse(url=target, status_code=303)
        resp.delete_cookie(cookie_name())
        return resp

    return router


def _nothing_answered(address: str) -> str:
    return (
        f"Nothing answered at {address}. Check the address, and that the camera "
        "is on and connected to this network."
    )


_PASSWORD_FIRST = "Enter the camera's password first."


def _kept_password(state, address: str, username: str) -> str:
    """The password entered earlier in this setup, or "". Only for the address and
    user name it was entered with, so it is never sent to another device."""
    if state is None or (address, username) != (
        state.camera_ip,
        state.camera_username,
    ):
        return ""
    return state.camera_password


async def _test_connection(address: str, username: str, password: str) -> dict:
    """Sign in to the camera and say how it went, always in words."""
    from video_grouper.cameras.discovery import anything_answers, identify_camera

    try:
        if not await anything_answers(address):
            return {"ok": False, "message": _nothing_answered(address)}
        found = await identify_camera(address, username, password)
        if found is None:
            return {"ok": False, "message": await _no_camera_message(address)}
    except Exception as exc:
        logger.warning("SETUP: connection test failed (%s)", type(exc).__name__)
        return {
            "ok": False,
            "message": f"The test of {address} didn't finish. Try again.",
        }

    camera_type, info = found
    model = info.model or ""
    if not model.lower().startswith(info.manufacturer.lower()):
        model = f"{info.manufacturer} {model}".strip()
    name = f" ({info.name})" if info.name and info.name != info.model else ""
    return {
        "ok": True,
        "camera_type": camera_type,
        "name": info.name,
        "model": info.model,
        "message": f"Connected to {model}{name}",
    }


async def _no_camera_message(address: str) -> str:
    """Why no camera could be signed in to at an address."""
    from video_grouper.cameras.discovery import anything_answers, is_a_camera

    if await is_a_camera(address):
        return (
            "The camera refused the sign-in. Check the user name and password. "
            "After several wrong tries, wait 5 minutes."
        )
    if not await anything_answers(address):
        return _nothing_answered(address)
    return (
        f"Something answered at {address}, but it is not a Reolink or Dahua "
        "camera. Check the address."
    )


def _free_camera_name(taken: set[str]) -> str:
    """The first of camera2, camera3, ... that no configured camera uses
    (``taken`` holds lower-cased names)."""
    n = 2
    while f"camera{n}" in taken:
        n += 1
    return f"camera{n}"


def _upsert_camera(cameras: list[dict], state) -> list[dict]:
    """Return ``cameras`` with the wizard's camera added or updated in place.

    Matched on name, which is what keys the ``[CAMERA.<name>]`` section. An
    install with a second camera configured by hand keeps it; re-running the
    wizard for "field" updates "field" rather than replacing the list.
    """
    entry = CameraConfig(
        name=state.camera_name,
        type=state.camera_type,
        device_ip=state.camera_ip,
        username=state.camera_username,
        password=state.camera_password,
        serial=getattr(state, "camera_serial", ""),
        mac=getattr(state, "camera_mac", ""),
    ).model_dump()
    # An identity this run did not read must not wipe one already on file.
    for key in ("serial", "mac"):
        if not entry[key]:
            del entry[key]

    merged = [dict(c) for c in cameras]
    for existing in merged:
        if str(existing.get("name", "")).lower() == state.camera_name.lower():
            existing.update(entry)
            return merged
    merged.append(entry)
    return merged


def _tracking_body(choice: str, autocam_path: str, message: str = "") -> str:
    """The ball-tracking step: one choice, plus where AutoCam is."""
    options = list(tracking_choice.CHOICES)
    if choice == tracking_choice.CUSTOM:
        options.append(
            (
                tracking_choice.CUSTOM,
                "Keep my processing steps",
                "Keeps the steps you set up yourself.",
            )
        )
    rows = []
    for value, name, meaning in options:
        rows.append(
            f'<label><input type="radio" name="tracking" value="{value}"'
            f"{' checked' if value == choice else ''}> {html.escape(name)}"
            f'<span class="hint">{html.escape(meaning)}</span></label>'
        )
        if value == tracking_choice.AUTOCAM:
            problem = tracking_choice.autocam_problem(autocam_path)
            status = "" if message else "AutoCam isn't installed on this computer. "
            if not problem:
                status = "AutoCam is installed. "
            elif not message and not tracking_choice.ON_WINDOWS:
                status = f"{problem} "
            rows.append(
                '<div class="autocam-only"><label>Where AutoCam is'
                '<input type="text" class="mono" name="autocam_path" '
                f'value="{html.escape(autocam_path)}">'
                f'<span class="hint">{html.escape(status)}After choosing AutoCam, '
                "sign out of Windows and back in once so the Soccer-Cam tray icon "
                "picks it up.</span></label></div>"
            )
    alert = f'<p class="warn">{html.escape(message)}</p>' if message else ""
    return (
        f'{alert}<form method="post" action="/setup/tracking">{"".join(rows)}'
        '<p class="muted">You can change this later in '
        '<a href="/config#sec-tracking">Settings</a>.</p>'
        '<div class="row"><a class="btn-ghost btn" href="/setup/camera">Back</a>'
        '<button class="btn" type="submit">Continue</button></div></form>'
    )


def _tracking_summary(choice: str) -> str:
    return {
        tracking_choice.HOMEGROWN: "Built in. Your videos follow the ball.",
        tracking_choice.AUTOCAM: "AutoCam. Your videos follow the ball.",
        tracking_choice.NONE: "None. Only the full-field video.",
    }.get(choice, "Your own processing steps.")


def _should_seed_pipeline(existing: Config | None) -> bool:
    return existing is None or (
        not existing.setup.onboarding_completed and not existing.pipeline.steps
    )


def _build_config(
    state, existing: Config | None = None, *, signed_in: bool = False
) -> Config:
    """Fold the wizard's answers into ``existing``, or into defaults.

    The wizard asks for a storage path, one camera, and optional sign-ins.
    Keep the settings from the user's existing config when they repeat setup.

    Only these are written:
      * ``STORAGE.path``            -- not the section, so min_free_gb survives
      * ``cameras``                 -- upserted by name, not replaced; left
                                       alone when the camera step was skipped
      * ``YOUTUBE.enabled``         -- not the section, so playlists survive
      * ``SETUP.onboarding_completed``
      * ``PIPELINE``                -- the ball-tracking answer; homegrown on
                                       initial setup when the step was not
                                       reached, else left alone
      * ``TTT.enabled``             -- turned on when signed in on initial setup
    """
    if existing is not None:
        data = existing.model_dump(by_alias=True)
    else:
        # Every section defaults on the model, so only the storage path needs
        # naming. This used to restate a dozen sections as `{}` because they
        # were declared required — and drifted from create_default_config's
        # copy of the same list, each omitting a different set. A section added
        # to Config now appears here with no edit.
        data = Config(storage=StorageConfig(path=state.storage_path)).model_dump(
            by_alias=True
        )

    if signed_in and _should_seed_pipeline(existing):
        # The service selects the licence and recording providers from this flag.
        data["TTT"]["enabled"] = True
    team_id = getattr(state, "ttt_team_id", "")
    if team_id:
        data["TTT"]["team_id"] = team_id
        data["TTT"]["shared_team_ids"] = []
        data["TTT"]["enabled"] = True

    # Storage: the path only. Replacing the section would reset min_free_gb.
    storage = dict(data.get("STORAGE") or {})
    storage["path"] = state.storage_path
    data["STORAGE"] = storage

    # YOUTUBE.enabled tracks whether the user completed the OAuth flow
    # (token.json exists). Skipping the YouTube step leaves it disabled. Only
    # the flag: privacy_status, the playlists and playlist_map are the user's.
    yt_token = Path(state.storage_path) / "youtube" / "token.json"
    youtube = dict(data.get("YOUTUBE") or {})
    youtube["enabled"] = yt_token.exists()
    data["YOUTUBE"] = youtube

    if not state.camera_skipped:
        data["cameras"] = _upsert_camera(data.get("cameras") or [], state)

    setup = dict(data.get("SETUP") or {})
    setup["onboarding_completed"] = True
    data["SETUP"] = setup

    config = Config.model_validate(data, by_alias=True, by_name=True)
    tracking = getattr(state, "tracking", "")
    if not tracking and _should_seed_pipeline(existing):
        tracking = tracking_choice.HOMEGROWN
    path = getattr(state, "autocam_path", "")
    if tracking and (
        tracking != tracking_choice.current_choice(config.pipeline)
        or (
            tracking == tracking_choice.AUTOCAM
            and path != tracking_choice.configured_autocam(config)
        )
    ):
        tracking_choice.set_choice(config, tracking, autocam_path=path)
    return config


# Optional helper used by the dashboard to detect "no config yet" and
# redirect to the wizard. Kept here so the auth_server doesn't grow a
# new responsibility.
def needs_setup(config_path: Path | None) -> bool:
    return config_path is None or not config_path.exists()
