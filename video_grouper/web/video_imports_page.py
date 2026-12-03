"""The ``/imports`` page: import game videos from other sources for reels.

A highlight reel can include clips from a game video that Soccer-Cam didn't
record, such as one on YouTube, Veo, Hudl or Trace. Soccer-Cam doesn't
download those videos. The user downloads the file with the provider's own
download feature and imports it here. Soccer-Cam keeps a copy (see
:mod:`video_grouper.utils.video_imports`) and tells TTT, so the reel can be
cut on this computer.

The page lists the videos that this user's unfinished reels need, as TTT
reports them, along with whether this computer has imported each one.
"""

from __future__ import annotations

import html
import json
import logging
import secrets
import time
from typing import Any

from fastapi import APIRouter, Form
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from video_grouper.api_integrations.ttt_api import TTTApiError
from video_grouper.utils.machine_id import machine_id_or_none
from video_grouper.utils.video_imports import (
    IMPORT_EXTENSIONS,
    VideoImportError,
    VideoImportStore,
    canonical_video_id,
    game_label,
)
from video_grouper.web import chrome as _chrome

logger = logging.getLogger(__name__)

_FLASH_TTL_S = 120.0

_PROVIDERS = {
    "youtube": "YouTube",
    "veo": "Veo",
    "hudl": "Hudl",
    "trace": "Trace",
    "tiktok": "TikTok",
    "webpage": "a web page",
}


def _hms(seconds: float | None) -> str:
    s = int(round(seconds or 0))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def _api_detail(exc: TTTApiError) -> str:
    """TTT's own explanation from an error response, when it gave one."""
    try:
        detail = json.loads(exc.response_body or "").get("detail")
    except (ValueError, AttributeError):
        detail = None
    return detail if isinstance(detail, str) and detail else str(exc)


def _clean_path(raw: str) -> str:
    """A path as pasted: Windows' "Copy as path" wraps it in quotes."""
    return raw.strip().strip('"').strip("'").strip()


def build_router(client: Any, storage_path: str) -> APIRouter:
    router = APIRouter()
    store = VideoImportStore(storage_path)
    flashes: dict[str, tuple[str, str, float]] = {}

    def _flash(tone: str, message: str) -> str:
        now = time.time()
        for key in [k for k, v in flashes.items() if now - v[2] > _FLASH_TTL_S]:
            flashes.pop(key, None)
        token = secrets.token_urlsafe(12)
        flashes[token] = (tone, message, now)
        return token

    def _back(tone: str, message: str) -> RedirectResponse:
        return RedirectResponse(f"/imports?flash={_flash(tone, message)}", 303)

    def _banner(token: str | None) -> str:
        entry = flashes.get(token or "")
        if entry is None or time.time() - entry[2] > _FLASH_TTL_S:
            return ""
        tone, message, _ = entry
        return f'<div class="banner banner--{tone}">{html.escape(message)}</div>'

    def _video_panel(need: dict) -> str:
        vid = html.escape(str(need.get("video_id") or ""))
        label = html.escape(game_label(need))
        provider = _PROVIDERS.get(str(need.get("provider")), "another site")
        url = str(need.get("source_url") or "")
        link = (
            f'<a href="{html.escape(url)}" target="_blank" rel="noopener noreferrer">'
            f"{html.escape(provider)}</a>"
            if url.startswith(("https://", "http://"))
            else html.escape(provider)
        )
        clips = int(need.get("clip_count") or 0)
        local = store.get(str(need.get("video_id") or ""))
        facts = [
            f"<dt>Source</dt><dd>{link}</dd>",
            f"<dt>Clips</dt><dd>{clips} in reels waiting to be made, the last "
            f"ending at {_hms(need.get('furthest_clip_end'))}</dd>",
        ]
        if need.get("imported") and local is not None:
            status = '<span class="badge badge--on">Imported</span>'
            facts.append(
                f"<dt>Imported file</dt><dd>{_hms(need.get('imported_duration_seconds'))}"
                f" long, offset {need.get('imported_offset_seconds') or 0:g} s</dd>"
            )
            action = (
                '<form method="post" action="/imports/remove">'
                f'<input type="hidden" name="video_id" value="{vid}">'
                '<p class="btn-row"><button type="submit" class="btn btn-sm '
                'btn-secondary">Remove import</button></p></form>'
            )
        else:
            status = '<span class="badge badge--warn">Needs importing</span>'
            action = (
                '<form method="post" action="/imports">'
                f'<input type="hidden" name="video_id" value="{vid}">'
                '<div class="field">'
                f'<label class="form-label" for="path-{vid}">Downloaded file</label>'
                f'<input type="text" id="path-{vid}" name="path" required '
                'placeholder="C:\\Users\\you\\Downloads\\game.mp4">'
                f'<p class="hint">The full path of the video you downloaded from '
                f"{html.escape(provider)} ({', '.join(IMPORT_EXTENSIONS)}). "
                "Soccer-Cam keeps its own copy.</p>"
                "</div>"
                '<div class="field">'
                f'<label class="form-label" for="offset-{vid}">Offset (seconds)</label>'
                f'<input type="number" id="offset-{vid}" name="offset" value="0" '
                'step="0.1">'
                '<p class="hint">Leave at 0 when the file is the whole video. If '
                "your file starts later or earlier than the online video, enter "
                "how many seconds later a moment appears in your file (negative "
                "if earlier).</p>"
                "</div>"
                '<p class="btn-row"><button type="submit" class="btn">'
                "Import</button></p></form>"
            )
        return (
            '<section class="panel">'
            f'<div class="row row--between"><h2>{label}</h2>{status}</div>'
            f'<dl class="facts">{"".join(facts)}</dl>'
            f"{action}</section>"
        )

    @router.get("/imports", response_class=HTMLResponse)
    def imports_page(flash: str | None = None) -> HTMLResponse:
        machine_id = machine_id_or_none(storage_path)
        needs: list[dict] = []
        problem = ""
        if machine_id is None:
            problem = (
                "This computer has no Soccer-Cam id yet. It gets one when it "
                "first registers a recording."
            )
        elif not client.ensure_signed_in():
            problem = (
                'Sign in to Team Tech Tools on the <a href="/#auth">Status</a> '
                "page to see which videos your reels need."
            )
        else:
            try:
                needs = client.list_video_imports(machine_id) or []
            except Exception as exc:  # network, server -- say so, don't 500
                logger.warning("IMPORTS: listing needed videos failed: %s", exc)
                problem = "Team Tech Tools couldn't be reached. Try again shortly."

        listed = {str(n.get("video_id")) for n in needs}
        leftovers = [
            p.stem
            for p in sorted(store.root.glob("*.mp4"))
            if p.stem not in listed and store.get(p.stem) is not None
        ]
        if problem:
            body_list = f'<div class="banner banner--warn">{problem}</div>'
        elif needs:
            body_list = "".join(_video_panel(n) for n in needs)
        else:
            body_list = (
                '<section class="panel"><p class="muted">No reel waiting to be '
                "made needs a video from another source.</p></section>"
            )
        extra = ""
        if leftovers:
            rows = "".join(
                "<li>"
                '<form method="post" action="/imports/remove" class="row row--between">'
                f'<span class="mono">{html.escape(v)}</span>'
                f'<input type="hidden" name="video_id" value="{html.escape(v)}">'
                '<button type="submit" class="btn btn-sm btn-secondary">Remove'
                "</button></form></li>"
                for v in leftovers
            )
            extra = (
                '<section class="panel"><h2>Other imported videos</h2>'
                '<p class="muted">No reel waiting to be made uses these. Remove '
                "them to free disk space.</p>"
                f'<ul class="path-list">{rows}</ul></section>'
            )
        body = (
            '<main class="shell">'
            '<div class="page-header"><div>'
            "<h1>Game videos from other sources</h1>"
            '<p class="lede">Reels can include clips from game videos on YouTube, '
            "Veo, Hudl, Trace and other sites. Soccer-Cam doesn't download them: "
            "download the video with the site's own download option (the reel's "
            "page in Team Tech Tools says how), then import the file here. "
            "Clips from a video that isn't imported are left out of the reel.</p>"
            "</div></div>"
            f"{_banner(flash)}{body_list}{extra}</main>"
        )
        return HTMLResponse(
            _chrome.page(
                "Imported videos", body, active="/imports", crumb="Imported videos"
            )
        )

    @router.post("/imports")
    def import_video(
        video_id: str = Form(""), path: str = Form(""), offset: str = Form("0")
    ) -> Response:
        try:
            video_id = canonical_video_id(video_id)
        except VideoImportError as exc:
            return _back("bad", str(exc))
        machine_id = machine_id_or_none(storage_path)
        if machine_id is None:
            return _back("bad", "This computer has no Soccer-Cam id yet.")
        try:
            offset_s = float(offset or 0)
        except ValueError:
            return _back("bad", "The offset must be a number of seconds.")
        try:
            staged, duration = store.stage(_clean_path(path))
        except VideoImportError as exc:
            return _back("bad", str(exc))
        except OSError as exc:
            return _back("bad", f"The file couldn't be copied: {exc}")
        try:
            # The server checks the file against the clips first; only then
            # does it replace an earlier import, which a refusal leaves intact.
            client.register_video_import(video_id, machine_id, duration, offset_s)
            store.publish(staged, video_id)
        except Exception as exc:
            store.discard(staged)
            message = _api_detail(exc) if isinstance(exc, TTTApiError) else str(exc)
            return _back("bad", f"Not imported: {message}")
        return _back(
            "ok",
            f"Imported ({_hms(duration)} long). Reels that use it will be made "
            "on this computer.",
        )

    @router.post("/imports/remove")
    def remove_import(video_id: str = Form("")) -> Response:
        try:
            video_id = canonical_video_id(video_id)
        except VideoImportError as exc:
            return _back("bad", str(exc))
        machine_id = machine_id_or_none(storage_path)
        if machine_id is not None:
            try:
                client.remove_video_import(video_id, machine_id)
            except TTTApiError as exc:
                if exc.status_code != 404:
                    return _back("bad", f"Not removed: {_api_detail(exc)}")
            except Exception as exc:
                return _back("bad", f"Not removed: {exc}")
        store.remove(video_id)
        return _back("ok", "Import removed.")

    return router
