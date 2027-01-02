"""Shared page chrome for the Soccer-Cam web UI.

Every page the orchestrator serves — dashboard, auth, config editor, setup
wizard, seam calibration — builds its ``<head>`` and topbar from here, so
there is exactly one place that decides what Soccer-Cam looks like.

Before this module each page carried its own inline ``<style>`` block. That is
why the product drifted into four background colours, two near-identical
oranges and three font stacks: there was no shared mechanism, so consistency
could not hold. Add markup here, not another ``<style>`` block.

The design system is shared verbatim with Team Tech Tools — see
``static/soccer-cam.css`` for the tokens and the rules that govern them.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

STATIC_DIR = Path(__file__).parent / "static"

#: The font stack, served from ``static/fonts`` so a page makes no request to
#: a font service. Barlow Condensed is the display face shared with TTT;
#: Inter and JetBrains Mono match TTT's body and mono roles.
_FONTS = '<link rel="stylesheet" href="/static/fonts/fonts.css">'

#: Top-level destinations, in the order they appear in the topbar.
#:
#: Setup is here because that is where people look for it. It was left out
#: at first on the argument that, as a peer of Settings, it is a second door
#: to the same fields -- true, but it is also the guided way through them,
#: and burying it made it unfindable. Settings is the reference; Setup is the
#: walkthrough. Both are places you go on purpose.
#:
#: Still not here:
#:   /stitch  seam calibration. A maintenance job after a knock or a remount,
#:            so it is launched from the camera
#:            it belongs to rather than from a global menu.
_NAV = (
    ("/", "Status"),
    ("/config", "Settings"),
    ("/setup", "Setup"),
)


def _shared_css() -> str:
    """Return the shared stylesheet's text, read once and cached.

    Used by pages that inline it instead of linking it. Same file either way,
    so an inlining page can never drift from a linking one.
    """
    global _SHARED_CSS
    if _SHARED_CSS is None:
        _SHARED_CSS = (STATIC_DIR / "soccer-cam.css").read_text(encoding="utf-8")
    return _SHARED_CSS


_SHARED_CSS: str | None = None


def head(
    title: str,
    *,
    extra_css: str = "",
    webfonts: bool = True,
    inline_css: bool = False,
    refresh: int | None = None,
) -> str:
    """Return the shared ``<head>`` for a page.

    Args:
        title: Page title, shown after the product name in the tab.
        extra_css: Page-specific CSS for genuinely one-off needs (a canvas
            layout, a video overlay). Component styling belongs in
            ``static/soccer-cam.css`` instead — if two pages need it, it is
            not page-specific.
        webfonts: Fetch Barlow Condensed / Inter / JetBrains Mono from the
            Google Fonts CDN. Pass ``False`` for pages used in the field --
            a phone at a pitch should not wait on a CDN over whatever link
            the ground has. The token fallbacks keep the condensed look on
            system faces, so the page still belongs to the same system.
        inline_css: Inline the shared stylesheet instead of linking it, so
            the page needs no follow-up request at all. Same file either
            way. Pass ``True`` alongside ``webfonts=False`` for field pages;
            everywhere else linking is better, because the browser caches
            one stylesheet across every page.
        refresh: Seconds between automatic reloads (see :func:`away`). Reloads
            the current URL including its fragment, so a reader parked on
            ``#cameras`` stays there. Omit for pages that should not reload
            under the user.
    """
    style = f"<style>{extra_css}</style>" if extra_css else ""
    if inline_css:
        sheet = f"<style>{_shared_css()}</style>"
    else:
        sheet = f'<link rel="stylesheet" href="{sheet_url()}">'
    return (
        '<meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1, '
        'viewport-fit=cover">'
        '<meta name="color-scheme" content="dark">'
        f"<title>Soccer-Cam · {title}</title>"
        f"{_FONTS if webfonts else ''}"
        f"{sheet}"
        f"{style}"
        f"{away(refresh or 0)}"
        f"<script>{_EYE_JS}</script>"
    )


#: Saving settings restarts Soccer-Cam, and nothing answers for some seconds. Every
#: page then waits in place: a reload, a link or a form would only bring up the
#: browser's error page. A link clicked meanwhile is followed once it is back.
_AWAY_JS = """
(function (every) {
  const back = new URLSearchParams(location.search).has("saved") ? 3 : every;
  let since = 0, next = "", cover = null;
  const checked = new WeakSet(), checking = new WeakSet();
  const pause = (ms) => new Promise((done) => setTimeout(done, ms));
  async function answers() {
    const stop = new AbortController();
    const timer = setTimeout(() => stop.abort(), 5000);
    try {
      await fetch("/static/fonts/fonts.css", { cache: "no-store", signal: stop.signal });
      return true;
    } catch (e) {
      return e.name === "AbortError" && !since;  // slow is not gone
    } finally { clearTimeout(timer); }
  }
  function say(text) {
    if (!cover) {
      cover = document.createElement("div");
      cover.className = "away";
      cover.setAttribute("role", "alert");
      cover.append(document.createElement("p"));
      document.body.append(cover);
    }
    cover.firstChild.textContent = text;
  }
  async function wait() {
    if (since) return;
    since = Date.now();
    say(__RESTARTING__);
    while (!(await answers())) {
      if (Date.now() - since > 90000) say(__SILENT__);
      await pause(2000);
    }
    since = 0;
    if (next) location.href = next;
    else if (every) location.reload();
    cover.remove();
    cover = null;
  }
  document.addEventListener("click", async (event) => {
    const link = event.target.closest && event.target.closest("a[href]");
    if (!link || event.defaultPrevented || event.button || event.ctrlKey || event.metaKey
        || event.shiftKey || event.altKey || link.target || link.origin !== location.origin
        || (link.hash && link.pathname + link.search === location.pathname + location.search)) return;
    event.preventDefault();
    next = link.href;
    if (await answers()) location.href = next; else wait();
  });
  document.addEventListener("submit", async (event) => {
    const form = event.target, button = event.submitter;
    if (event.defaultPrevented || checked.delete(form)) return;
    event.preventDefault();
    if (since || checking.has(form)) return;
    checking.add(form);
    const there = await answers();
    checking.delete(form);
    if (!there) { wait(); return; }  // what was typed stays
    checked.add(form);
    form.requestSubmit(button);
  });
  if (back) setInterval(async () => {
    if (since) return;
    if (!(await answers())) wait(); else if (every) location.reload();
  }, back * 1000);
})(__EVERY__);
"""


def away(every: int = 0) -> str:
    """The script that waits while Soccer-Cam doesn't answer. *every*: seconds
    between reloads, 0 for none."""
    script = (
        _AWAY_JS.replace(
            "__RESTARTING__",
            json.dumps("Soccer-Cam is restarting. This page comes back by itself."),
        )
        .replace(
            "__SILENT__",
            json.dumps(
                "Soccer-Cam still isn't responding. If this page doesn't come back in "
                "a few minutes, restart the computer running Soccer-Cam."
            ),
        )
        .replace("__EVERY__", str(every))
    )
    plain = f'<meta http-equiv="refresh" content="{every}">' if every else ""
    return f"<script>{script}</script>" + (
        f"<noscript>{plain}</noscript>" if plain else ""
    )


#: Gives every password field a button that shows what is typed in it. Here, so
#: that no page has to ask for it. Saved passwords and keys are never sent to a
#: page, so there is only ever the typing to show.
_EYE_JS = """
(function () {
  const svg = (more) => '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" '
    + 'stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true">'
    + '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/>'
    + '<circle cx="12" cy="12" r="3"/>' + more + '</svg>';
  const open = svg(""), struck = svg('<path d="M4 4l16 16"/>');
  function add(input) {
    const label = input.labels && input.labels[0];
    const name = label ? Array.from(label.childNodes)
      .filter((n) => n.nodeType === Node.TEXT_NODE)
      .map((n) => n.textContent).join(" ").trim() : "";
    // A label around the field would otherwise read the button as part of its name.
    if (name && label.contains(input)) {
      input.setAttribute("aria-label", name);
      const hint = label.querySelector(".hint");
      if (hint) {
        hint.id = hint.id || input.id + "-hint";
        input.setAttribute("aria-describedby", hint.id);
      }
    }
    input.setAttribute("spellcheck", "false");
    input.setAttribute("autocapitalize", "none");
    const wrap = document.createElement("span");
    wrap.className = "secret";
    input.before(wrap);
    const button = document.createElement("button");
    button.type = "button";
    button.className = "secret-eye";
    wrap.append(input, button);
    const set = (shown) => {
      input.type = shown ? "text" : "password";
      const what = (shown ? "Hide " : "Show ")
        + (!name || name === "Password" ? "password" : name);
      button.setAttribute("aria-label", what);
      button.title = what;
      button.innerHTML = shown ? struck : open;
    };
    button.addEventListener("click", () => set(input.type === "password"));
    // Sent as a password, so the browser doesn't keep it as ordinary form text.
    if (input.form) input.form.addEventListener("submit", () => set(false), true);
    set(false);
  }
  addEventListener("DOMContentLoaded", () =>
    document.querySelectorAll('input[type="password"]').forEach(add));
})();
"""


def tally(state: str = "idle") -> str:
    """Return the tally strip — the capture-state indicator on every page.

    Args:
        state: One of ``idle``, ``armed``, ``recording``, ``error``. Anything
            else falls back to ``idle`` so a bad value cannot claim the
            appliance is recording when it is not.
    """
    if state not in ("idle", "armed", "recording", "error"):
        state = "idle"
    return f'<div class="tally" data-state="{state}" role="presentation"></div>'


def topbar(
    active: str = "", *, crumb: str = "", onboarding_complete: bool = True
) -> str:
    """Return the shared topbar.

    Args:
        active: Path of the current page (e.g. ``/config``), marked with
            ``aria-current`` so it reads as current to assistive tech too.
        crumb: Optional trailing context, e.g. a section name.
        onboarding_complete: When ``False``, Status is left out of the nav.
            ``/`` redirects to the wizard until setup is finished (a
            deliberate product decision -- a fresh install should land
            there), so offering Status would be offering a link that
            silently lands somewhere else. A nav that lies is worse than a
            nav with one fewer item; Status returns the moment setup does.
    """
    links = []
    for href, label in _NAV:
        if href == "/" and not onboarding_complete:
            continue
        current = ' aria-current="page"' if href == active else ""
        links.append(f'<a href="{href}"{current}>{label}</a>')
    nav = "".join(links)

    trailing = f'<span class="crumb">{crumb}</span>' if crumb else ""

    # The wordmark goes home, and while setup is unfinished "home" is the
    # wizard -- "/" would bounce there anyway, via a redirect the reader did
    # not ask for.
    home = "/" if onboarding_complete else "/setup"

    # Nav and crumb share one right-hand group so the nav sits in the same
    # place on every page. Left as siblings under space-between, the nav slid
    # to the centre whenever a crumb was present.
    return (
        '<header class="topbar"><div class="topbar-inner">'
        f'<a class="brand" href="{home}">Soccer<span class="dot">·</span>Cam</a>'
        '<div class="topbar-end">'
        f'<nav class="topnav">{nav}</nav>'
        f"{trailing}"
        "</div>"
        "</div></header>"
    )


def notice_page(
    title: str,
    heading: str,
    body_html: str,
    *,
    tone: str = "info",
    extra_css: str = "",
    extra_js: str = "",
) -> str:
    """Return a single-message page: sign-in outcomes, redirects, errors.

    Args:
        title: Page title for the tab.
        heading: The one-line outcome, in the interface's voice.
        body_html: Supporting detail and any follow-on link. Pre-escaped.
        tone: ``info``, ``ok`` or ``bad``. Drives the accent rule only --
            the heading text always says what happened, so tone is never
            the sole carrier of meaning.
        extra_css: Page-specific CSS. See :func:`head`.
        extra_js: Page-specific script, injected before ``</body>``.
    """
    accent = {"ok": "panel--ok", "bad": "panel--bad"}.get(tone, "panel--accent")
    return page(
        title,
        (
            '<main class="shell shell--narrow">'
            f'<section class="panel {accent}">'
            f"<h1>{heading}</h1>"
            f"{body_html}"
            "</section></main>"
        ),
        extra_css=extra_css,
        extra_js=extra_js,
    )


def sheet_url() -> str:
    """The shared sheet's address. It changes with the sheet, so that after an
    update the browser doesn't show new pages with the sheet it kept."""
    return f"/static/soccer-cam.css?v={zlib.crc32(_shared_css().encode()):08x}"


#: For pages with a closed ``<details id=...>``: it stays open over a reload (Status
#: reloads itself), and opens when a link leads to something in it.
KEEP_OPEN_JS = """
(function () {
  const key = (d) => "open:" + location.pathname + "#" + d.id;
  document.querySelectorAll("details[id]").forEach((d) => {
    if (sessionStorage.getItem(key(d))) d.open = true;
    d.addEventListener("toggle", () => {
      if (d.open) { sessionStorage.setItem(key(d), "1"); return; }
      sessionStorage.removeItem(key(d));
      history.replaceState(null, "", location.pathname + location.search);
    });
  });
  const reveal = () => {
    const target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    const around = target && target.closest("details[id]");
    if (around && !around.open) { around.open = true; target.scrollIntoView(); }
  };
  addEventListener("hashchange", reveal);
  reveal();
})();
"""


def page(
    title: str,
    body: str,
    *,
    active: str = "",
    crumb: str = "",
    capture_state: str = "idle",
    extra_css: str = "",
    extra_js: str = "",
    refresh: int | None = None,
    onboarding_complete: bool = True,
) -> str:
    """Assemble a complete page from the shared chrome.

    Args:
        title: Page title for the tab.
        body: Inner HTML, normally one ``<div class="shell">``.
        active: Path of the current page, for topbar highlighting.
        crumb: Optional trailing context in the topbar.
        capture_state: Drives the tally strip. See :func:`tally`.
        extra_css: Page-specific CSS. See :func:`head`.
        extra_js: Page-specific script, injected before ``</body>``.
        refresh: Seconds between automatic reloads. See :func:`head`.
        onboarding_complete: See :func:`topbar`.
    """
    script = f"<script>{extra_js}</script>" if extra_js else ""
    return (
        "<!DOCTYPE html>"
        '<html lang="en"><head>'
        f"{head(title, extra_css=extra_css, refresh=refresh)}"
        "</head><body>"
        f"{tally(capture_state)}"
        f"{topbar(active, crumb=crumb, onboarding_complete=onboarding_complete)}"
        f"{body}"
        f"{script}"
        "</body></html>"
    )
